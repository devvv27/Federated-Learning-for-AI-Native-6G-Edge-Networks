"""Client-selection infrastructure, copied verbatim from RL/client_selection/client_selection.ipynb (Section 22, cells 47-48).

Selectors: LinUCB, Thompson, Random, PowerOfChoice, Oort, FedCS, UCB1NoContext, LinUCBShuffled, Oracle (privileged).
"""
import math
from collections import defaultdict
import numpy as np
from .sim_base import *  # noqa: F401,F403  (network_trace, evaluate, clone, apply_delta, add_models, ...)
# ════════════════════════════════════════════════════════════════════════════
# SECTION 22  Phase 0 — Infrastructure  # ADD P1 P2 P3 P5 P6
# ════════════════════════════════════════════════════════════════════════════
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from numpy.random import SeedSequence

# ── P3: RNG isolation ─────────────────────────────────────────────────────────
# Five independent streams per seed. Consuming one stream never affects another.
_STREAM_DATA    = 0
_STREAM_LINKS   = 1
_STREAM_DROPOUT = 2
_STREAM_MODEL   = 3
_STREAM_SEL     = 4

def make_rngs(seed):
    """Return 5 independent numpy Generators from a single integer seed."""
    ss = SeedSequence(seed); children = ss.spawn(5)
    return [np.random.default_rng(c) for c in children]

# ── P1: Persistent link model ─────────────────────────────────────────────────
def persistent_network_trace(cfg, seed):
    """AR(1) shadowing per client. link_model='persistent' uses this.
    Base BW/latency drawn once per seed; shadow process (rho=0.8, sigma=0.25).
    # ADD P1
    """
    rng = np.random.default_rng(seed)
    n_c, n_e, T = cfg['num_clients'], cfg['edge_clusters'], cfg['rounds']
    bw_lo, bw_hi = cfg['bandwidth_mbps']; lat_lo, lat_hi = cfg['latency_ms']
    ebw_lo, ebw_hi = cfg['edge_bandwidth_mbps']; elat_lo, elat_hi = cfg['edge_latency_ms']
    log_bw_base  = rng.uniform(np.log(bw_lo), np.log(bw_hi), n_c); bw_base = np.exp(log_bw_base)
    lat_base     = rng.uniform(lat_lo, lat_hi, n_c)
    log_ebw_base = rng.uniform(np.log(ebw_lo), np.log(ebw_hi), n_e); ebw_base = np.exp(log_ebw_base)
    elat_base    = rng.uniform(elat_lo, elat_hi, n_e)
    shadow_c = np.zeros(n_c); shadow_e = np.zeros(n_e); rho, sigma = 0.8, 0.25
    out = []
    for _ in range(T):
        shadow_c = rho * shadow_c + rng.normal(0, sigma, n_c)
        shadow_e = rho * shadow_e + rng.normal(0, sigma, n_e)
        bw  = np.clip(bw_base  * np.exp(shadow_c), bw_lo,  bw_hi)
        lat = np.clip(lat_base / np.exp(shadow_c), lat_lo, lat_hi)
        ebw = np.clip(ebw_base * np.exp(shadow_e), ebw_lo, ebw_hi)
        elat= np.clip(elat_base/ np.exp(shadow_e), elat_lo,elat_hi)
        out.append({'client_latency':lat.astype(np.float32),'client_bandwidth':bw.astype(np.float32),
                    'cloud_latency':lat.copy().astype(np.float32),'cloud_bandwidth':bw.copy().astype(np.float32),
                    'edge_latency':elat.astype(np.float32),'edge_bandwidth':ebw.astype(np.float32)})
    return out

def get_network_trace(cfg, seed, link_model='iid_legacy'):
    """Dispatcher: iid_legacy -> original network_trace(); persistent -> AR(1)."""
    if link_model == 'persistent': return persistent_network_trace(cfg, seed)
    return network_trace(cfg, seed)

# ── P2: Observation dataclass ─────────────────────────────────────────────────
@dataclass
class ClientObs:
    """Per-client observation. All fields observable BEFORE selection.
    Uses EMA estimates of link quality, never the realised current-round trace.
    # ADD P2
    """
    cid: int; est_throughput_mbps: float; est_latency_ms: float
    deadline_success_ema: float; predicted_completion_ms: float
    log_data_size: float; label_entropy: float; staleness: float
    shadow_reputation: float; last_local_loss: float

@dataclass
class RoundObs:
    """Full observation for one round: per-client context + action mask."""
    clients: list; action_mask: list; round_idx: int; n_clients: int

class ObservationTracker:
    """Maintains EMA estimates per client. Updated only on participation.
    Population-mean initialisation (never at true client value).
    # ADD P2 P3
    """
    EMA_ALPHA = 0.3
    def __init__(self, clients, cfg, seed):
        n = len(clients)
        bw_mid  = (cfg['bandwidth_mbps'][0] + cfg['bandwidth_mbps'][1]) / 2
        lat_mid = (cfg['latency_ms'][0]      + cfg['latency_ms'][1])      / 2
        self._est_bw   = np.full(n, bw_mid,  dtype=np.float64)
        self._est_lat  = np.full(n, lat_mid, dtype=np.float64)
        self._est_succ = np.full(n, 0.8,     dtype=np.float64)
        self._est_loss = np.full(n, 1.0,     dtype=np.float64)
        self._clients  = clients; self._cfg = cfg
        self._bw_hi    = cfg['bandwidth_mbps'][1]; self._lat_hi = cfg['latency_ms'][1]
        self._rounds   = cfg['rounds']
        log_sizes = np.log1p([c['size'] for c in clients])
        self._log_size_norm = log_sizes / max(log_sizes.max(), 1e-9)
        n_cls = max(len(set().union(*[c['label_counts'].keys() for c in clients])), 2)
        self._entropy_norm = np.array([c['entropy']/max(math.log2(n_cls),1e-9) for c in clients])
    def update(self, cid, measured_bw, measured_lat, deadline_ok, local_loss):
        a = self.EMA_ALPHA
        self._est_bw[cid]   = a*measured_bw   + (1-a)*self._est_bw[cid]
        self._est_lat[cid]  = a*measured_lat  + (1-a)*self._est_lat[cid]
        self._est_succ[cid] = a*float(deadline_ok) + (1-a)*self._est_succ[cid]
        self._est_loss[cid] = a*local_loss    + (1-a)*self._est_loss[cid]
    def build_obs(self, raw_active, states, last_sel, round_idx, payload_bits):
        client_obs = []; active_set = set(raw_active)
        for c in self._clients:
            cid = c['id']
            pred_ms = self._est_lat[cid] + payload_bits/max(self._est_bw[cid]*1e6,1)*1000
            stale = (round_idx - last_sel.get(cid, -1)) / max(self._rounds, 1)
            client_obs.append(ClientObs(cid=cid,
                est_throughput_mbps=float(self._est_bw[cid]/self._bw_hi),
                est_latency_ms=float(self._est_lat[cid]/self._lat_hi),
                deadline_success_ema=float(self._est_succ[cid]),
                predicted_completion_ms=float(pred_ms),
                log_data_size=float(self._log_size_norm[cid]),
                label_entropy=float(self._entropy_norm[cid]),
                staleness=float(stale),
                shadow_reputation=float(states[cid]['rep']),
                last_local_loss=float(self._est_loss[cid])))
        mask = [c.cid in active_set for c in client_obs]
        return RoundObs(clients=client_obs, action_mask=mask, round_idx=round_idx, n_clients=len(client_obs))

# ── P6: Unified aggregation function ─────────────────────────────────────────
def aggregate_round(updates, weights, algorithm, cfg, global_model, exclude_idx=None):
    """Single implementation of the FL aggregator.
    exclude_idx: if set, omit that update (for leave-one-out reward).
    Returns the new global model (does not mutate global_model).
    # ADD P6
    """
    if not updates: return clone(global_model)
    if exclude_idx is not None:
        upd = [u for i,u in enumerate(updates) if i != exclude_idx]
        wts = [w for i,w in enumerate(weights) if i != exclude_idx]
    else:
        upd, wts = updates, weights
    if not upd: return clone(global_model)
    return apply_delta(global_model, add_models(upd, wts))

# ── D4 reward: LOO CE gain through real aggregator ───────────────────────────
def compute_loo_ce_reward(cid, all_updates, all_weights, client_idx, global_model,
                          val_pool_x, val_pool_y, bits, full_bits, deadline_ok):
    """Primary reward R1: LOO cross-entropy gain / bit-normalised cost.
    gain_i = CE_V(agg without i) - CE_V(agg with all)  (positive = helpful)
    Never uses global test set (val_pool is union of client val splits).
    # ADD D4 P6
    """
    if not deadline_ok: return 0.0
    if len(all_updates) < 1: return 0.0
    def _ce(model):
        loss, _ = evaluate(model, val_pool_x, val_pool_y); return loss
    m_all  = aggregate_round(all_updates, all_weights, 'FedAvg', {}, global_model)
    m_loo  = aggregate_round(all_updates, all_weights, 'FedAvg', {}, global_model, exclude_idx=client_idx)
    gain = _ce(m_loo) - _ce(m_all)
    cost = bits / max(full_bits, 1)
    r = gain / max(cost, 1e-9)
    return float(np.clip(r, -2.0, 2.0))

class RewardNormaliser:
    """EMA of |reward| for clipping. # ADD D4"""
    def __init__(self, alpha=0.1, eps=1e-6):
        self._ema = 1.0; self._alpha = alpha; self._eps = eps
    def normalise(self, r):
        self._ema = self._alpha*abs(r) + (1-self._alpha)*self._ema
        return float(np.clip(r / max(self._ema, self._eps), -2.0, 2.0))

def jain_index(counts):
    """Jain fairness index. 1.0 = perfectly equal."""
    c = list(counts.values())
    if not any(c): return 1.0
    return float(sum(c)**2 / (len(c) * sum(v**2 for v in c)))

def censored_rounds_to_target(per_seed_rounds, target, history_dfs, T):
    """Censoring-aware rounds-to-target. # ADD P7d T10"""
    reached = [r for _, r in per_seed_rounds if r is not None]
    n_reached = len(reached); n_total = len(per_seed_rounds)
    all_times = sorted([r if r is not None else T+1 for _, r in per_seed_rounds])
    n = len(all_times); events = [(t, t <= T) for t in all_times]
    event_times = sorted([t for t, e in events if e])
    med = float(np.median(event_times)) if len(event_times) >= n/2 else float('inf')
    return {'n_reached': n_reached, 'n_total': n_total, 'censored_median': med,
            'mean_reached': float(np.mean(reached)) if reached else float('nan')}

print('Phase 0 infrastructure defined: persistent links, Observation, SeedSequence, aggregate_round, LOO CE reward.')

# ════════════════════════════════════════════════════════════════════════════
# SECTION 22  Selector Suite  # ADD selectors
# ════════════════════════════════════════════════════════════════════════════
_BANDIT_D = 10; _BANDIT_K = 3; _FLOOR_ROUNDS = 10

def _obs_to_vec(obs, deadline_ms):
    """Map ClientObs to normalised 10-D context vector. # ADD P2"""
    slack = max(deadline_ms - obs.predicted_completion_ms, 0.0) / max(deadline_ms, 1.0)
    return np.array([1.0, obs.est_throughput_mbps, obs.est_latency_ms, obs.deadline_success_ema,
                     slack, obs.log_data_size, obs.label_entropy, obs.staleness,
                     obs.shadow_reputation, obs.last_local_loss], dtype=np.float64)

def _normalise_vec(x):
    x = x.copy(); x[9] = float(np.clip(x[9], 0.0, 2.0)) / 2.0; return x

class BaseSelector:
    """Common interface. # ADD selectors"""
    FLOOR_ROUNDS = _FLOOR_ROUNDS
    def reset(self, clients, classes, cfg):
        self.clients = clients; self.classes = classes; self.cfg = cfg; self.n = len(clients)
        self.counts = {c['id']:0 for c in clients}; self.last_sel = {c['id']:-1 for c in clients}
        self._round = 0
        self._obs_tracker = ObservationTracker(clients, cfg, 0)
        self._pending_obs = {}; self._pending_ok = {}; self._pending_bits = {}
        self._pending_bw = {}; self._pending_lat = {}; self._pending_loss = {}
        self._reward_norm = RewardNormaliser(); self.cumulative_regret = 0.0
        self._k = int(cfg.get('selector_k', _BANDIT_K)); self._on_reset()  # option A: regimes set k
    def _on_reset(self): pass
    def _feasible(self, obs_list):
        dl = self.cfg['deadline_ms']
        return [o for o in obs_list if o.predicted_completion_ms < dl] or obs_list
    def _apply_floor(self, obs_list, k):
        rnd = self._round
        forced = [o for o in obs_list if self.last_sel[o.cid] >= 0
                  and (rnd - self.last_sel[o.cid]) > self.FLOOR_ROUNDS][:k]
        rest = [o for o in obs_list if o not in forced]; return forced, rest
    def _commit(self, chosen_obs):
        for o in chosen_obs:
            self.counts[o.cid] += 1; self.last_sel[o.cid] = self._round
    def select_for_run_fl(self, raw_active, edges, states, nt, rnd, payload_bits=50000):
        self._round = rnd
        round_obs = self._obs_tracker.build_obs(raw_active, states, self.last_sel, rnd, payload_bits)
        by_edge = defaultdict(list)
        for o in round_obs.clients:
            if round_obs.action_mask[o.cid]: by_edge[edges[o.cid]].append(o)
        selected_all = []
        for eid, obs_list in by_edge.items():
            feasible = self._feasible(obs_list)
            chosen = self._select_edge(eid, feasible, self._k)
            self._commit(chosen); selected_all.extend(chosen)
            for o in chosen:
                self._pending_obs[o.cid] = _normalise_vec(_obs_to_vec(o, self.cfg['deadline_ms']))
        return [o.cid for o in selected_all]
    def _select_edge(self, eid, candidates, k): raise NotImplementedError
    def record_access(self, cid, measured_bw, measured_lat, local_loss, bits, deadline_ok):
        self._pending_ok[cid] = deadline_ok; self._pending_bits[cid] = bits
        self._pending_bw[cid] = measured_bw; self._pending_lat[cid] = measured_lat
        self._pending_loss[cid] = local_loss
        self._obs_tracker.update(cid, measured_bw, measured_lat, deadline_ok, local_loss)
    def update_round(self, edge_records, prev_global_delta, full_bits, global_model=None,
                     val_pool_x=None, val_pool_y=None):
        all_updates = []; all_weights = []; cid_order = []
        for eid, group in edge_records.items():
            for cid, td, raw_delta, sz, tx_ms in group:
                if self._pending_ok.get(cid, False):
                    all_updates.append(raw_delta); all_weights.append(float(sz)); cid_order.append(cid)
        for idx, cid in enumerate(cid_order):
            if cid not in self._pending_obs: continue
            ok = self._pending_ok.get(cid, False); bits = self._pending_bits.get(cid, full_bits)
            if (ok and global_model is not None and val_pool_x is not None and len(all_updates) > 0):
                r = compute_loo_ce_reward(cid, all_updates, all_weights, idx, global_model,
                                          val_pool_x, val_pool_y, bits, full_bits, ok)
            else:
                r = 0.0 if not ok else float(np.clip(self._pending_loss.get(cid,0.0),0.0,2.0))/max(bits/full_bits,1e-9)
                r = float(np.clip(r, -2.0, 2.0))
            r = self._reward_norm.normalise(r)
            self._update_arm(cid, self._pending_obs[cid], r)
        self._pending_obs.clear(); self._pending_ok.clear(); self._pending_bits.clear()
        self._pending_bw.clear(); self._pending_lat.clear(); self._pending_loss.clear()
    def _update_arm(self, cid, x, reward): pass
    def jain(self): return jain_index(self.counts)

class LinUCBArm:
    def __init__(self, d, alpha=1.0, lam=1.0):
        self.A = lam*np.eye(d, dtype=np.float64); self.b = np.zeros(d, dtype=np.float64); self.alpha = alpha
    def score(self, x):
        theta = np.linalg.solve(self.A, self.b)
        return float(theta @ x) + self.alpha*float(np.sqrt(x @ np.linalg.solve(self.A, x)))
    def update(self, x, r): self.A += np.outer(x, x); self.b += r*x
    def discount(self, gamma): self.A *= gamma; self.b *= gamma

class ThompsonArm:
    def __init__(self, d, v=0.5, lam=1.0, seed=0):
        self.A = lam*np.eye(d, dtype=np.float64); self.b = np.zeros(d, dtype=np.float64)
        self.v = v; self._rng = np.random.default_rng(seed)
    def score(self, x):
        mu = np.linalg.solve(self.A, self.b)
        cov = self.v**2*np.linalg.inv(self.A) + np.eye(len(mu))*1e-9
        return float(self._rng.multivariate_normal(mu, cov) @ x)
    def update(self, x, r): self.A += np.outer(x, x); self.b += r*x
    def discount(self, gamma): self.A *= gamma; self.b *= gamma

class UCB1Arm:
    def __init__(self): self.n = 0; self.mu = 0.0
    def score(self, t):
        if self.n == 0: return float('inf')
        return self.mu + math.sqrt(2*math.log(max(t,1))/self.n)
    def update(self, r): self.n += 1; self.mu += (r - self.mu)/self.n

class LinUCBSelector(BaseSelector):
    """# ADD selectors D1"""
    def __init__(self, alpha=1.0, lam=1.0, gamma=1.0, d=_BANDIT_D):
        self._alpha=alpha; self._lam=lam; self._gamma=gamma; self._d=d
    def _on_reset(self):
        self._arms = {c['id']: LinUCBArm(self._d, self._alpha, self._lam) for c in self.clients}
    def _select_edge(self, eid, candidates, k):
        forced, rest = self._apply_floor(candidates, k)
        scored = sorted(rest, key=lambda o: self._arms[o.cid].score(
            self._pending_obs.get(o.cid, _normalise_vec(_obs_to_vec(o, self.cfg['deadline_ms'])))), reverse=True)
        return (forced + scored)[:k]
    def _update_arm(self, cid, x, reward):
        self._arms[cid].update(x, reward)
        if self._gamma < 1.0: self._arms[cid].discount(self._gamma)

class ThompsonLinearSelector(BaseSelector):
    """# ADD selectors D1"""
    def __init__(self, v=0.5, lam=1.0, gamma=1.0, d=_BANDIT_D, seed=0):
        self._v=v; self._lam=lam; self._gamma=gamma; self._d=d; self._seed=seed
    def _on_reset(self):
        self._arms = {c['id']: ThompsonArm(self._d, self._v, self._lam, self._seed+c['id']) for c in self.clients}
    def _select_edge(self, eid, candidates, k):
        forced, rest = self._apply_floor(candidates, k)
        scored = sorted(rest, key=lambda o: self._arms[o.cid].score(
            self._pending_obs.get(o.cid, _normalise_vec(_obs_to_vec(o, self.cfg['deadline_ms'])))), reverse=True)
        return (forced + scored)[:k]
    def _update_arm(self, cid, x, reward):
        self._arms[cid].update(x, reward)
        if self._gamma < 1.0: self._arms[cid].discount(self._gamma)

class RandomSelector(BaseSelector):
    """# ADD selectors baseline"""
    def __init__(self, seed=0):
        self._rng = np.random.default_rng(SeedSequence(seed).spawn(1)[0])
    def _select_edge(self, eid, candidates, k):
        forced, rest = self._apply_floor(candidates, k); need = k - len(forced)
        extra = (self._rng.choice(len(rest), size=min(need, len(rest)), replace=False).tolist()
                if rest and need > 0 else [])
        return forced + [rest[i] for i in extra]

class PowerOfChoiceSelector(BaseSelector):
    """d=2k sample by data size, pick k by highest last loss. # ADD selectors baseline"""
    def __init__(self, seed=0):
        self._rng = np.random.default_rng(SeedSequence(seed).spawn(1)[0])
    def _on_reset(self): self._last_loss = {c['id']:1.0 for c in self.clients}
    def _select_edge(self, eid, candidates, k):
        forced, rest = self._apply_floor(candidates, k); need = k - len(forced)
        if not rest or need <= 0: return forced
        sizes = np.array([o.log_data_size + 1e-9 for o in rest]); probs = sizes/sizes.sum()
        n_sample = min(2*need, len(rest)); idx = self._rng.choice(len(rest), size=n_sample, replace=False, p=probs)
        sampled = [rest[i] for i in idx]; sampled.sort(key=lambda o: self._last_loss.get(o.cid,1.0), reverse=True)
        return forced + sampled[:need]
    def record_access(self, cid, bw, lat, local_loss, bits, ok):
        super().record_access(cid, bw, lat, local_loss, bits, ok); self._last_loss[cid] = local_loss

class OortSelector(BaseSelector):
    """Oort: utility = data_size x loss, deadline penalty, decaying exploration. # ADD selectors baseline"""
    def __init__(self, seed=0, beta=0.5):
        self._beta = beta; self._rng = np.random.default_rng(SeedSequence(seed).spawn(1)[0])
    def _on_reset(self): self._last_loss = {c['id']:1.0 for c in self.clients}
    def _oort_score(self, o):
        dl_pen = (1.0 - self._beta*(1.0 - o.deadline_success_ema))
        rnd_unseen = max(self._round - self.last_sel.get(o.cid, -1), 0)
        explore_bonus = min(rnd_unseen/max(self.FLOOR_ROUNDS,1), 1.0)*0.3
        return (math.exp(o.log_data_size) * self._last_loss.get(o.cid,1.0) * dl_pen * (1.0 + explore_bonus))
    def _select_edge(self, eid, candidates, k):
        forced, rest = self._apply_floor(candidates, k)
        return (forced + sorted(rest, key=self._oort_score, reverse=True))[:k]
    def record_access(self, cid, bw, lat, local_loss, bits, ok):
        super().record_access(cid, bw, lat, local_loss, bits, ok); self._last_loss[cid] = local_loss

class FedCSSelector(BaseSelector):
    """Sort by predicted_completion_ms. # ADD selectors baseline"""
    def _select_edge(self, eid, candidates, k):
        forced, rest = self._apply_floor(candidates, k)
        return (forced + sorted(rest, key=lambda o: o.predicted_completion_ms))[:k]

class UCB1NoContextSelector(BaseSelector):
    """Per-client UCB1 arms; no context. Control. # ADD selectors control"""
    def _on_reset(self): self._arms = {c['id']:UCB1Arm() for c in self.clients}; self._t = 0
    def _select_edge(self, eid, candidates, k):
        forced, rest = self._apply_floor(candidates, k); self._t += 1
        return (forced + sorted(rest, key=lambda o: self._arms[o.cid].score(self._t), reverse=True))[:k]
    def _update_arm(self, cid, x, reward): self._arms[cid].update(reward)

class LinUCBShuffledSelector(LinUCBSelector):
    """Contexts permuted across clients each round. Control. # ADD selectors control"""
    def __init__(self, alpha=1.0, seed=0, **kw):
        super().__init__(alpha=alpha, **kw)
        self._shuf_rng = np.random.default_rng(SeedSequence(seed).spawn(1)[0])
    def select_for_run_fl(self, raw_active, edges, states, nt, rnd, payload_bits=50000):
        result = super().select_for_run_fl(raw_active, edges, states, nt, rnd, payload_bits)
        cids = list(self._pending_obs.keys()); vecs = [self._pending_obs[c] for c in cids]
        self._shuf_rng.shuffle(vecs)
        self._pending_obs = {c:v for c,v in zip(cids, vecs)}; return result

class OracleSelector(BaseSelector):
    """Reference upper bound, NOT a candidate method. It cheats on purpose: it knows which clients have
    corrupted labels and sees this round's realised link trace. Used only to measure how much client
    selection could possibly help (Stage B gate) and as a ceiling row in Stage C. # option A"""
    def select_for_run_fl(self, raw_active, edges, states, nt, rnd, payload_bits=50000):
        self._round = rnd
        bad = {c['id'] for c in self.clients if c.get('is_corrupted')}
        by_edge = defaultdict(list)
        for cid in raw_active: by_edge[edges[cid]].append(cid)
        chosen_all = []
        for eid, cids in by_edge.items():
            def key(c):
                ms = float(nt['client_latency'][c] + payload_bits/max(nt['client_bandwidth'][c]*1e6, 1.0)*1000.0)
                return (c in bad, ms, -self.clients[c]['size'])   # clean first, then fastest, then largest
            chosen = sorted(cids, key=key)[:self._k]
            for c in chosen: self.counts[c] += 1; self.last_sel[c] = rnd
            chosen_all.extend(chosen)
        return chosen_all

print('Selector suite defined: LinUCBSelector, ThompsonLinearSelector, RandomSelector, '
      'PowerOfChoiceSelector, OortSelector, FedCSSelector, UCB1NoContextSelector, LinUCBShuffledSelector, OracleSelector (reference only).')
