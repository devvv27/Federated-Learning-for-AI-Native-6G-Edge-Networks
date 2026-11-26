"""HAFI-FL TopK environment with four decision hooks.

`run_hafi_comm` is copied from RL/communication/*/ (Section 7, cell 18). Changes, all opt-in:

* `sel`            client-selection hook (Track 1). `None` keeps every available client (the existing behaviour).
                   Accepts either an existing client-selection selector (`select_for_run_fl` interface, unchanged)
                   or a learner with `select(edge, cids, obs_vecs, k)`.
* `cfg['link_model']`  'iid_legacy' (default, existing) or 'persistent' (AR(1), from client_selection.ipynb).
* `cfg['selector_k']`  per-edge selection limit used by `sel`.
* SCH observations carry an action mask: hold is not allowed once `hold_count >= TAU_MAX` (the environment
  also forces the sync, exactly as before).
* Optional `end_round(info)` hook on every policy, called after the round's rewards.
* Extra accounting columns (selection counts, per-client delivery counts for fairness, reward sums).

With all hooks at their defaults the function reproduces `run_fl('HAFI-FL TopK')` exactly (tests/test_env.py).
"""
import math
from collections import defaultdict
import numpy as np
import pandas as pd

from . import sim_base as S
from .selectors import (get_network_trace, ObservationTracker, _obs_to_vec, _normalise_vec, jain_index)

# ---- constants from the RL communication notebooks (cell 16), unchanged ----
RLC_SCENARIOS = {
    'Nominal': dict(S.STRESS_SCENARIOS['Nominal']),
    'Moderate': dict(S.STRESS_SCENARIOS['Moderate']),
    'Tight': dict(S.STRESS_SCENARIOS['Moderate'], deadline_ms=250.0),
}
RLC_DATASETS = ['MNIST', 'Fashion-MNIST']
RLC_FRACTIONS = (0.02, 0.05, 0.10, 0.25, 1.0)
RLC_DEFAULT_FRACTION = 0.10
RLC_TAU_MAX = 4
RLC_LAMBDA = 0.3
RLC_MISS_PENALTY = 0.5
RLC_COM_SKIP_COST = 0.25
RLC_LOSS_SCALE = 10.0
RLC_CSI_NOISE = 0.25
RLC_VAL_POOL = 2000
RLC_BASE = 'HAFI-FL TopK'
SEL_LOO_CLIP = 2.0


class FixedPolicy:
    """Always returns the same action (the worklet behaviour)."""
    def __init__(self, action): self.action = action
    def act(self, ent, obs): return self.action
    def reward(self, ent, r): pass
    def end_episode(self): pass


def _zeros_like(m): return {k: np.zeros_like(v) for k, v in m.items()}
def _norm(d): return math.sqrt(sum(float(np.sum(v * v)) for v in d.values()))


def _loo_rewards(cands, global_model, Xv, yv, full_bits):
    """Leave-one-out validation-CE gain per delivered client, as compute_loo_ce_reward (client_selection.ipynb, D4),
    but the 'all' model is evaluated once. cands: list of (cid, raw_delta, size, bits). Uses the validation pool only."""
    if not cands: return {}
    ups = [c[1] for c in cands]; ws = [float(c[2]) for c in cands]
    m_all = S.apply_delta(global_model, S.add_models(ups, ws)); ce_all = S.evaluate(m_all, Xv, yv)[0]
    out = {}
    for i, (cid, _, _, bits) in enumerate(cands):
        rest = [u for j, u in enumerate(ups) if j != i]; rw = [w for j, w in enumerate(ws) if j != i]
        m_loo = S.apply_delta(global_model, S.add_models(rest, rw)) if rest else S.clone(global_model)
        gain = S.evaluate(m_loo, Xv, yv)[0] - ce_all
        out[cid] = float(np.clip(gain / max(bits / max(full_bits, 1), 1e-9), -SEL_LOO_CLIP, SEL_LOO_CLIP))
    return out


def run_hafi_comm(dataset_name, Xtr, ytr, Xte, yte, seed, cfg_overrides=None, ac=None, com=None, sch=None,
                  sel=None, rounds=None, trace=None):
    cfg = dict(S.CFG); cfg.update(cfg_overrides or {}); cfg['rounds'] = rounds if rounds is not None else cfg['rounds']
    ac = ac or FixedPolicy(RLC_DEFAULT_FRACTION); com = com or FixedPolicy(True); sch = sch or FixedPolicy(True)
    n = cfg['num_clients']; E = cfg['edge_clusters']; classes = int(max(ytr.max(), yte.max()) + 1); R = cfg['rounds']
    clients = S.make_clients(Xtr, ytr, n, cfg['alpha'], seed, cfg.get('client_noise_fraction', 0.0), cfg.get('client_noise_rate', 1.0))
    schedule = S.make_schedule(n, R, cfg['dropout_range'], seed + 10)
    net = get_network_trace(cfg, seed + 20, cfg.get('link_model', 'iid_legacy'))
    edges = S.client_edges(clients, E, seed + 30)
    global_model = S.init_model(Xtr.shape[1], classes, cfg['hidden'], seed + 40)
    states = [{'rep': 0.75, 'reliability': 1.0} for _ in range(n)]
    client_res = [_zeros_like(global_model) for _ in range(n)]
    edge_res = {e: _zeros_like(global_model) for e in range(E)}
    edge_model = {e: None for e in range(E)}; holding = {e: False for e in range(E)}; hold_count = {e: 0 for e in range(E)}
    last_cw = {e: 1.0 for e in range(E)}; edge_norm_ema = {e: None for e in range(E)}
    client_norm_ema = [None] * n; staleness = [0] * n
    lr_value = S.selected_lr_map[dataset_name][RLC_BASE]; local_cfg = dict(cfg); local_cfg['lr'] = lr_value
    full_bits = S.param_count(global_model) * 32
    bits_of = {f: (full_bits if f >= 1.0 else S.topk_payload_bits(global_model, f)) for f in RLC_FRACTIONS}
    deadline = float(cfg['deadline_ms']); proc = cfg.get('edge_processing_ms', 5.0); guard = cfg.get('edge_wait_guard_ms', 5.0)
    csi_rng = np.random.default_rng(seed + 50)
    Xv = np.concatenate([c['val_x'] for c in clients])[:RLC_VAL_POOL]; yv = np.concatenate([c['val_y'] for c in clients])[:RLC_VAL_POOL]
    prev_val = S.evaluate(global_model, Xv, yv)[0]
    previous_global_delta = _zeros_like(global_model); rows = []
    # ---- selection bookkeeping (Track 1) ----
    sel_k = cfg.get('selector_k', None)
    legacy_selector = sel is not None and hasattr(sel, 'select_for_run_fl')
    if legacy_selector: sel.reset(clients, classes, cfg)
    sel_tracker = ObservationTracker(clients, cfg, seed) if (sel is not None and not legacy_selector) else None
    sel_last = {c['id']: -1 for c in clients}
    sel_needs_reward = bool(getattr(sel, 'needs_reward', False))
    selected_count = np.zeros(n, dtype=np.int64); delivered_count = np.zeros(n, dtype=np.int64)
    reward_sums = defaultdict(float); reward_counts = defaultdict(int)

    def _give(policy, tag, ent, r):
        r = float(r)
        if not np.isfinite(r): raise FloatingPointError(f'non-finite {tag} reward {r}')
        reward_sums[tag] += r; reward_counts[tag] += 1; policy.reward(ent, r)

    for rnd in range(R):
        raw_active = schedule[rnd]['active']; nt = net[rnd]; progress = rnd / max(R - 1, 1)
        noise = lambda: float(np.exp(csi_rng.normal(0.0, RLC_CSI_NOISE)))
        # With a selector, client CSI estimates are drawn for every available client *before* selection (selection
        # consumes no CSI randomness, so the draw order is unchanged): the noise a client sees does not depend on who
        # was picked (paired streams), and selectors that ask for it (`wants_csi`) can use this round's noisy estimate.
        if sel is not None:
            est_lat = {cid: nt['client_latency'][cid] * noise() for cid in raw_active}; est_bw = {cid: nt['client_bandwidth'][cid] / noise() for cid in raw_active}
        # ---- 0. client selection (past measurements; plus this round's noisy CSI estimate for `wants_csi` selectors) ----
        sel_choice = {}
        if sel is None:
            active = raw_active
        elif legacy_selector:
            picked = set(sel.select_for_run_fl(raw_active, edges, states, nt, rnd, bits_of[RLC_DEFAULT_FRACTION]))
            active = [c for c in raw_active if c in picked]
        else:
            obs_round = sel_tracker.build_obs(raw_active, states, sel_last, rnd, bits_of[RLC_DEFAULT_FRACTION])
            by_edge = defaultdict(list)
            for o in obs_round.clients:
                if obs_round.action_mask[o.cid]: by_edge[edges[o.cid]].append(o)
            picked = set()
            for e in range(E):
                cands = by_edge.get(e, [])
                if not cands: continue
                k = len(cands) if sel_k is None else min(int(sel_k), len(cands))
                vecs = np.stack([_normalise_vec(_obs_to_vec(o, deadline)) for o in cands])
                if getattr(sel, 'wants_csi', False):   # predicted access time from this round's noisy CSI, / deadline
                    pc = [(est_lat[o.cid] + bits_of[RLC_DEFAULT_FRACTION] / max(est_bw[o.cid] * 1e6, 1.0) * 1000.0) / deadline for o in cands]
                    vecs = np.column_stack([vecs, np.clip(pc, 0.0, 3.0) / 3.0])
                chosen = list(sel.select(e, [o.cid for o in cands], vecs, k))
                if len(chosen) != k or len(set(chosen)) != k or not set(chosen) <= {o.cid for o in cands}:
                    raise ValueError(f'selection violated the limit: edge {e} k={k} chosen={chosen}')
                picked.update(chosen); sel_choice[e] = chosen
            for c in picked: sel_last[c] = rnd
            active = [c for c in raw_active if c in picked]
        for c in active: selected_count[c] += 1
        # Channel-state estimates (noisy) used by every policy; the realised trace decides delivery.
        if sel is None:   # the original draw order
            est_lat = {cid: nt['client_latency'][cid] * noise() for cid in active}; est_bw = {cid: nt['client_bandwidth'][cid] / noise() for cid in active}
        est_elat = {e: nt['edge_latency'][e] * noise() for e in range(E)}; est_ebw = {e: nt['edge_bandwidth'][e] / noise() for e in range(E)}
        members = {e: [cid for cid in active if edges[cid] == e] for e in range(E)}

        def est_budget(e, f):
            bh = est_elat[e] + (bits_of[f] / max(est_ebw[e] * 1e6, 1.0)) * 1000.0
            return S.edge_wait_budget_ms(deadline, bh, proc, guard)
        # ---- 1. adaptive compression: one fraction per edge ----
        frac = {}
        for e in range(E):
            feasible = []
            for f in RLC_FRACTIONS:
                b = est_budget(e, f); m = members[e]
                on_time = sum(1 for cid in m if est_lat[cid] + (bits_of[f] / max(est_bw[cid] * 1e6, 1.0)) * 1000.0 <= b)
                feasible.append(bool(m) and on_time >= max(1, int(math.ceil(cfg['edge_quorum_fraction'] * len(m)))))
            ref = edge_norm_ema[e] or 1.0
            frac[e] = float(ac.act(e, {'feasible': feasible, 'progress': progress, 'res_ratio': _norm(edge_res[e]) / max(ref, 1e-12)}))
            if frac[e] not in bits_of: raise ValueError(f'unsupported compression level {frac[e]}')
        # ---- 2. local training + 3. adaptive communication ----
        edge_records = defaultdict(list); client_bits_by_edge = defaultdict(int); saved_res = {}; client_outcome = {}
        client_attempt_bits = client_success_bits = 0; client_misses = skipped = 0; access_times = []
        access_ok = {}; access_bits = {}
        for cid in active:
            e = edges[cid]; base = edge_model[e] if holding[e] else global_model; f = frac[e]
            lm, report = S.local_train(base, clients[cid], local_cfg, seed=seed + 1000 * rnd + cid)
            d = S.delta(lm, base); eff = S.add_deltas(d, client_res[cid]); nrm = _norm(eff)
            ref = client_norm_ema[cid] or nrm
            pred_ms = est_lat[cid] + (bits_of[f] / max(est_bw[cid] * 1e6, 1.0)) * 1000.0
            send = bool(com.act(cid, {'pred_ms': pred_ms, 'budget_ms': est_budget(e, f), 'norm_ratio': nrm / max(ref, 1e-12), 'staleness': staleness[cid]}))
            if not send:
                client_res[cid] = eff; skipped += 1; staleness[cid] += 1; client_outcome[cid] = 'skip'
                if legacy_selector: sel.record_access(cid, float(nt['client_bandwidth'][cid]), float(nt['client_latency'][cid]), float(report['loss']), 0, False)
                continue
            client_norm_ema[cid] = nrm if client_norm_ema[cid] is None else 0.8 * client_norm_ema[cid] + 0.2 * nrm
            if f >= 1.0: transmitted, new_res, bits = eff, _zeros_like(eff), full_bits
            else: transmitted, new_res, bits = S.compress_error_feedback(d, client_res[cid], f)
            client_attempt_bits += bits; client_bits_by_edge[e] += bits
            ok, tx_ms = S.transmission_ok(bits, nt['client_latency'][cid], nt['client_bandwidth'][cid], deadline)
            access_times.append(tx_ms); access_ok[cid] = ok; access_bits[cid] = bits
            if legacy_selector: sel.record_access(cid, float(nt['client_bandwidth'][cid]), float(nt['client_latency'][cid]), float(report['loss']), bits, ok)
            if sel_tracker is not None: sel_tracker.update(cid, float(nt['client_bandwidth'][cid]), float(nt['client_latency'][cid]), ok, float(report['loss']))
            if not ok:
                client_misses += 1; states[cid]['reliability'] *= 0.90; client_res[cid] = eff
                staleness[cid] += 1; client_outcome[cid] = ('lost', bits); continue
            client_success_bits += bits; client_res[cid] = new_res; saved_res[cid] = eff
            states[cid]['reliability'] = min(1.0, 0.95 * states[cid]['reliability'] + 0.05)
            edge_records[e].append((cid, transmitted, d, clients[cid]['size'], tx_ms)); client_outcome[cid] = ('sent', bits)
        # ---- 4. edge aggregation (identical to run_fl's HAFI branch) ----
        edge_delta = {}; edge_access_max = {}; absorbed = set(); edge_quorum_misses = edge_no_arrival = 0
        for e in sorted(edge_records):
            group_sorted = sorted(edge_records[e], key=lambda x: x[4])
            bh_est = nt['edge_latency'][e] + (bits_of[frac[e]] / max(nt['edge_bandwidth'][e] * 1e6, 1.0)) * 1000.0
            wait_budget = S.edge_wait_budget_ms(deadline, bh_est, proc, guard)
            selected = [r for r in group_sorted if r[4] <= wait_budget]
            if not selected: edge_no_arrival += 1; continue
            if len(selected) < max(1, int(math.ceil(cfg['edge_quorum_fraction'] * len(group_sorted)))): edge_quorum_misses += 1; continue
            raw = [r[2] for r in selected]; reps = []; weighted = []; weights = []
            for j, (cid, td, rd, sz, tx_ms) in enumerate(selected):
                refd = S.leave_one_out_reference(raw, j, fallback=previous_global_delta, keys=['W1', 'b1'])
                sim = S.cosine_models(rd, refd, keys=['W1', 'b1'])
                rep = S.update_reputation(states[cid], sim, states[cid]['reliability']) if cfg.get('hafi_reputation', True) else 1.0
                weighted.append(td); weights.append(sz * (rep ** cfg.get('reputation_power', 4.0))); reps.append(rep)
            edge_delta[e] = S.add_models(weighted, weights); edge_access_max[e] = max(r[4] for r in selected)
            mass = float(sum(r[3] for r in selected)); rel = float(np.mean([states[r[0]]['reliability'] for r in selected]))
            last_cw[e] = S.edge_cloud_weight(mass, float(np.mean(reps)), rel, cfg.get('hafi_cloud_weight_mode', 'mass'), cfg.get('reputation_power', 4.0))
            absorbed.update(r[0] for r in selected)
        # ---- 5. communication scheduling: sync or hold, per edge ----
        accepted = []; accepted_w = []; backhaul_attempt_bits = backhaul_success_bits = 0; edge_outcome = {}
        edge_misses = held = synced = 0; delivered = set()
        for e in range(E):
            has_new = e in edge_delta
            if not has_new and not holding[e]: continue
            signal_norm = _norm(S.add_deltas(edge_res[e], edge_delta[e])) if has_new else _norm(edge_res[e])
            ref = edge_norm_ema[e] or signal_norm
            f = frac[e]; acc_max = edge_access_max.get(e, 0.0)
            bh_pred = est_elat[e] + (bits_of[f] / max(est_ebw[e] * 1e6, 1.0)) * 1000.0
            obs = {'hold_count': hold_count[e], 'bh_feasible': acc_max + proc + bh_pred <= deadline, 'drift_ratio': signal_norm / max(ref, 1e-12),
                   'progress': progress, 'mask': (True, hold_count[e] < RLC_TAU_MAX)}
            do_sync = bool(sch.act(e, obs)) or hold_count[e] >= RLC_TAU_MAX
            if not do_sync:
                base = edge_model[e] if holding[e] else global_model
                if has_new:
                    edge_res[e] = S.add_deltas(edge_res[e], edge_delta[e]); edge_model[e] = S.apply_delta(base, edge_delta[e])
                    delivered.update(cid for cid in absorbed if edges[cid] == e)
                elif edge_model[e] is None: edge_model[e] = S.clone(base)
                holding[e] = True; hold_count[e] += 1; held += 1; edge_outcome[e] = ('hold', 0); continue
            new_part = edge_delta[e] if has_new else _zeros_like(global_model); saved_edge = edge_res[e]
            if f >= 1.0: send_delta, leftover, bits = S.add_deltas(new_part, edge_res[e]), _zeros_like(global_model), full_bits
            else: send_delta, leftover, bits = S.compress_error_feedback(new_part, edge_res[e], f)
            backhaul_attempt_bits += bits
            bh_ms = nt['edge_latency'][e] + (bits / max(nt['edge_bandwidth'][e] * 1e6, 1.0)) * 1000.0
            e2e = S.end_to_end_ms(acc_max, bh_ms, proc)
            holding[e] = False; hold_count[e] = 0; edge_model[e] = None
            edge_norm_ema[e] = signal_norm if edge_norm_ema[e] is None else 0.8 * edge_norm_ema[e] + 0.2 * signal_norm
            if e2e > deadline:
                edge_misses += 1; edge_res[e] = S.add_deltas(new_part, saved_edge); edge_outcome[e] = ('miss', bits)
                delivered.update(cid for cid in absorbed if edges[cid] == e)
                continue
            edge_res[e] = leftover; backhaul_success_bits += bits; synced += 1; edge_outcome[e] = ('sync', bits)
            delivered.update(cid for cid in absorbed if edges[cid] == e)
            accepted.append(send_delta); accepted_w.append(last_cw[e])
        for cid, res in saved_res.items():
            if cid not in absorbed: client_res[cid] = res
        for cid in delivered: staleness[cid] = 0
        for cid in saved_res:
            if cid not in delivered: staleness[cid] += 1
        for cid in delivered: delivered_count[cid] += 1
        if accepted:
            old = global_model; global_model = S.apply_delta(global_model, S.add_models(accepted, accepted_w)); previous_global_delta = S.delta(global_model, old)
        if legacy_selector:
            sel.update_round(edge_records, previous_global_delta, full_bits, global_model, Xv, yv)
        # ---- 6. evaluation and rewards (validation pool only; the test set is used for reporting only) ----
        val_loss, val_acc = S.evaluate(global_model, Xv, yv); dl = (prev_val - val_loss) / max(prev_val, 1e-6); prev_val = val_loss
        shared = RLC_LOSS_SCALE * dl
        for e in range(E):
            m = members[e]
            bits_e = client_bits_by_edge[e] + (edge_outcome.get(e, (None, 0))[1])
            deliv = sum(1 for cid in m if cid in delivered) / max(len(m), 1)
            miss = 1.0 if edge_outcome.get(e, (None, 0))[0] == 'miss' else 0.0
            _give(ac, 'ac', e, shared + 0.5 * deliv - RLC_LAMBDA * bits_e / (full_bits * (len(m) + 1)) - RLC_MISS_PENALTY * miss)
        for cid, out in client_outcome.items():
            if out == 'skip': r = -RLC_COM_SKIP_COST * staleness[cid]
            else:
                kind, b = out; ok = cid in delivered
                r = (1.0 if ok else -RLC_MISS_PENALTY) - RLC_LAMBDA * b / full_bits
            r -= 1.0
            _give(com, 'com', cid, r)
        for e, (kind, b) in edge_outcome.items():
            _give(sch, 'sch', e, shared - RLC_LAMBDA * b / full_bits - (RLC_MISS_PENALTY if kind == 'miss' else 0.0))
        if sel is not None and not legacy_selector and sel_needs_reward:
            cands = [(r_[0], r_[2], r_[3], access_bits[r_[0]]) for e_ in edge_records for r_ in edge_records[e_]]
            loo = _loo_rewards(cands, global_model, Xv, yv, full_bits)
            for e, chosen in sel_choice.items():
                for cid in chosen:
                    if client_outcome.get(cid) == 'skip': r = 0.0            # chosen but the (frozen) client policy skipped
                    elif cid in loo: r = loo[cid]                              # delivered to its edge on time
                    else: r = -RLC_MISS_PENALTY                                # sent but missed the access deadline
                    _give(sel, 'sel', cid, r)
        info = {'round': rnd, 'progress': progress, 'val_loss': float(val_loss), 'delivered_rate': len(delivered) / max(len(active), 1),
                'n_active': len(active), 'n_available': len(raw_active)}
        for p in (sel, ac, com, sch):
            if p is not None and hasattr(p, 'end_round'): p.end_round(info)
        test_loss, test_acc = S.evaluate(global_model, Xte, yte)
        n_act = max(len(active), 1)
        rows.append({'dataset': dataset_name, 'seed': seed, 'round': rnd + 1, 'primary_accuracy': float(test_acc), 'test_loss': float(test_loss), 'val_loss': float(val_loss), 'val_accuracy': float(val_acc),
                     'client_uplink_bits': client_attempt_bits, 'successful_client_uplink_bits': client_success_bits,
                     'backhaul_bits': backhaul_attempt_bits, 'successful_backhaul_bits': backhaul_success_bits,
                     'total_communication_bits': client_attempt_bits + backhaul_attempt_bits, 'cloud_facing_bits': backhaul_attempt_bits,
                     'client_deadline_misses': client_misses, 'edge_e2e_deadline_misses': edge_misses, 'edge_quorum_misses': edge_quorum_misses,
                     'edge_no_arrival_count': edge_no_arrival, 'skipped_clients': skipped, 'held_edges': held, 'synced_edges': synced,
                     'mean_fraction': float(np.mean(list(frac.values()))), 'delivered_client_rate': len(delivered) / n_act,
                     'mean_access_tx_ms': float(np.mean(access_times)) if access_times else np.nan,
                     'available_clients': len(raw_active), 'selected_clients': len(active), 'delivered_clients': len(delivered),
                     'attempted_uploads': len(access_ok)})
        if trace is not None:   # optional per-round decision log (demo / inspection); does not affect the run
            if rnd == 0: trace.append({'edge_of': {int(c): int(e) for c, e in edges.items()}, 'n_clients': n, 'n_edges': E})
            st = {}
            for c in range(n):
                if c not in raw_active: st[c] = 'off'
                elif c not in client_outcome: st[c] = 'idle'
                elif client_outcome[c] == 'skip': st[c] = 'skip'
                elif client_outcome[c][0] == 'lost': st[c] = 'late'
                else: st[c] = 'delivered' if c in delivered else 'dropped'
            trace.append({'round': rnd + 1, 'acc': float(test_acc), 'val_acc': float(val_acc),
                          'bits': int(client_attempt_bits + backhaul_attempt_bits), 'cloud_bits': int(backhaul_attempt_bits),
                          'clients': [st[c] for c in range(n)],
                          'edges': [{'fraction': frac[e], 'action': edge_outcome.get(e, ('idle', 0))[0], 'holds': hold_count[e]} for e in range(E)]})
    for p in (ac, com, sch, sel):
        if p is not None and hasattr(p, 'end_episode'): p.end_episode()
    df = pd.DataFrame(rows)
    df.attrs['selected_count'] = selected_count.tolist(); df.attrs['delivered_count'] = delivered_count.tolist()
    df.attrs['jain_selected'] = jain_index({i: int(v) for i, v in enumerate(selected_count)})
    df.attrs['jain_delivered'] = jain_index({i: int(v) for i, v in enumerate(delivered_count)})
    df.attrs['reward_sums'] = dict(reward_sums); df.attrs['reward_counts'] = dict(reward_counts)
    return df
