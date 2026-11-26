"""Fixed policies, heuristics and tabular Q-learning.

`FitDeadlineCompression`, `SkipIfLate`, `PeriodicSync`, `QAgent`, the state encoders and `make_q` are copied from
RL/communication/*/ (cell 17) and must stay unchanged: they are the existing baselines.

New here: observation featurizers shared by every learner of a track (same information access for DQN, DDQN, PPO,
MAPPO and the tabular agents), and `TabularSelectQ` for the client-selection track.
"""
from collections import defaultdict
import numpy as np
import pandas as pd

from .env import FixedPolicy, RLC_FRACTIONS, RLC_DEFAULT_FRACTION, RLC_TAU_MAX

RLC_GAMMA = 0.9
RLC_ALPHA = 0.15
RLC_EPS = (0.30, 0.05)


class FitDeadlineCompression(FixedPolicy):
    """Largest fraction (optionally capped) that the CSI estimate says will meet the deadline for a quorum."""
    def __init__(self, cap=1.0): self.cap = cap
    def act(self, ent, obs):
        ok = [f for f, feas in zip(RLC_FRACTIONS, obs['feasible']) if feas and f <= self.cap + 1e-12]
        return max(ok) if ok else min(RLC_FRACTIONS)


class SkipIfLate(FixedPolicy):
    """Client heuristic: skip the upload when the CSI estimate says it would miss the edge wait budget."""
    def act(self, ent, obs): return obs['pred_ms'] <= obs['budget_ms']


class PeriodicSync(FixedPolicy):
    """Edge heuristic: sync every tau rounds."""
    def __init__(self, tau): self.tau = tau
    def act(self, ent, obs): return obs['hold_count'] + 1 >= self.tau


class QAgent:
    """Tabular Q-learning shared by all entities of one tier (all edges, or all clients).
    Ties (e.g. unseen states) fall back to the default action, so an untrained agent behaves like the worklet."""
    def __init__(self, actions, default, state_fn, gamma=RLC_GAMMA, alpha=RLC_ALPHA, seed=0):
        self.actions = list(actions); self.default = self.actions.index(default); self.state_fn = state_fn
        self.gamma = gamma; self.alpha = alpha; self.eps = 0.0; self.learning = False
        self.Q = defaultdict(lambda: np.zeros(len(self.actions))); self.rng = np.random.default_rng(seed)
        self.cur = {}; self.pending = {}; self.updates = 0
    def _greedy(self, s):
        q = self.Q[s]
        return self.default if q.max() - q[self.default] <= 1e-12 else int(np.argmax(q))
    def _update(self, s, a, r, s_next):
        target = r if s_next is None else r + self.gamma * float(self.Q[s_next].max())
        self.Q[s][a] += self.alpha * (target - self.Q[s][a]); self.updates += 1
    def act(self, ent, obs):
        s = self.state_fn(obs)
        if self.learning and ent in self.pending:
            ps, pa, pr = self.pending.pop(ent); self._update(ps, pa, pr, s)
        a = int(self.rng.integers(len(self.actions))) if (self.learning and self.rng.random() < self.eps) else self._greedy(s)
        self.cur[ent] = (s, a)
        return self.actions[a]
    def reward(self, ent, r):
        if ent in self.cur:
            s, a = self.cur.pop(ent)
            if self.learning: self.pending[ent] = (s, a, float(r))
    def end_episode(self):
        if self.learning:
            for ent, (s, a, r) in self.pending.items(): self._update(s, a, r, None)
        self.pending.clear(); self.cur.clear()
    def table(self):
        return pd.DataFrame([{'state': str(s), **{str(self.actions[i]): float(q[i]) for i in range(len(q))},
                              'greedy': str(self.actions[int(np.argmax(q))])} for s, q in self.Q.items()])
    # pickling: defaultdict(lambda) cannot be pickled
    def __getstate__(self):
        d = dict(self.__dict__); d['Q'] = dict(self.Q); return d
    def __setstate__(self, d):
        q = d.pop('Q'); self.__dict__.update(d); n = len(self.actions)
        self.Q = defaultdict(lambda: np.zeros(n)); self.Q.update(q)


def _bucket(x, edges):
    return int(np.searchsorted(np.asarray(edges), x, side='right'))


def ac_state(o):
    feas = [i for i, f in enumerate(o['feasible']) if f]
    return (max(feas) if feas else -1, _bucket(o['progress'], [1 / 3, 2 / 3]), _bucket(o['res_ratio'], [0.5, 1.5]))
def com_state(o):
    return (_bucket(o['pred_ms'] / max(o['budget_ms'], 1e-6), [0.6, 1.0]), _bucket(o['norm_ratio'], [0.7, 1.3]), min(o['staleness'], 3))
def sch_state(o):
    return (o['hold_count'], int(o['bh_feasible']), _bucket(o['drift_ratio'], [0.8, 1.6]), _bucket(o['progress'], [1 / 3, 2 / 3]))


def make_q(kind, gamma, seed, alpha=RLC_ALPHA):
    if kind == 'AC':  return QAgent(RLC_FRACTIONS, RLC_DEFAULT_FRACTION, ac_state, gamma=gamma, alpha=alpha, seed=seed)
    if kind == 'COM': return QAgent((True, False), True, com_state, gamma=gamma, alpha=alpha, seed=seed)
    if kind == 'SCH': return QAgent((True, False), True, sch_state, gamma=gamma, alpha=alpha, seed=seed)
    if kind == 'SEL': return TabularSelectQ(gamma=gamma, alpha=alpha, seed=seed)
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------------------------
# Observation featurizers: the continuous versions of exactly the variables the tabular encoders discretise.
# Every learner of a track sees the same information; only the representation differs.
# ---------------------------------------------------------------------------------------------------------------
def _c(x, hi=3.0): return float(np.clip(x, 0.0, hi)) / hi

def ac_features(o):   # 7: feasibility of each supported level, progress, edge residual load
    return np.array([float(f) for f in o['feasible']] + [float(o['progress']), _c(o['res_ratio'])], dtype=np.float64)
def com_features(o):  # 3: predicted lateness vs budget, update size vs usual, rounds since last delivery
    return np.array([_c(o['pred_ms'] / max(o['budget_ms'], 1e-6)), _c(o['norm_ratio']), min(o['staleness'], 3) / 3.0], dtype=np.float64)
def sch_features(o):  # 4: holds so far, predicted backhaul feasibility, pending drift, progress
    return np.array([o['hold_count'] / RLC_TAU_MAX, float(o['bh_feasible']), _c(o['drift_ratio']), float(o['progress'])], dtype=np.float64)

def ac_mask(o): return np.ones(len(RLC_FRACTIONS), dtype=bool)
def com_mask(o): return np.ones(2, dtype=bool)
def sch_mask(o): return np.asarray(o.get('mask', (True, o['hold_count'] < RLC_TAU_MAX)), dtype=bool)

# Selection: the 10-D context the existing LinUCB/Thompson selectors use (client_selection.ipynb `_obs_to_vec`):
# [1, est. throughput, est. latency, deadline-success EMA, predicted slack, log data size, label entropy,
#  staleness, shadow reputation, last local loss]. All are EMA estimates from past rounds (no current-round trace).
SEL_DIM = 10

TRACK_SPECS = {
    # track: (tier, actions, default action, featurizer, mask)
    'AC':  ('edge',   tuple(RLC_FRACTIONS), RLC_DEFAULT_FRACTION, ac_features, ac_mask),
    'COM': ('client', (True, False), True, com_features, com_mask),
    'SCH': ('edge',   (True, False), True, sch_features, sch_mask),
}


class TabularSelectQ:
    """Tabular Q-learning for client selection with the same factorisation as the DQN selectors: each available client
    has actions {not selected, selected}; an edge picks the k clients with the largest Q(selected) - Q(not selected).
    Unselected clients receive reward 0 (they neither train nor communicate). State: discretised slack, deadline
    success EMA, staleness and shadow reputation from the shared 10-D context."""
    needs_reward = True
    def __init__(self, gamma=RLC_GAMMA, alpha=RLC_ALPHA, seed=0):
        self.gamma = gamma; self.alpha = alpha; self.eps = 0.0; self.learning = False
        self.Q = {}; self.rng = np.random.default_rng(seed); self.cur = {}; self.pending = {}; self.updates = 0
    @staticmethod
    def state(x):
        return (_bucket(x[4], [0.1, 0.4]), _bucket(x[3], [0.5, 0.8]), _bucket(x[7], [0.05, 0.15]), _bucket(x[8], [0.5, 0.8]))
    def _q(self, s): return self.Q.setdefault(s, np.zeros(2))
    def _update(self, s, a, r, s_next):
        target = r if s_next is None else r + self.gamma * float(self._q(s_next).max())
        q = self._q(s); q[a] += self.alpha * (target - q[a]); self.updates += 1
    def select(self, edge, cids, vecs, k):
        states = [self.state(x) for x in vecs]
        if self.learning:
            for cid, s in zip(cids, states):
                if cid in self.pending:
                    ps, pa, pr = self.pending.pop(cid); self._update(ps, pa, pr, s)
        if self.learning and self.rng.random() < self.eps:
            idx = self.rng.choice(len(cids), size=k, replace=False).tolist()
        else:
            adv = np.array([self._q(s)[1] - self._q(s)[0] for s in states])
            tie = self.rng.permutation(len(cids)) if self.learning else np.arange(len(cids))
            idx = sorted(range(len(cids)), key=lambda i: (-adv[i], tie[i]))[:k]
        chosen = set(idx)
        for i, (cid, s) in enumerate(zip(cids, states)):
            a = 1 if i in chosen else 0
            if a: self.cur[cid] = (s, 1)
            elif self.learning: self.pending[cid] = (s, 0, 0.0)
        return [cids[i] for i in idx]
    def reward(self, cid, r):
        if cid in self.cur:
            s, a = self.cur.pop(cid)
            if self.learning: self.pending[cid] = (s, a, float(r))
    def end_round(self, info): pass
    def end_episode(self):
        if self.learning:
            for cid, (s, a, r) in self.pending.items(): self._update(s, a, r, None)
        self.pending.clear(); self.cur.clear()
