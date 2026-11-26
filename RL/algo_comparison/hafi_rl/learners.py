"""DQN, Double DQN, PPO (independent, decentralised critic) and MAPPO (centralised critic) in NumPy.

All learners control many entities of one tier (every edge, or every client) with one shared network, exactly like
the tabular QAgent. Decisions are factorised per entity; actions are masked where the environment has a hard limit
(SCH: no hold after TAU_MAX holds; selection: only available clients, exactly k per edge).

Information access: an actor/Q-network only sees the entity's featurised observation (policies.TRACK_SPECS), which is
deployment-available. MAPPO's critic additionally sees a centralised state built from all entities' observations in
the round plus the previous round's public summary (validation loss, delivery rate); it is used only during training.
"""
import math
import numpy as np

# ------------------------------------------------------------------------------------------------ network + optimiser
class MLP:
    def __init__(self, sizes, rng, out_scale=1.0):
        self.W = []; self.b = []
        for i, (a, c) in enumerate(zip(sizes[:-1], sizes[1:])):
            scale = out_scale if i == len(sizes) - 2 else 1.0
            self.W.append((rng.standard_normal((a, c)) * scale * math.sqrt(1.0 / a)).astype(np.float64))
            self.b.append(np.zeros(c))
    def params(self): return self.W + self.b
    def forward(self, X):
        self._acts = [X]; h = X
        for i in range(len(self.W)):
            h = h @ self.W[i] + self.b[i]
            if i < len(self.W) - 1: h = np.tanh(h)
            self._acts.append(h)
        return h
    def backward(self, dout):
        gW = [None] * len(self.W); gb = [None] * len(self.b); g = dout
        for i in reversed(range(len(self.W))):
            gW[i] = self._acts[i].T @ g; gb[i] = g.sum(0)
            if i > 0: g = (g @ self.W[i].T) * (1.0 - self._acts[i] ** 2)
        return gW + gb
    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]; self.b = [b.copy() for b in other.b]


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, clip=10.0):
        self.lr = lr; self.b1 = b1; self.b2 = b2; self.eps = eps; self.clip = clip; self.t = 0
        self.m = [np.zeros_like(p) for p in params]; self.v = [np.zeros_like(p) for p in params]
    def step(self, params, grads):
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
        if not np.isfinite(norm): raise FloatingPointError('non-finite gradient')
        if norm > self.clip: grads = [g * (self.clip / norm) for g in grads]
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g; v *= self.b2; v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t); vh = v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


def _masked_softmax(logits, mask):
    z = np.where(mask, logits, -1e9); z = z - z.max(axis=-1, keepdims=True); e = np.exp(z) * mask
    return e / e.sum(axis=-1, keepdims=True)


class _Base:
    needs_reward = True
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed); self.learning = False; self.eps = 0.0
        self.updates = 0; self.env_steps = 0
        self.ctx = None   # scenario context appended to every observation (pooled final model); None for v1 policies
    def _aug(self, x):
        ctx = getattr(self, 'ctx', None)   # v1 pickles predate this field
        return x if ctx is None else np.concatenate([x, ctx])
    def end_round(self, info): pass


# ------------------------------------------------------------------------------------------------ DQN / Double DQN
class DQNAgent(_Base):
    """Per-entity DQN with replay and a target network. double=True gives Double DQN (online argmax, target value)."""
    def __init__(self, actions, featurize, mask_fn, obs_dim, gamma=0.9, lr=1e-3, double=False, seed=0, hidden=64,
                 batch=64, buffer=20000, warmup=256, updates_per_round=4, target_every=200):
        super().__init__(seed)
        self.actions = list(actions); self.featurize = featurize; self.mask_fn = mask_fn; self.gamma = gamma; self.double = double
        self.net = MLP([obs_dim, hidden, hidden, len(self.actions)], self.rng); self.tgt = MLP([obs_dim, hidden, hidden, len(self.actions)], self.rng)
        self.tgt.copy_from(self.net); self.opt = Adam(self.net.params(), lr=lr)
        self.batch = batch; self.cap = buffer; self.warmup = warmup; self.upr = updates_per_round; self.target_every = target_every
        self.buf = []; self.pos = 0; self.cur = {}; self.pending = {}
    def _push(self, tr):
        if len(self.buf) < self.cap: self.buf.append(tr)
        else: self.buf[self.pos] = tr; self.pos = (self.pos + 1) % self.cap
    def _greedy(self, x, mask):
        q = self.net.forward(x[None])[0]; return int(np.argmax(np.where(mask, q, -np.inf)))
    def act(self, ent, obs):
        x = self._aug(self.featurize(obs)); mask = self.mask_fn(obs)
        if self.learning and ent in self.pending:
            px, pa, pr = self.pending.pop(ent); self._push((px, pa, pr, x, mask, 0.0))
        if self.learning and self.rng.random() < self.eps: a = int(self.rng.choice(np.flatnonzero(mask)))
        else: a = self._greedy(x, mask)
        self.cur[ent] = (x, a); self.env_steps += 1
        return self.actions[a]
    def reward(self, ent, r):
        if ent in self.cur:
            x, a = self.cur.pop(ent)
            if self.learning: self.pending[ent] = (x, a, float(r))
    def _train_step(self):
        idx = self.rng.integers(len(self.buf), size=self.batch)
        X = np.stack([self.buf[i][0] for i in idx]); A = np.array([self.buf[i][1] for i in idx]); Rw = np.array([self.buf[i][2] for i in idx])
        X2 = np.stack([self.buf[i][3] for i in idx]); M2 = np.stack([self.buf[i][4] for i in idx]); D = np.array([self.buf[i][5] for i in idx])
        q2t = self.tgt.forward(X2)
        if self.double:
            a2 = np.argmax(np.where(M2, self.net.forward(X2), -np.inf), axis=1); nxt = q2t[np.arange(len(idx)), a2]
        else:
            nxt = np.where(M2, q2t, -np.inf).max(axis=1)
        y = Rw + self.gamma * (1.0 - D) * nxt
        q = self.net.forward(X); err = q[np.arange(len(idx)), A] - y
        g = np.zeros_like(q); g[np.arange(len(idx)), A] = np.clip(err, -1.0, 1.0) / len(idx)   # Huber gradient
        self.opt.step(self.net.params(), self.net.backward(g)); self.updates += 1
        if self.updates % self.target_every == 0: self.tgt.copy_from(self.net)
    def end_round(self, info):
        if self.learning and len(self.buf) >= self.warmup:
            for _ in range(self.upr): self._train_step()
    def end_episode(self):
        if self.learning:
            for ent, (x, a, r) in self.pending.items():
                self._push((x, a, r, np.zeros_like(x), np.ones(len(self.actions), dtype=bool), 1.0))
        self.pending.clear(); self.cur.clear()


# ------------------------------------------------------------------------------------------------ PPO / MAPPO
def _central_state(feats, prev):
    """Centralised critic input: mean / min / max of all entities' features this round + previous round's summary."""
    F = np.stack(feats)
    return np.concatenate([F.mean(0), F.min(0), F.max(0), [len(feats) / 40.0, prev['progress'], prev['val_loss'] / 3.0, prev['delivered_rate']]])


class PPOAgent(_Base):
    """Shared actor over entities. central=False: independent PPO with a per-entity critic V(o_i).
    central=True: MAPPO, critic V(s) on the centralised state (training only; acting never uses it)."""
    def __init__(self, actions, featurize, mask_fn, obs_dim, gamma=0.9, lam=0.95, lr=1e-3, central=False, seed=0, hidden=64,
                 epochs=4, minibatch=64, clip=0.2, vf_coef=0.5, ent_coef=0.01):
        super().__init__(seed)
        self.actions = list(actions); self.featurize = featurize; self.mask_fn = mask_fn; self.gamma = gamma; self.lam = lam
        self.central = central; self.obs_dim = obs_dim
        self.pi = MLP([obs_dim, hidden, hidden, len(self.actions)], self.rng, out_scale=0.01)
        cdim = 3 * obs_dim + 4 if central else obs_dim
        self.vf = MLP([cdim, hidden, hidden, 1], self.rng, out_scale=1.0)
        self.opt_pi = Adam(self.pi.params(), lr=lr); self.opt_vf = Adam(self.vf.params(), lr=lr)
        self.epochs = epochs; self.mb = minibatch; self.clip = clip; self.vf_coef = vf_coef; self.ent_coef = ent_coef
        self.traj = {}; self.round_steps = []; self.prev = {'progress': 0.0, 'val_loss': 0.0, 'delivered_rate': 1.0}
        self.last = {}
    def act(self, ent, obs):
        x = self._aug(self.featurize(obs)); mask = self.mask_fn(obs)
        p = _masked_softmax(self.pi.forward(x[None])[0], mask)
        a = int(self.rng.choice(len(p), p=p)) if self.learning else int(np.argmax(np.where(mask, p, -1.0)))
        self.env_steps += 1
        if self.learning:
            step = {'x': x, 'mask': mask, 'a': a, 'logp': float(np.log(p[a] + 1e-12)), 'r': 0.0, 'cs': None}
            self.traj.setdefault(ent, []).append(step); self.last[ent] = step; self.round_steps.append(step)
        return self.actions[a]
    def reward(self, ent, r):
        if self.learning and ent in self.last: self.last.pop(ent)['r'] += float(r)
    def end_round(self, info):
        if self.learning and self.central and self.round_steps:
            cs = _central_state([s['x'] for s in self.round_steps], self.prev)
            for s in self.round_steps: s['cs'] = cs
        self.round_steps = []; self.last = {}
        self.prev = {'progress': info['progress'], 'val_loss': info['val_loss'], 'delivered_rate': info['delivered_rate']}
    def _values(self, steps):
        Z = np.stack([s['cs'] if self.central else s['x'] for s in steps]); return self.vf.forward(Z)[:, 0], Z
    def end_episode(self):
        if not self.learning:
            self.traj = {}; self.round_steps = []; self.last = {}; return
        if self.central and self.round_steps: self.end_round(dict(self.prev))
        steps_all = []; adv_all = []; ret_all = []
        for ent, steps in self.traj.items():
            steps = [s for s in steps if (s['cs'] is not None or not self.central)]
            if not steps: continue
            v, _ = self._values(steps); adv = np.zeros(len(steps)); gae = 0.0
            for t in reversed(range(len(steps))):
                nv = v[t + 1] if t + 1 < len(steps) else 0.0
                delta = steps[t]['r'] + self.gamma * nv - v[t]; gae = delta + self.gamma * self.lam * gae; adv[t] = gae
            steps_all += steps; adv_all.append(adv); ret_all.append(adv + v)
        self.traj = {}; self.round_steps = []; self.last = {}
        if not steps_all: return
        adv = np.concatenate(adv_all); ret = np.concatenate(ret_all)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        X = np.stack([s['x'] for s in steps_all]); M = np.stack([s['mask'] for s in steps_all])
        A = np.array([s['a'] for s in steps_all]); LP = np.array([s['logp'] for s in steps_all])
        Z = np.stack([s['cs'] if self.central else s['x'] for s in steps_all])
        n = len(A)
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for st in range(0, n, self.mb):
                b = perm[st:st + self.mb]
                p = _masked_softmax(self.pi.forward(X[b]), M[b]); pa = p[np.arange(len(b)), A[b]]
                ratio = np.exp(np.log(pa + 1e-12) - LP[b]); ab = adv[b]
                unclipped = ratio * ab; active = ~(((ratio > 1 + self.clip) & (ab > 0)) | ((ratio < 1 - self.clip) & (ab < 0)))
                # d(-surrogate)/dlogits for the chosen action, plus entropy bonus
                dlogp = -(ab * ratio * active) / len(b)
                g = -p * dlogp[:, None]; g[np.arange(len(b)), A[b]] += dlogp
                logp_all = np.log(p + 1e-12) * M[b]; H = -(p * logp_all).sum(1, keepdims=True)
                g += self.ent_coef * p * (logp_all + H) / len(b)
                g *= M[b]
                self.opt_pi.step(self.pi.params(), self.pi.backward(g))
                vpred = self.vf.forward(Z[b])[:, 0]; gv = (self.vf_coef * 2.0 * (vpred - ret[b]) / len(b))[:, None]
                self.opt_vf.step(self.vf.params(), self.vf.backward(gv)); self.updates += 1


# ------------------------------------------------------------------------------------------------ selection learners
class DQNSelect(_Base):
    """Client selection with per-client Q(o, {not selected, selected}); an edge takes the top-k advantage
    Q(sel)-Q(not). Exploration: with probability eps an edge picks a uniformly random k-subset."""
    def __init__(self, obs_dim, gamma=0.9, lr=1e-3, double=False, seed=0, hidden=64, batch=64, buffer=20000, warmup=256,
                 updates_per_round=4, target_every=200):
        super().__init__(seed)
        self.gamma = gamma; self.double = double
        self.net = MLP([obs_dim, hidden, hidden, 2], self.rng); self.tgt = MLP([obs_dim, hidden, hidden, 2], self.rng); self.tgt.copy_from(self.net)
        self.opt = Adam(self.net.params(), lr=lr); self.batch = batch; self.cap = buffer; self.warmup = warmup
        self.upr = updates_per_round; self.target_every = target_every; self.buf = []; self.pos = 0; self.cur = {}; self.pending = {}
    _push = DQNAgent._push
    _train_step = DQNAgent._train_step
    end_round = DQNAgent.end_round
    @property
    def actions(self): return [0, 1]
    def select(self, edge, cids, vecs, k):
        if self.learning:
            for cid, x in zip(cids, vecs):
                if cid in self.pending:
                    px, pa, pr = self.pending.pop(cid); self._push((px, pa, pr, x, np.ones(2, dtype=bool), 0.0))
        if self.learning and self.rng.random() < self.eps:
            idx = self.rng.choice(len(cids), size=k, replace=False).tolist()
        else:
            q = self.net.forward(vecs); adv = q[:, 1] - q[:, 0]; idx = list(np.argsort(-adv, kind='stable')[:k])
        chosen = set(idx); self.env_steps += 1
        for i, (cid, x) in enumerate(zip(cids, vecs)):
            if i in chosen: self.cur[cid] = (x, 1)
            elif self.learning: self.pending[cid] = (x, 0, 0.0)
        return [cids[i] for i in idx]
    def reward(self, cid, r):
        if cid in self.cur:
            x, a = self.cur.pop(cid)
            if self.learning: self.pending[cid] = (x, a, float(r))
    def end_episode(self):
        if self.learning:
            for cid, (x, a, r) in self.pending.items():
                self._push((x, a, r, np.zeros_like(x), np.ones(2, dtype=bool), 1.0))
        self.pending.clear(); self.cur.clear()


def _pl_logp_grad(scores, order):
    """Plackett-Luce log-probability of picking `order` (without replacement) and its gradient w.r.t. scores."""
    remaining = np.ones(len(scores), dtype=bool); logp = 0.0; g = np.zeros(len(scores))
    for c in order:
        s = np.where(remaining, scores, -np.inf); m = s.max(); e = np.exp(s - m); e[~remaining] = 0.0; p = e / e.sum()
        logp += scores[c] - (m + math.log(e.sum())); g -= p; g[c] += 1.0; remaining[c] = False
    return logp, g


class PPOSelect(_Base):
    """Client selection with PPO. The entity is the edge; the action is an ordered k-subset of the available clients
    sampled from a Plackett-Luce distribution over per-client scores (shared actor on the 10-D client context).
    Reward of an edge decision = mean reward of the clients it selected. central=True gives MAPPO."""
    def __init__(self, obs_dim, gamma=0.9, lam=0.95, lr=1e-3, central=False, seed=0, hidden=64, epochs=4, minibatch=32,
                 clip=0.2, vf_coef=0.5, ent_coef=0.01, n_edges=4):
        super().__init__(seed)
        self.gamma = gamma; self.lam = lam; self.central = central; self.obs_dim = obs_dim; self.n_edges = n_edges
        self.pi = MLP([obs_dim, hidden, hidden, 1], self.rng, out_scale=0.01)
        edim = 2 * obs_dim + 1
        self.vf = MLP([edim * n_edges + 4 if central else edim, hidden, hidden, 1], self.rng)
        self.opt_pi = Adam(self.pi.params(), lr=lr); self.opt_vf = Adam(self.vf.params(), lr=lr)
        self.epochs = epochs; self.mb = minibatch; self.clip = clip; self.vf_coef = vf_coef; self.ent_coef = ent_coef
        self.traj = {}; self.cid_step = {}; self.round_steps = {}; self.prev = {'progress': 0.0, 'val_loss': 0.0, 'delivered_rate': 1.0}
    @staticmethod
    def _edge_summary(vecs):
        return np.concatenate([vecs.mean(0), vecs.max(0), [len(vecs) / 10.0]])
    def select(self, edge, cids, vecs, k):
        scores = self.pi.forward(vecs)[:, 0]
        if self.learning:
            order = []; remaining = np.ones(len(cids), dtype=bool)
            for _ in range(k):
                s = np.where(remaining, scores, -np.inf); p = np.exp(s - s.max()); p /= p.sum()
                c = int(self.rng.choice(len(cids), p=p)); order.append(c); remaining[c] = False
        else:
            order = list(np.argsort(-scores, kind='stable')[:k])
        self.env_steps += 1
        if self.learning:
            logp, _ = _pl_logp_grad(scores, order)
            step = {'vecs': vecs, 'order': order, 'logp': logp, 'r': 0.0, 'n_r': 0, 'es': self._edge_summary(vecs), 'cs': None}
            self.traj.setdefault(edge, []).append(step); self.round_steps[edge] = step
            for i in order: self.cid_step[cids[i]] = step
        return [cids[i] for i in order]
    def reward(self, cid, r):
        if self.learning and cid in self.cid_step:
            s = self.cid_step.pop(cid); s['r'] += float(r); s['n_r'] += 1
    def end_round(self, info):
        for s in self.round_steps.values():
            if s['n_r']: s['r'] /= s['n_r']; s['n_r'] = 0
        if self.learning and self.central and self.round_steps:
            parts = [self.round_steps[e]['es'] if e in self.round_steps else np.zeros(2 * self.obs_dim + 1) for e in range(self.n_edges)]
            cs = np.concatenate(parts + [[self.prev['progress'], self.prev['val_loss'] / 3.0, self.prev['delivered_rate'], len(self.round_steps) / self.n_edges]])
            for s in self.round_steps.values(): s['cs'] = cs
        self.round_steps = {}; self.cid_step = {}
        self.prev = {'progress': info['progress'], 'val_loss': info['val_loss'], 'delivered_rate': info['delivered_rate']}
    def end_episode(self):
        if not self.learning:
            self.traj = {}; self.round_steps = {}; self.cid_step = {}; return
        steps_all = []; adv_all = []; ret_all = []
        for e, steps in self.traj.items():
            steps = [s for s in steps if (s['cs'] is not None or not self.central)]
            if not steps: continue
            Z = np.stack([s['cs'] if self.central else s['es'] for s in steps]); v = self.vf.forward(Z)[:, 0]
            adv = np.zeros(len(steps)); gae = 0.0
            for t in reversed(range(len(steps))):
                nv = v[t + 1] if t + 1 < len(steps) else 0.0
                delta = steps[t]['r'] + self.gamma * nv - v[t]; gae = delta + self.gamma * self.lam * gae; adv[t] = gae
            steps_all += steps; adv_all.append(adv); ret_all.append(adv + v)
        self.traj = {}; self.round_steps = {}; self.cid_step = {}
        if not steps_all: return
        adv = np.concatenate(adv_all); ret = np.concatenate(ret_all); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        Z = np.stack([s['cs'] if self.central else s['es'] for s in steps_all]); n = len(steps_all)
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for st in range(0, n, self.mb):
                b = perm[st:st + self.mb]
                # actor: one forward over the concatenated candidate sets of the minibatch
                sizes = [len(steps_all[i]['vecs']) for i in b]; V = np.concatenate([steps_all[i]['vecs'] for i in b])
                S_ = self.pi.forward(V)[:, 0]; gS = np.zeros_like(S_); off = 0
                for j, i in enumerate(b):
                    s = S_[off:off + sizes[j]]; st_ = steps_all[i]
                    logp, glp = _pl_logp_grad(s, st_['order']); ratio = math.exp(logp - st_['logp']); a_ = adv[i]
                    active = not ((ratio > 1 + self.clip and a_ > 0) or (ratio < 1 - self.clip and a_ < 0))
                    g = -(a_ * ratio * active) * glp / len(b)
                    p1 = np.exp(s - s.max()); p1 /= p1.sum(); lp1 = np.log(p1 + 1e-12); H = -(p1 * lp1).sum()
                    g += self.ent_coef * p1 * (lp1 + H) / len(b)          # entropy of the first pick
                    gS[off:off + sizes[j]] = g; off += sizes[j]
                self.opt_pi.step(self.pi.params(), self.pi.backward(gS[:, None]))
                vpred = self.vf.forward(Z[b])[:, 0]; gv = (self.vf_coef * 2.0 * (vpred - ret[b]) / len(b))[:, None]
                self.opt_vf.step(self.vf.params(), self.vf.backward(gv)); self.updates += 1


# ------------------------------------------------------------------------------------------------ bandit for client selection (final model)
class LinTSSelect(_Base):
    """Contextual combinatorial bandit for client selection (final joint model): Thompson sampling on a shared Bayesian
    linear model of a selected client's reward, r ~ theta . phi(x), with phi = [x, x^2] (x = client context + this
    round's noisy CSI estimate + scenario context). Each edge samples one theta and takes the top-k scores; only selected
    clients are observed (bandit feedback). Learns across training episodes; frozen evaluation uses the posterior mean.
    gamma = 0 by construction: no bootstrapping across rounds."""
    wants_csi = True
    def __init__(self, v=0.2, lam=1.0, seed=0):
        super().__init__(seed); self.v = v; self.lam = lam; self.A = None; self.b = None; self.mu = None; self.L = None; self.cur = {}
    def _phi(self, vecs):
        X = np.asarray(vecs, float)
        if self.ctx is not None: X = np.column_stack([X, np.tile(self.ctx, (len(X), 1))])
        return np.column_stack([X, X ** 2])
    def _refresh(self):
        self.mu = np.linalg.solve(self.A, self.b)
        self.L = np.linalg.cholesky(np.linalg.inv(self.A) + 1e-12 * np.eye(len(self.b)))
    def select(self, edge, cids, vecs, k):
        P = self._phi(vecs)
        if self.A is None:
            d = P.shape[1]; self.A = self.lam * np.eye(d); self.b = np.zeros(d); self._refresh()
        theta = self.mu + self.v * (self.L @ self.rng.standard_normal(len(self.mu))) if self.learning else self.mu
        idx = list(np.argsort(-(P @ theta), kind='stable')[:k]); self.env_steps += 1
        for i in idx: self.cur[cids[i]] = P[i]
        return [cids[i] for i in idx]
    def reward(self, cid, r):
        if cid in self.cur:
            phi = self.cur.pop(cid)
            if self.learning: self.A += np.outer(phi, phi); self.b += float(r) * phi; self.updates += 1
    def end_round(self, info):
        if self.learning and self.A is not None: self._refresh()
        self.cur = {}
    def end_episode(self):
        self.cur = {}
