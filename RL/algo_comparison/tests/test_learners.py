"""Learners: gradients, learning on toy problems, masks, top-k constraints, deterministic evaluation, pickling."""
import pickle
import numpy as np
import pytest
from hafi_rl import learners as L, policies as P, env as E, experiment as X


def test_mlp_gradient_matches_finite_differences():
    rng = np.random.default_rng(0); net = L.MLP([4, 5, 3], rng); x = rng.normal(size=(6, 4)); w = rng.normal(size=(6, 3))
    loss = lambda: float((net.forward(x) * w).sum())
    loss(); grads = net.backward(w)
    for p, g in zip(net.params(), grads):
        i = tuple(np.argwhere(np.ones_like(p))[1]); old = p[i]
        p[i] = old + 1e-6; lp = loss(); p[i] = old - 1e-6; lm = loss(); p[i] = old
        assert abs((lp - lm) / 2e-6 - g[i]) < 1e-5


def test_plackett_luce_gradient():
    s = np.array([0.3, -1.2, 0.8, 0.1]); order = [2, 0]
    lp, g = L._pl_logp_grad(s, order)
    for i in range(len(s)):
        e = np.zeros_like(s); e[i] = 1e-6
        num = (L._pl_logp_grad(s + e, order)[0] - L._pl_logp_grad(s - e, order)[0]) / 2e-6
        assert abs(num - g[i]) < 1e-6
    # probabilities of all ordered 2-subsets sum to 1
    tot = sum(np.exp(L._pl_logp_grad(s, [a, b])[0]) for a in range(4) for b in range(4) if a != b)
    assert abs(tot - 1) < 1e-9


def _toy(agent, episodes, steps=30, n_ent=4):
    """Contextual toy: feature x0 in {0,1}; action 1 is good when x0=1, action 0 when x0=0."""
    rng = np.random.default_rng(1)
    for ep in range(episodes):
        agent.eps = max(0.05, 0.5 * (1 - ep / episodes))
        for t in range(steps):
            for e in range(n_ent):
                x0 = int(rng.integers(2)); o = {'x0': x0}
                a = agent.act(e, o); agent.reward(e, 1.0 if int(a) == x0 else -1.0)
            agent.end_round({'progress': t / steps, 'val_loss': 1.0, 'delivered_rate': 1.0})
        agent.end_episode()
    agent.learning = False
    return all(int(agent.act(0, {'x0': v})) == v for v in (0, 1))


FEAT = lambda o: np.array([float(o['x0']), 1.0])
MASK = lambda o: np.ones(2, dtype=bool)


@pytest.mark.parametrize('kind', ['DQN', 'DDQN', 'PPO', 'MAPPO'])
def test_learners_solve_toy_problem(kind):
    if kind in ('DQN', 'DDQN'): ag = L.DQNAgent((0, 1), FEAT, MASK, 2, gamma=0.0, lr=3e-3, double=kind == 'DDQN', seed=0, warmup=64)
    else: ag = L.PPOAgent((0, 1), FEAT, MASK, 2, gamma=0.0, lr=3e-3, central=kind == 'MAPPO', seed=0)
    ag.learning = True
    assert _toy(ag, 25)
    assert ag.updates > 0


@pytest.mark.parametrize('kind', ['DQN', 'PPO'])
def test_masked_action_never_taken(kind):
    obs = {'hold_count': E.RLC_TAU_MAX, 'bh_feasible': True, 'drift_ratio': 1.0, 'progress': 0.5, 'mask': (True, False)}
    if kind == 'DQN': ag = L.DQNAgent((True, False), P.sch_features, P.sch_mask, 4, seed=0)
    else: ag = L.PPOAgent((True, False), P.sch_features, P.sch_mask, 4, seed=0)
    ag.learning = True; ag.eps = 1.0
    assert all(ag.act(i, obs) is True for i in range(200))


@pytest.mark.parametrize('cls', ['DQN', 'DDQN', 'PPO', 'MAPPO', 'TabQ'])
def test_selection_learners_pick_exactly_k_available(cls):
    ag = X.make_learner('T1', cls, 0); ag.learning = True; ag.eps = 0.5
    rng = np.random.default_rng(0)
    for rnd in range(5):
        for e in range(4):
            cids = sorted(rng.choice(40, size=int(rng.integers(3, 9)), replace=False).tolist()); k = min(3, len(cids))
            ch = ag.select(e, cids, rng.random((len(cids), P.SEL_DIM)), k)
            assert len(ch) == k and len(set(ch)) == k and set(ch) <= set(cids)
            for c in ch: ag.reward(c, float(rng.normal()))
        ag.end_round({'progress': rnd / 5, 'val_loss': 1.0, 'delivered_rate': 1.0})
    ag.end_episode()


def test_selection_learner_prefers_rewarded_feature():
    """Clients whose feature 4 (deadline slack) is high give reward +1, others -1: PPO and DQN selectors learn it."""
    for cls in ('DQN', 'PPO'):
        ag = X.make_learner('T1', cls, 0); ag.learning = True; rng = np.random.default_rng(3)
        for ep in range(30):
            ag.eps = max(0.05, 0.5 * (1 - ep / 30))
            for t in range(20):
                for e in range(4):
                    cids = list(range(e * 8, e * 8 + 8)); V = rng.random((8, P.SEL_DIM)); good = {cids[i] for i in range(8) if V[i, 4] > 0.5}
                    for c in ag.select(e, cids, V, 3): ag.reward(c, 1.0 if c in good else -1.0)
                ag.end_round({'progress': t / 20, 'val_loss': 1.0, 'delivered_rate': 1.0})
            ag.end_episode()
        ag.learning = False
        V = np.zeros((8, P.SEL_DIM)); V[:, 4] = np.linspace(0, 1, 8)
        assert set(ag.select(0, list(range(8)), V, 3)) == {5, 6, 7}, cls


@pytest.mark.parametrize('method', X.LEARNERS)
@pytest.mark.parametrize('track', ['T1', 'T2', 'T3', 'T4'])
def test_deterministic_frozen_evaluation_and_pickle(run, track, method):
    ag = X.make_learner(track, method, 0); ag.learning = True; ag.eps = 0.3
    hook = X.TRACKS[track]['hook']; cfg = {**E.RLC_SCENARIOS['Tight'], **X.TRACKS[track]['env']}
    run(cfg=cfg, rounds=3, **{hook: ag})
    pol = pickle.loads(pickle.dumps(X.freeze(ag)))
    a = run(cfg=cfg, rounds=3, seed=21, **{hook: pickle.loads(pickle.dumps(pol))})
    b = run(cfg=cfg, rounds=3, seed=21, **{hook: pickle.loads(pickle.dumps(pol))})
    for c in ('total_communication_bits', 'val_loss', 'primary_accuracy', 'selected_clients', 'mean_fraction', 'skipped_clients', 'held_edges'):
        assert np.array_equal(a[c].values, b[c].values), c


def test_frozen_policy_does_not_learn(run):
    ag = X.make_learner('T2', 'DQN', 0); ag.learning = True; ag.eps = 0.3
    run(cfg=E.RLC_SCENARIOS['Tight'], rounds=3, ac=ag)
    pol = X.freeze(ag); w = [p.copy() for p in pol.net.params()]; u = pol.updates
    run(cfg=E.RLC_SCENARIOS['Tight'], rounds=3, ac=pol)
    assert pol.updates == u and all(np.array_equal(a, b) for a, b in zip(w, pol.net.params()))


def test_information_access_is_identical_across_learners():
    """Every learner of a track receives the same featurised observation (tabular discretises the same variables)."""
    o = {'feasible': [True, True, False, False, False], 'progress': 0.4, 'res_ratio': 1.2}
    f = P.ac_features(o); s = P.ac_state(o)
    assert f.shape == (7,) and s == (1, 1, 1)
    for m in ('DQN', 'DDQN', 'PPO', 'MAPPO'):
        assert X.make_learner('T2', m, 0).featurize is P.ac_features
