"""v2: bandit, scenario context, pooled training plumbing, leakage of the CSI feature."""
import pickle
import numpy as np
from hafi_rl import env as E, policies as P, learners as L, v2, experiment as X


def test_bandit_picks_k_and_learns_feature():
    ag = L.LinTSSelect(v=0.2, seed=0); ag.learning = True; rng = np.random.default_rng(0)
    for ep in range(20):
        for t in range(20):
            for e in range(4):
                cids = list(range(e * 8, e * 8 + 8)); V = rng.random((8, P.SEL_DIM + 1))
                ch = ag.select(e, cids, V, 3); assert len(set(ch)) == 3 and set(ch) <= set(cids)
                for c in ch: ag.reward(c, 1.0 if V[cids.index(c), -1] < 0.4 else -1.0)   # low predicted access time is good
            ag.end_round({})
        ag.end_episode()
    ag.learning = False
    V = np.zeros((8, P.SEL_DIM + 1)); V[:, -1] = np.linspace(0, 1, 8)
    assert set(ag.select(0, list(range(8)), V, 3)) == {0, 1, 2}


def test_bandit_gets_csi_feature_and_respects_k(run):
    cfg = {'num_clients': 40, 'selector_k': 3, 'link_model': 'persistent', **E.RLC_SCENARIOS['Tight']}
    seen = []
    class Rec(L.LinTSSelect):
        def select(self, edge, cids, vecs, k): seen.append(vecs.shape[1]); return super().select(edge, cids, vecs, k)
    ag = Rec(seed=0); ag.learning = True; ag.ctx = v2.scen_ctx('Tight')
    g = run(cfg=cfg, sel=ag, rounds=3)
    assert set(seen) == {P.SEL_DIM + 1} and (g.selected_clients <= 12).all() and ag.updates > 0


def test_csi_feature_has_no_future_information(data, monkeypatch):
    """The extra CSI feature is this round's noisy estimate: perturbing the trace from round 2 on leaves the
    contexts of rounds 0 and 1 unchanged."""
    Xtr, ytr, Xte, yte = data
    import hafi_rl.env as envmod
    orig = envmod.get_network_trace; seen = []
    def pert(cfg, seed, link_model='iid_legacy'):
        tr = orig(cfg, seed, link_model)
        for r in tr[2:]:
            for k in r: r[k] = r[k] * 4.0
        return tr
    class Rec(L.LinTSSelect):
        def __init__(self): super().__init__(seed=0); self.r = 0; self.ctxs = []
        def select(self, edge, cids, vecs, k): self.ctxs.append((self.r, np.array(vecs))); return super().select(edge, cids, vecs, k)
        def end_round(self, info): self.r += 1; super().end_round(info)
    cfg = {'num_clients': 40, 'selector_k': 3, 'link_model': 'persistent', **E.RLC_SCENARIOS['Tight']}
    for fn in (orig, pert):
        monkeypatch.setattr(envmod, 'get_network_trace', fn); a = Rec()
        envmod.run_hafi_comm('MNIST', Xtr, ytr, Xte, yte, 11, cfg_overrides=cfg, rounds=3, sel=a); seen.append(a.ctxs)
    early = [[c for r, c in s if r < 2] for s in seen]
    assert early[0] and all(np.array_equal(x, y) for x, y in zip(*early))




def test_scenario_context_reaches_the_networks(run):
    ag = v2.make_v2('T2', 0); ag.ctx = v2.scen_ctx('Nominal'); ag.learning = True; ag.eps = 0.3
    run(cfg=E.RLC_SCENARIOS['Nominal'], rounds=2, ac=ag)
    assert ag.net.W[0].shape[0] == len(P.ac_features(X._example_obs('AC'))) + v2.CTX_DIM
    assert not np.array_equal(v2.scen_ctx('Nominal'), v2.scen_ctx('Tight'))


def test_v2_policies_deterministic_after_freeze(run):
    for t in ('T1', 'T2', 'T3', 'T4'):
        ag = v2.make_v2(t, 0); ag.learning = True; ag.eps = 0.3; ag.ctx = v2.scen_ctx('Tight')
        cfg = {**E.RLC_SCENARIOS['Tight'], **X.TRACKS[t]['env']}; hook = X.TRACKS[t]['hook']
        run(cfg=cfg, rounds=3, **{hook: ag})
        blob = v2.with_ctx(pickle.dumps(X.freeze(ag)), 'Tight')
        a = run(cfg=cfg, rounds=3, seed=31, **{hook: pickle.loads(blob)}); b = run(cfg=cfg, rounds=3, seed=31, **{hook: pickle.loads(blob)})
        assert np.array_equal(a.total_communication_bits.values, b.total_communication_bits.values) and np.array_equal(a.val_loss.values, b.val_loss.values)
