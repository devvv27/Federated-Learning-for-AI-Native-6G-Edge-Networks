"""Final joint model: export/load round trip gives identical decisions."""
import numpy as np
from hafi_rl import final as F, model_io, env as E
from hafi_rl.context import scen_ctx


def test_export_load_roundtrip_identical_decisions(run, tmp_path):
    cfg = {**E.RLC_SCENARIOS['Tight'], **F.ENV}
    ags = {p: F.make_part(p, F.GRID[0][p]) for p in F.PARTS}
    for a in ags.values(): a.learning = True; a.eps = 0.3; a.ctx = scen_ctx('Tight')
    run(cfg=cfg, rounds=3, **{F.PARTS[p][0]: a for p, a in ags.items()})
    for a in ags.values(): a.learning = False; a.eps = 0.0; a.ctx = None
    model_io.export_model(ags, {'model': 'test', 'environment': F.ENV}, str(tmp_path))
    loaded, card = model_io.load_model(str(tmp_path))
    outs = []
    for parts in (ags, loaded):
        for a in parts.values(): a.ctx = scen_ctx('Tight')
        outs.append(run(cfg=cfg, rounds=3, seed=41, **{F.PARTS[p][0]: a for p, a in parts.items()}))
    for c in ('total_communication_bits', 'val_loss', 'selected_clients', 'mean_fraction', 'skipped_clients', 'held_edges'):
        assert np.array_equal(outs[0][c].values, outs[1][c].values), c
    assert set(card['files']) == set(F.PARTS)


def test_bandit_picks_k_and_learns_feature():
    from hafi_rl import learners as L, policies as P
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


def test_bandit_csi_feature_has_no_future_information(data, monkeypatch):
    """The bandit's extra feature is this round's noisy channel estimate: perturbing the trace from round 2 on leaves
    the contexts of rounds 0 and 1 unchanged."""
    from hafi_rl import learners as L
    import hafi_rl.env as envmod
    Xtr, ytr, Xte, yte = data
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
    cfg = {**E.RLC_SCENARIOS['Tight'], **F.ENV}
    for fn in (orig, pert):
        monkeypatch.setattr(envmod, 'get_network_trace', fn); a = Rec()
        envmod.run_hafi_comm('MNIST', Xtr, ytr, Xte, yte, 11, cfg_overrides=cfg, rounds=3, sel=a); seen.append(a.ctxs)
    early = [[c for r, c in s if r < 2] for s in seen]
    assert early[0] and all(np.array_equal(x, y) for x, y in zip(*early))


def test_scenario_context_reaches_the_networks(run):
    from hafi_rl import policies as P, experiment as X
    from hafi_rl.context import CTX_DIM
    ag = F.make_part('scheduling', F.GRID[0]['scheduling']); ag.ctx = scen_ctx('Nominal'); ag.learning = True; ag.eps = 0.3
    run(cfg=E.RLC_SCENARIOS['Nominal'], rounds=2, sch=ag)
    assert ag.net.W[0].shape[0] == len(P.sch_features(X._example_obs('SCH'))) + CTX_DIM
    assert not np.array_equal(scen_ctx('Nominal'), scen_ctx('Tight'))
