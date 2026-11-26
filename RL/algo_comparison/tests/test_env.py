"""Environment: baseline reproduction, action effects, constraints, communication accounting, rewards."""
import numpy as np
import pytest
from hafi_rl import sim_base as S, env as E, policies as P
from hafi_rl.selectors import RandomSelector, FedCSSelector, OracleSelector

TIGHT = dict(E.RLC_SCENARIOS['Tight'])


class Recorder(E.FixedPolicy):
    """Fixed policy that records every observation and reward it receives."""
    def __init__(self, action): super().__init__(action); self.obs = []; self.rewards = []
    def act(self, ent, obs): self.obs.append((ent, obs)); return self.action
    def reward(self, ent, r): self.rewards.append((ent, r))


def test_fixed_policies_reproduce_run_fl_exactly(data):
    Xtr, ytr, Xte, yte = data
    for scen in ('Nominal', 'Tight'):
        cfg = dict(E.RLC_SCENARIOS[scen])
        ref = S.run_fl('MNIST', 'HAFI-FL TopK', Xtr, ytr, Xte, yte, 11, rounds=5, cfg_overrides=cfg)
        sim = E.run_hafi_comm('MNIST', Xtr, ytr, Xte, yte, 11, cfg_overrides=cfg, rounds=5)
        assert np.max(np.abs(ref.primary_accuracy.values - sim.primary_accuracy.values)) < 1e-12
        for c in ('client_uplink_bits', 'backhaul_bits', 'cloud_facing_bits'):
            assert np.array_equal(ref[c].values, sim[c].values), c


def test_compression_level_changes_bits_and_training(run):
    lo = run(ac=E.FixedPolicy(0.02)); hi = run(ac=E.FixedPolicy(1.0)); mid = run()
    full_bits = S.param_count(S.init_model(784, 10)) * 32
    assert (hi.client_uplink_bits % full_bits == 0).all()
    assert lo.client_uplink_bits.sum() < mid.client_uplink_bits.sum() < hi.client_uplink_bits.sum()
    assert not np.allclose(lo.val_loss.values, hi.val_loss.values)            # aggregation / training changed
    assert set(lo.mean_fraction) == {0.02} and set(hi.mean_fraction) == {1.0}


def test_unsupported_compression_level_rejected(run):
    with pytest.raises(ValueError): run(ac=E.FixedPolicy(0.07))


def test_skip_sends_zero_bits_and_freezes_model(run):
    g = run(com=E.FixedPolicy(False))
    assert (g.client_uplink_bits == 0).all() and (g.skipped_clients > 0).all() and (g.backhaul_bits == 0).all()
    assert np.allclose(g.val_loss.values, g.val_loss.values[0])               # nothing aggregated -> model unchanged


def test_hold_limit_forces_sync_and_mask(run):
    rec = Recorder(False)
    g = run(rounds=7, sch=rec)
    tau = E.RLC_TAU_MAX
    assert g.synced_edges.iloc[:tau].sum() == 0 and g.backhaul_bits.iloc[:tau].sum() == 0
    assert g.synced_edges.iloc[tau] > 0                                       # forced sync after TAU_MAX holds
    for _, o in rec.obs:
        assert tuple(o['mask']) == (True, o['hold_count'] < tau)
    assert any(o['hold_count'] == tau and not o['mask'][1] for _, o in rec.obs)


def test_hold_changes_cloud_traffic_and_model(run):
    a = run(rounds=6); b = run(rounds=6, sch=P.PeriodicSync(2))
    assert b.cloud_facing_bits.sum() < a.cloud_facing_bits.sum()
    assert not np.allclose(a.val_loss.values, b.val_loss.values)


def test_communication_accounting(run):
    g = run(rounds=3)
    assert (g.total_communication_bits == g.client_uplink_bits + g.backhaul_bits).all()
    assert (g.cloud_facing_bits == g.backhaul_bits).all()
    topk = S.topk_payload_bits(S.init_model(784, 10), 0.10)
    assert (g.client_uplink_bits == g.attempted_uploads * topk).all()       # every attempt is one 10% Top-K payload
    assert (g.successful_client_uplink_bits <= g.client_uplink_bits).all() and (g.successful_backhaul_bits <= g.backhaul_bits).all()


class _BadSelector:
    needs_reward = False
    def select(self, edge, cids, vecs, k): return cids[:k + 1] if len(cids) > k else cids + cids[:1]


def test_selection_limit_enforced(run):
    with pytest.raises(ValueError): run(cfg={'num_clients': 40, 'selector_k': 3}, sel=_BadSelector())


def test_selection_respects_k_and_changes_traffic(run):
    cfg = {'num_clients': 40, 'selector_k': 3, 'link_model': 'persistent'}
    tab = P.make_q('SEL', 0.9, 0)
    g = run(cfg=cfg, sel=tab)
    allg = run(cfg=cfg)                                                       # no selector: every available client
    assert (g.selected_clients <= 3 * S.CFG['edge_clusters']).all() and (g.selected_clients < g.available_clients).all()
    assert (allg.selected_clients == allg.available_clients).all()
    assert g.client_uplink_bits.sum() < allg.client_uplink_bits.sum()
    assert not np.allclose(g.val_loss.values, allg.val_loss.values)
    for sel in (RandomSelector(seed=1), FedCSSelector(), OracleSelector()):
        h = run(cfg=cfg, sel=sel)
        assert (h.selected_clients <= 3 * S.CFG['edge_clusters']).all()


def test_selection_rewards_finite_bounded_and_zero_for_unselected(run):
    cfg = {'num_clients': 40, 'selector_k': 3, 'link_model': 'persistent'}
    class Rec(P.TabularSelectQ):
        def __init__(self): super().__init__(seed=0); self.got = []
        def reward(self, cid, r): self.got.append(r); super().reward(cid, r)
    rec = Rec(); rec.learning = True; rec.eps = 0.5
    g = run(cfg=cfg, sel=rec, rounds=4)
    assert rec.got and all(np.isfinite(rec.got)) and max(abs(x) for x in rec.got) <= E.SEL_LOO_CLIP
    assert rec.updates > 0 and all(np.isfinite(q).all() for q in rec.Q.values())


def test_rewards_finite_and_scaled(run):
    ac, com, sch = Recorder(0.10), Recorder(True), Recorder(True)
    g = run(cfg=TIGHT, ac=ac, com=com, sch=sch, rounds=4)
    for rec in (ac, com, sch):
        rs = np.array([r for _, r in rec.rewards]); assert len(rs) and np.isfinite(rs).all()
        assert np.abs(rs).max() < 20
    assert max(r for _, r in com.rewards) <= 0.0                            # COM reward v2 is shifted to <= 0
    s = g.attrs['reward_sums']; assert set(s) == {'ac', 'com', 'sch'}


def test_test_set_never_affects_decisions_or_rewards(data):
    """Leakage: actions, rewards, communication and validation metrics are identical whatever the test set contains."""
    Xtr, ytr, Xte, yte = data
    rng = np.random.default_rng(0)
    outs = []
    for X, y in ((Xte, yte), (rng.normal(size=Xte.shape).astype(np.float32), rng.integers(0, 10, len(yte)))):
        rec = Recorder(True); q = P.make_q('SCH', 0.9, 0); q.learning = True; q.eps = 0.3
        g = E.run_hafi_comm('MNIST', Xtr, ytr, X, y, 11, cfg_overrides=TIGHT, rounds=5, sch=q, com=rec)
        outs.append((g, rec, dict(q.Q)))
    (g1, r1, q1), (g2, r2, q2) = outs
    for c in ('total_communication_bits', 'cloud_facing_bits', 'val_loss', 'val_accuracy', 'held_edges', 'synced_edges'):
        assert np.array_equal(g1[c].values, g2[c].values), c
    assert [r for _, r in r1.rewards] == [r for _, r in r2.rewards]
    assert q1.keys() == q2.keys() and all(np.array_equal(q1[k], q2[k]) for k in q1)


class RoundRecorder(E.FixedPolicy):
    """Records (round, entity, observation); the round counter advances on the env's end_round hook."""
    def __init__(self, action): super().__init__(action); self.r = 0; self.obs = []
    def act(self, ent, obs): self.obs.append((self.r, ent, dict(obs))); return self.action
    def end_round(self, info): self.r += 1


def _perturb_from(orig, first_round, factor):
    def f(cfg, seed, link_model='iid_legacy'):
        tr = orig(cfg, seed, link_model)
        for r in tr[first_round:]:
            for k in r: r[k] = r[k] * factor
        return tr
    return f


def test_future_network_trace_does_not_affect_current_decisions(data, monkeypatch):
    """Leakage: client observations in rounds 0-2 are unchanged when the trace from round 3 on is changed."""
    Xtr, ytr, Xte, yte = data
    import hafi_rl.env as envmod
    orig = envmod.get_network_trace; seen = []
    for fn in (orig, _perturb_from(orig, 3, 3.0)):
        monkeypatch.setattr(envmod, 'get_network_trace', fn)
        rec = RoundRecorder(True); envmod.run_hafi_comm('MNIST', Xtr, ytr, Xte, yte, 11, cfg_overrides=TIGHT, rounds=5, com=rec)
        seen.append(rec.obs)
    key = lambda o: (o[0], o[1], o[2]['pred_ms'], o[2]['budget_ms'], o[2]['norm_ratio'], o[2]['staleness'])
    early = [[key(o) for o in s if o[0] < 3] for s in seen]
    assert early[0] and early[0] == early[1]
    late = [[key(o) for o in s if o[0] >= 3] for s in seen]
    assert late[0] != late[1]                                                  # the perturbation is visible later


class SelRecorder(P.TabularSelectQ):
    def __init__(self): super().__init__(seed=0); self.r = 0; self.ctx = []
    def select(self, edge, cids, vecs, k): self.ctx.append((self.r, edge, tuple(cids), np.array(vecs))); return super().select(edge, cids, vecs, k)
    def end_round(self, info): self.r += 1


def test_selection_context_uses_past_measurements_only(data, monkeypatch):
    """Selection contexts at round t are built before round t's realised trace is used: perturbing the trace from
    round 2 on leaves the contexts of rounds 0, 1 and 2 unchanged."""
    Xtr, ytr, Xte, yte = data
    import hafi_rl.env as envmod
    orig = envmod.get_network_trace; seen = []
    cfg = {'num_clients': 40, 'selector_k': 3, 'link_model': 'persistent', **TIGHT}
    for fn in (orig, _perturb_from(orig, 2, 5.0)):
        monkeypatch.setattr(envmod, 'get_network_trace', fn)
        rec = SelRecorder(); envmod.run_hafi_comm('MNIST', Xtr, ytr, Xte, yte, 11, cfg_overrides=cfg, rounds=4, sel=rec)
        seen.append(rec.ctx)
    a = [c for c in seen[0] if c[0] <= 2]; b = [c for c in seen[1] if c[0] <= 2]
    assert len(a) == len(b) and a
    assert all(x[:3] == y[:3] and np.array_equal(x[3], y[3]) for x, y in zip(a, b))


def test_paired_streams_csi_independent_of_selection(run):
    """With a selector, every policy faces the same data, dropout and link conditions for a seed."""
    cfg = {'num_clients': 40, 'selector_k': 3, 'link_model': 'persistent'}
    a = run(cfg=cfg, sel=RandomSelector(seed=1)); b = run(cfg=cfg, sel=FedCSSelector())
    assert np.array_equal(a.available_clients.values, b.available_clients.values)
