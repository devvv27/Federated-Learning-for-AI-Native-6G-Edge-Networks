"""Final joint model: export/load round trip gives identical decisions."""
import numpy as np
from hafi_rl import final as F, model_io, env as E
from hafi_rl.v2 import scen_ctx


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
