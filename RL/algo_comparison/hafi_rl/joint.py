"""v2 joint: bandit (selection) + DDQN (compression) + DDQN (send/skip) + MAPPO (sync/hold) trained TOGETHER.

All four policies act and learn at the same time in the combined environment (40 clients, k = 3 per edge, persistent
links), pooled over the 6 (scenario, dataset) cells with the scenario context. Same algorithms, grids, episode budget,
validation rule and statistics as v2; evaluated on seeds 501-510, never used before.

    python -m hafi_rl.v2 --track JOINT --out results/
"""
import os, json, pickle, time
import numpy as np
import pandas as pd

from . import env as E, policies as P, analysis as A
from . import experiment as X
from .v2 import V2, V2_TRAIN_EPISODES, V2_TRAIN_SEEDS, make_v2, scen_ctx, with_ctx

JOINT_NAME = 'Joint v2 (bandit + DDQN + DDQN + MAPPO, trained together)'
JOINT_TEST_SEEDS = list(range(501, 511))
FROZEN = {'T1': 'Random-k (baseline)', 'T2': 'HAFI-FL TopK fixed 10% (baseline)', 'T3': 'Always send (baseline)', 'T4': 'Always sync (baseline)'}
HEUR = {'T1': 'FedCS', 'T2': 'Fit deadline <=10%', 'T3': 'Skip if late', 'T4': 'Periodic tau=2'}
BASE = 'Frozen baseline (Random-k, 10%, send, sync)'


def job_train_joint(args):
    ci, n_ep, cells = args
    t0 = time.time(); ags = {t: make_v2(t, ci) for t in ('T1', 'T2', 'T3', 'T4')}; curve = []
    for a in ags.values(): a.learning = True
    for i in range(n_ep):
        scen, d = cells[i % len(cells)]; seed = V2_TRAIN_SEEDS[(i // len(cells)) % len(V2_TRAIN_SEEDS)]
        for a in ags.values():
            a.eps = P.RLC_EPS[0] + (P.RLC_EPS[1] - P.RLC_EPS[0]) * i / max(n_ep - 1, 1); a.ctx = scen_ctx(scen)
        te = time.time()
        g = X.run_episode(d, seed, {**E.RLC_SCENARIOS[scen], **X.SEL_ENV}, {X.TRACKS[t]['hook']: a for t, a in ags.items()}, 'train')
        s = X.summarise(g, 'train')
        curve.append({'method': JOINT_NAME, 'config': ci, 'episode': i + 1, 'scenario': scen, 'dataset': d, 'seed': seed,
                      'final_val_accuracy': s['final_val_accuracy'], 'total_bits': s['total_bits'], 'cloud_facing_bits': s['cloud_facing_bits'],
                      **{k: v for k, v in s.items() if k.startswith('mean_reward_')},
                      **{f'updates_{t}': a.updates for t, a in ags.items()}, 'episode_time_s': time.time() - te})
    info = {'train_time_s': time.time() - t0, 'train_episodes': n_ep, **{f'optimizer_updates_{t}': int(a.updates) for t, a in ags.items()}}
    blobs = {}
    for t, a in ags.items():
        a.ctx = None; blobs[t] = pickle.dumps(X.freeze(a))
    return ci, blobs, curve, info

_safe = X._safe(job_train_joint)
def safe_train_joint(a): return _safe(a)


def run_joint(out, pool, smoke, log):
    cells = [(s, d) for s in X.SCENARIOS for d in X.DATASETS] if not smoke else [('Moderate', 'MNIST'), ('Tight', 'Fashion-MNIST')]
    n_ep = V2_TRAIN_EPISODES if not smoke else 4
    val_seeds = X.VAL_SEEDS if not smoke else X.VAL_SEEDS[:2]; test_seeds = JOINT_TEST_SEEDS if not smoke else JOINT_TEST_SEEDS[:2]
    hook = {t: X.TRACKS[t]['hook'] for t in X.TRACKS}; pdir = os.path.join(out, 'policies_joint'); os.makedirs(pdir, exist_ok=True)
    n_cfg = len(V2['T2'][1])
    log(f'== JOINT: {JOINT_NAME}; {n_cfg} configs x {n_ep} pooled episodes over {len(cells)} cells; env {X.SEL_ENV}')
    res, errs_t = X._pmap(pool, safe_train_joint, [(ci, n_ep, cells) for ci in range(n_cfg)], 'joint train', log)
    pols = {}; curves = []; compute = []
    for ci, blobs, curve, info in res:
        pols[ci] = blobs; curves += curve; compute.append({'config': ci, **{t: str(V2[t][1][ci]) for t in V2}, **info})
        for t, b in blobs.items(): open(os.path.join(pdir, f'joint_{t}__c{ci}.pkl'), 'wb').write(b)
    pd.DataFrame(curves).to_csv(os.path.join(out, 'joint_training_curves.csv'), index=False)
    pd.DataFrame(compute).to_csv(os.path.join(out, 'joint_compute.csv'), index=False)

    def spec(choice, s, ci=None):
        return {hook[t]: (with_ctx(pols[ci][t], s) if choice[t] == 'LEARNED' else ('fixed', t, choice[t])) for t in X.TRACKS}
    learned = {t: 'LEARNED' for t in X.TRACKS}
    # validation: choose the joint configuration (validation-pool accuracy only; same rule as v1/v2)
    jobs = [('JOINT', s, d, BASE, -1, None, sd, 'val', X.SEL_ENV, spec(FROZEN, s)) for (s, d) in cells for sd in val_seeds]
    jobs += [('JOINT', s, d, f'{JOINT_NAME} c{ci}', ci, None, sd, 'val', X.SEL_ENV, spec(learned, s, ci))
             for ci in pols for (s, d) in cells for sd in val_seeds]
    vres, errs_v = X._pmap(pool, X.safe_eval, jobs, 'joint validation', log)
    val = pd.DataFrame(vres); val.to_csv(os.path.join(out, 'joint_validation_per_seed.csv'), index=False)
    vrel = A.cell_relative(val, BASE, 'final_val_accuracy'); labels = [f'{JOINT_NAME} c{ci}' for ci in pols]
    w, ties, _ = A.choose(vrel, labels)
    if w is None: w = vrel[vrel.method.isin(labels)].sort_values('acc_delta_pp', ascending=False).iloc[0].method
    ci = int(w.split(' c')[-1])
    vrel.assign(chosen=vrel.method == w).to_csv(os.path.join(out, 'joint_validation_selection.csv'), index=False)
    within = bool(vrel.set_index('method').loc[w, 'acc_delta_pp'] >= -A.WINNER_MARGIN_PP)
    log(f'  joint: chose config {ci} {[V2[t][1][ci] for t in V2]}; within 1 pp of the frozen baseline on validation: {within}')
    # held-out: joint policy vs baselines, plus ablations (one learned part switched back to its frozen setting)
    methods = {BASE: (FROZEN, None),
               'All available + fixed (reference, no k limit)': ({**FROZEN, 'T1': 'All available (reference, no k limit)'}, None),
               'ALL heuristics (FedCS, fit<=10%, skip-if-late, tau=2)': (HEUR, None),
               'Oracle selection + fixed (privileged upper bound)': ({**FROZEN, 'T1': 'Oracle (privileged upper bound)'}, None),
               JOINT_NAME: (learned, ci)}
    for t in X.TRACKS: methods[f'Joint without {t} (that part frozen)'] = ({**learned, t: FROZEN[t]}, ci)
    for t in X.TRACKS: methods[f'Only {t} learned (rest frozen)'] = ({**FROZEN, t: 'LEARNED'}, ci)
    jobs = [('JOINT', s, d, m, -1 if c is None else c, None, sd, 'test', X.SEL_ENV, spec(ch, s, c))
            for m, (ch, c) in methods.items() for (s, d) in cells for sd in test_seeds]
    tres, errs_e = X._pmap(pool, X.safe_eval, jobs, 'joint held-out', log)
    test = pd.DataFrame(tres); test.to_csv(os.path.join(out, 'joint_heldout_per_seed.csv'), index=False)
    A.paired_table(test, BASE).to_csv(os.path.join(out, 'joint_paired_vs_baseline.csv'), index=False)
    rel = A.pareto(A.cell_relative(test, BASE, 'final_test_accuracy')); rel.to_csv(os.path.join(out, 'joint_relative.csv'), index=False)
    test.groupby(['scenario', 'dataset', 'method']).agg(
        n=('seed', 'count'), test_acc_mean=('final_test_accuracy', 'mean'), test_acc_std=('final_test_accuracy', 'std'),
        total_Mbit=('total_bits', lambda x: x.mean() / 1e6), cloud_Mbit=('cloud_facing_bits', lambda x: x.mean() / 1e6),
        client_misses=('client_misses', 'mean'), edge_misses=('edge_misses', 'mean'), delivered_rate=('mean_delivered_rate', 'mean'),
        jain_delivered=('jain_delivered', 'mean'), mean_fraction=('mean_fraction', 'mean'), skipped_per_round=('skipped_per_round', 'mean'),
        held_per_round=('held_per_round', 'mean'), selected_per_round=('selected_per_round', 'mean')).reset_index().to_csv(
        os.path.join(out, 'joint_summary.csv'), index=False)
    choice = {'config_index': ci, 'config': {t: V2[t][1][ci] for t in V2}, 'config_ties': ties, 'within_1pp_on_validation': within,
              'errors': len(errs_t) + len(errs_v) + len(errs_e), 'test_seeds': test_seeds, 'env': X.SEL_ENV}
    json.dump(choice, open(os.path.join(out, 'joint_choice.json'), 'w'), indent=1, default=str)
    roles = ['baseline' if m == BASE else 'candidate' if m == JOINT_NAME else 'other' for m in rel.method]
    X.plot_track('T1', test.assign(role='joint'), rel.assign(role=roles), out, 'joint')
    return choice
