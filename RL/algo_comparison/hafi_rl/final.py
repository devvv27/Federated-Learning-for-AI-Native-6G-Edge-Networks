"""Final joint run: all four decisions learned in one system, then saved as a deployable model.

    client_selection  -> contextual combinatorial bandit (Thompson sampling, top-k)
    compression       -> MAPPO (centralised critic)
    adaptive_comm     -> DDQN   (client send / skip)
    scheduling        -> DDQN   (edge sync / hold, hold masked after TAU_MAX)

Chosen from the v1 results (compression: MAPPO/PPO best and safest; send/skip and sync/hold: DQN family best, PPO/MAPPO
stayed at the default) and the problem structure (selection: mostly immediate reward -> bandit).

Protocol (fixed before running):
* environment: 40 clients, k = 3 per edge, persistent links (the only setup where all four decisions are active),
  pooled over the 6 (scenario, dataset) cells with a 4-number scenario context
* training seeds 601-664 (fresh): warm-up 48 episodes per part with the other three frozen at the baseline (192),
  then 192 joint episodes with all four learning at 0.3 x learning rate (384 episodes per configuration)
* 4 configurations (index-matched across parts) x 4 checkpoints (after warm-up, +64, +128, +192 joint episodes);
  the (configuration, checkpoint) is chosen on validation seeds 151-155 with the v1 rule, validation-pool accuracy only
* held-out on untouched seeds 701-710 against the frozen baseline, all heuristics, the oracle upper bound and ablations
* the chosen model is exported as .npz weights + model_card.json (see model_io.py / load_model.py)

    python -m hafi_rl.final --out results/            (add --mode smoke --synthetic for a plumbing check)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')
import argparse, copy, json, pickle, platform, sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

from . import sim_base as S, env as E, policies as P, learners as L, analysis as A, model_io
from . import experiment as X
from .context import scen_ctx, with_ctx, CTX_DIM

PARTS = {   # original names -> (environment hook, kind, algorithm)
    'client_selection': ('sel', 'SEL', 'Bandit (Thompson top-k)'),
    'compression': ('ac', 'AC', 'MAPPO'),
    'adaptive_comm': ('com', 'COM', 'DDQN'),
    'scheduling': ('sch', 'SCH', 'DDQN'),
}
GRID = [  # configuration c uses entry c of every part
    {'client_selection': {'v': 0.05}, 'compression': {'lr': 1e-3, 'ent': 0.01}, 'adaptive_comm': {'lr': 1e-3, 'upr': 4}, 'scheduling': {'lr': 1e-3, 'upr': 4}},
    {'client_selection': {'v': 0.2}, 'compression': {'lr': 3e-4, 'ent': 0.01}, 'adaptive_comm': {'lr': 3e-4, 'upr': 4}, 'scheduling': {'lr': 3e-4, 'upr': 4}},
    {'client_selection': {'v': 0.5}, 'compression': {'lr': 1e-3, 'ent': 0.03}, 'adaptive_comm': {'lr': 1e-3, 'upr': 8}, 'scheduling': {'lr': 1e-3, 'upr': 8}},
    {'client_selection': {'v': 1.0}, 'compression': {'lr': 3e-4, 'ent': 0.03}, 'adaptive_comm': {'lr': 3e-4, 'upr': 8}, 'scheduling': {'lr': 3e-4, 'upr': 8}},
]
TRAIN_SEEDS = list(range(601, 665)); VAL_SEEDS = X.VAL_SEEDS; TEST_SEEDS = list(range(701, 711))
WARMUP_PER_PART = 48; JOINT_EPISODES = 192; CHECKPOINT_EVERY = 64; JOINT_LR_SCALE = 0.3
ENV = dict(X.SEL_ENV)
FROZEN = {'client_selection': ('T1', 'Random-k (baseline)'), 'compression': ('T2', 'HAFI-FL TopK fixed 10% (baseline)'),
          'adaptive_comm': ('T3', 'Always send (baseline)'), 'scheduling': ('T4', 'Always sync (baseline)')}
HEUR = {'client_selection': ('T1', 'FedCS'), 'compression': ('T2', 'Fit deadline <=10%'), 'adaptive_comm': ('T3', 'Skip if late'),
        'scheduling': ('T4', 'Periodic tau=2')}
BASE = 'Frozen baseline (Random-k, 10%, send, sync)'
MODEL = 'Joint model (bandit + MAPPO + DDQN + DDQN)'


def make_part(part, hp):
    hook, kind, algo = PARTS[part]
    if kind == 'SEL': return L.LinTSSelect(v=hp['v'], seed=X.LEARNER_SEED)
    tier, actions, default, feat, mask = P.TRACK_SPECS[kind]; dim = len(feat(X._example_obs(kind))) + CTX_DIM
    if algo == 'MAPPO': return L.PPOAgent(actions, feat, mask, dim, gamma=X.GAMMA, lr=hp['lr'], central=True, ent_coef=hp['ent'], seed=X.LEARNER_SEED)
    return L.DQNAgent(actions, feat, mask, dim, gamma=X.GAMMA, lr=hp['lr'], double=True, updates_per_round=hp['upr'], seed=X.LEARNER_SEED)


def _scale_lr(agent, f):
    for o in ('opt', 'opt_pi', 'opt_vf'):
        if hasattr(agent, o): getattr(agent, o).lr *= f


def _fixed(part, seed):
    t, name = FROZEN[part]; return X.fixed_methods(t)[name][0](seed)


def job_train(args):
    ci, cells, warm, joint, every = args
    t0 = time.time(); hp = GRID[ci]; ags = {p: make_part(p, hp[p]) for p in PARTS}; curve = []; ckpts = {}; ep = 0
    def episode(learning_parts, eps):
        nonlocal ep
        scen, d = cells[ep % len(cells)]; seed = TRAIN_SEEDS[(ep // len(cells)) % len(TRAIN_SEEDS)]
        hooks = {}
        for p in PARTS:
            if p in learning_parts:
                a = ags[p]; a.learning = True; a.eps = eps; a.ctx = scen_ctx(scen); hooks[PARTS[p][0]] = a
            else:
                f = _fixed(p, seed)
                if f is not None: hooks[PARTS[p][0]] = f
        te = time.time(); g = X.run_episode(d, seed, {**E.RLC_SCENARIOS[scen], **ENV}, hooks, 'train'); s = X.summarise(g, 'train')
        curve.append({'config': ci, 'episode': ep + 1, 'phase': 'joint' if len(learning_parts) == 4 else f'warm-up {learning_parts[0]}',
                      'scenario': scen, 'dataset': d, 'seed': seed, 'final_val_accuracy': s['final_val_accuracy'], 'total_bits': s['total_bits'],
                      'cloud_facing_bits': s['cloud_facing_bits'], **{k: v for k, v in s.items() if k.startswith('mean_reward_')},
                      **{f'updates_{p}': a.updates for p, a in ags.items()}, 'episode_time_s': time.time() - te})
        ep += 1
    def snapshot(tag):
        out = {}
        for p, a in ags.items():
            c = copy.deepcopy(a); c.ctx = None; out[p] = pickle.dumps(X.freeze(c))
        ckpts[tag] = out
    for p in PARTS:                                   # 1. warm-up: one part learns, the other three frozen
        for i in range(warm):
            episode([p], P.RLC_EPS[0] + (P.RLC_EPS[1] - P.RLC_EPS[0]) * i / max(warm - 1, 1))
    snapshot(0)
    for a in ags.values(): _scale_lr(a, JOINT_LR_SCALE)
    for j in range(1, joint + 1):                     # 2. joint: all four learn together
        episode(list(PARTS), P.RLC_EPS[1])
        if j % every == 0: snapshot(j)
    info = {'config': ci, 'train_time_s': time.time() - t0, 'episodes': ep, **{f'optimizer_updates_{p}': int(a.updates) for p, a in ags.items()}}
    return ci, ckpts, curve, info

_safe = X._safe(job_train)
def safe_train(a): return _safe(a)


def run(out, pool, smoke, log):
    cells = [(s, d) for s in X.SCENARIOS for d in X.DATASETS] if not smoke else [('Moderate', 'MNIST'), ('Tight', 'Fashion-MNIST')]
    warm, joint, every = (WARMUP_PER_PART, JOINT_EPISODES, CHECKPOINT_EVERY) if not smoke else (2, 4, 2)
    val_seeds = VAL_SEEDS if not smoke else VAL_SEEDS[:2]; test_seeds = TEST_SEEDS if not smoke else TEST_SEEDS[:2]
    log(f'== FINAL joint: {[PARTS[p][2] for p in PARTS]}; {len(GRID)} configs x ({4 * warm} warm-up + {joint} joint) episodes over {len(cells)} cells; env {ENV}')
    res, errs_t = X._pmap(pool, safe_train, [(ci, cells, warm, joint, every) for ci in range(len(GRID))], 'final train', log)
    ck = {}; curves = []; compute = []
    for ci, ckpts, curve, info in res:
        curves += curve; compute.append({**info, **{p: str(GRID[ci][p]) for p in PARTS}})
        for tag, blobs in ckpts.items(): ck[(ci, tag)] = blobs
    pd.DataFrame(curves).to_csv(os.path.join(out, 'final_training_curves.csv'), index=False)
    pd.DataFrame(compute).to_csv(os.path.join(out, 'final_compute.csv'), index=False)

    def spec(choice, s, key=None):
        return {PARTS[p][0]: (with_ctx(ck[key][p], s) if choice[p] == 'LEARNED' else ('fixed',) + choice[p]) for p in PARTS}
    learned = {p: 'LEARNED' for p in PARTS}
    lab = lambda k: f'{MODEL} c{k[0]} ckpt{k[1]}'
    # validation: choose (configuration, checkpoint); validation-pool accuracy only
    jobs = [('FINAL', s, d, BASE, -1, None, sd, 'val', ENV, spec(FROZEN, s)) for (s, d) in cells for sd in val_seeds]
    jobs += [('FINAL', s, d, lab(k), k[0], None, sd, 'val', ENV, spec(learned, s, k)) for k in ck for (s, d) in cells for sd in val_seeds]
    vres, errs_v = X._pmap(pool, X.safe_eval, jobs, 'final validation', log)
    val = pd.DataFrame(vres); val.to_csv(os.path.join(out, 'final_validation_per_seed.csv'), index=False)
    vrel = A.cell_relative(val, BASE, 'final_val_accuracy'); labels = [lab(k) for k in ck]
    w, ties, _ = A.choose(vrel, labels)
    if w is None: w = vrel[vrel.method.isin(labels)].sort_values('acc_delta_pp', ascending=False).iloc[0].method
    key = next(k for k in ck if lab(k) == w)
    vrel.assign(chosen=vrel.method == w).sort_values('comm_ratio').to_csv(os.path.join(out, 'final_validation_selection.csv'), index=False)
    within = bool(vrel.set_index('method').loc[w, 'acc_delta_pp'] >= -A.WINNER_MARGIN_PP)
    log(f'  final: chose config {key[0]} checkpoint {key[1]} (joint episodes); within 1 pp of the frozen baseline on validation: {within}; ties {ties}')
    # held-out: model vs baselines + ablations
    methods = {BASE: (FROZEN, None),
               'All available + fixed (reference, no k limit)': ({**FROZEN, 'client_selection': ('T1', 'All available (reference, no k limit)')}, None),
               'ALL heuristics (FedCS, fit<=10%, skip-if-late, tau=2)': (HEUR, None),
               'Oracle selection + fixed (privileged upper bound)': ({**FROZEN, 'client_selection': ('T1', 'Oracle (privileged upper bound)')}, None),
               MODEL: (learned, key)}
    for p in PARTS: methods[f'Model without {p} (that part at baseline)'] = ({**learned, p: FROZEN[p]}, key)
    for p in PARTS: methods[f'Only {p} from the model (rest at baseline)'] = ({**FROZEN, p: 'LEARNED'}, key)
    jobs = [('FINAL', s, d, m, -1, None, sd, 'test', ENV, spec(ch, s, k)) for m, (ch, k) in methods.items() for (s, d) in cells for sd in test_seeds]
    tres, errs_e = X._pmap(pool, X.safe_eval, jobs, 'final held-out', log)
    test = pd.DataFrame(tres); test.to_csv(os.path.join(out, 'final_heldout_per_seed.csv'), index=False)
    A.paired_table(test, BASE).to_csv(os.path.join(out, 'final_paired_vs_baseline.csv'), index=False)
    rel = A.pareto(A.cell_relative(test, BASE, 'final_test_accuracy')); rel.to_csv(os.path.join(out, 'final_relative.csv'), index=False)
    test.groupby(['scenario', 'dataset', 'method']).agg(
        n=('seed', 'count'), test_acc_mean=('final_test_accuracy', 'mean'), test_acc_std=('final_test_accuracy', 'std'),
        total_Mbit=('total_bits', lambda x: x.mean() / 1e6), cloud_Mbit=('cloud_facing_bits', lambda x: x.mean() / 1e6),
        client_Mbit=('client_uplink_bits', lambda x: x.mean() / 1e6), client_misses=('client_misses', 'mean'), edge_misses=('edge_misses', 'mean'),
        delivered_rate=('mean_delivered_rate', 'mean'), jain_delivered=('jain_delivered', 'mean'), mean_fraction=('mean_fraction', 'mean'),
        skipped_per_round=('skipped_per_round', 'mean'), held_per_round=('held_per_round', 'mean'),
        selected_per_round=('selected_per_round', 'mean')).reset_index().to_csv(os.path.join(out, 'final_summary.csv'), index=False)
    roles = ['baseline' if m == BASE else 'candidate' if m == MODEL else 'other' for m in rel.method]
    X.plot_track('T1', test.assign(role='final'), rel.assign(role=roles), out, 'final')
    # save the chosen model: pickles of every checkpoint + portable export of the chosen one
    pdir = os.path.join(out, 'final_model'); os.makedirs(os.path.join(pdir, 'checkpoints'), exist_ok=True)
    for (c, tag), blobs in ck.items():
        for p, b in blobs.items(): open(os.path.join(pdir, 'checkpoints', f'{p}__c{c}__ckpt{tag}.pkl'), 'wb').write(b)
    card = {'model': MODEL, 'parts': {p: {'algorithm': PARTS[p][2], 'environment_hook': PARTS[p][0], 'hyperparameters': GRID[key[0]][p]} for p in PARTS},
            'config_index': key[0], 'checkpoint_joint_episodes': key[1], 'warmup_episodes_per_part': warm, 'joint_episodes': joint,
            'joint_lr_scale': JOINT_LR_SCALE, 'train_seeds': TRAIN_SEEDS, 'val_seeds': val_seeds, 'test_seeds': test_seeds, 'environment': ENV,
            'scenario_context': 'append [deadline_ms/1000, bw_lo/20, bw_hi/20, lat_hi/200] of the network scenario',
            'validation': vrel.set_index('method').loc[w].to_dict(), 'within_1pp_on_validation': within, 'gamma': X.GAMMA}
    model_io.export_model({p: pickle.loads(ck[key][p]) for p in PARTS}, card, pdir)
    choice = {**card, 'errors': len(errs_t) + len(errs_v) + len(errs_e), 'config_ties': ties}
    json.dump(choice, open(os.path.join(out, 'final_choice.json'), 'w'), indent=1, default=str)
    return choice


def main(mode='full', out='hafi_fl_results', synthetic=False, workers=None, rounds=None):
    smoke = mode == 'smoke'; rounds = rounds or (6 if smoke else None)
    os.makedirs(out, exist_ok=True); logf = open(os.path.join(out, 'final_log.txt'), 'a')
    def log(msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'; print(line, flush=True); logf.write(line + '\n'); logf.flush()
    t0 = time.time(); X._init_worker(synthetic, rounds)
    log(f'final mode={mode} rounds={rounds or S.CFG["rounds"]} cpus={os.cpu_count()} data={X._SRC}')
    workers = workers or max(1, os.cpu_count() or 1)
    pool = mp.get_context('spawn').Pool(workers, initializer=X._init_worker, initargs=(synthetic, rounds)) if workers > 1 else None
    try: res = run(out, pool, smoke, log)
    finally:
        if pool is not None: pool.close(); pool.join()
    json.dump({'mode': mode, 'rounds': rounds or S.CFG['rounds'], 'data_source': X._SRC, 'parts': PARTS, 'grid': GRID, 'frozen': FROZEN,
               'workers': workers, 'wall_time_s': time.time() - t0, 'python': sys.version, 'numpy': np.__version__,
               'platform': platform.platform(), 'result': res}, open(os.path.join(out, 'final_manifest.json'), 'w'), indent=1, default=str)
    log(f'done in {(time.time() - t0) / 60:.1f} min'); logf.close()
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='full', choices=['full', 'smoke']); ap.add_argument('--out', default='hafi_fl_results')
    ap.add_argument('--synthetic', action='store_true'); ap.add_argument('--workers', type=int, default=None); ap.add_argument('--rounds', type=int, default=None)
    a = ap.parse_args(); main(a.mode, a.out, a.synthetic, a.workers, a.rounds)
