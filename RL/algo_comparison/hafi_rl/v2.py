"""v2: one algorithm per decision, pooled over all network/dataset cells.

    T1 client selection  -> contextual combinatorial bandit (Thompson sampling, top-k)   learners.LinTSSelect
    T2 compression       -> DDQN                                                         learners.DQNAgent(double=True)
    T3 send/skip         -> DDQN
    T4 sync/hold         -> MAPPO (centralised critic)                                   learners.PPOAgent(central=True)

Fixed before any v2 result was seen (v1's T3 held-out results had been seen, hence fresh evaluation seeds):
* one policy per track trained on all 6 (scenario, dataset) cells, with a 4-number scenario context appended to every
  observation (deadline, client bandwidth range, max client latency: known network configuration, not a trace)
* 96 training episodes per policy (16 per cell, seeds 101-116), 4 configurations per algorithm (equal budget)
* configuration chosen on validation seeds 151-155 with v1's rule (validation-pool accuracy, no test data)
* held-out seeds 401-410 per track; combination on 501-510 (both never used before)
* frozen settings, environments, rewards, metrics and statistics identical to v1

    python -m hafi_rl.v2 --track T2 --out results/        (T1..T4, COMBO with --policies <dirs>)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')
import argparse, json, pickle, platform, sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

from . import sim_base as S, env as E, policies as P, learners as L, analysis as A
from . import experiment as X

V2_TRAIN_EPISODES = 96
V2_TRAIN_SEEDS = list(range(101, 117))
V2_TEST_SEEDS = list(range(401, 411))
V2_COMBO_SEEDS = list(range(501, 511))
CTX_DIM = 4
V2 = {
    'T1': ('Bandit (Thompson top-k)', [{'v': 0.05}, {'v': 0.2}, {'v': 0.5}, {'v': 1.0}]),
    'T2': ('DDQN', [{'lr': 1e-3, 'upr': 4}, {'lr': 3e-4, 'upr': 4}, {'lr': 1e-3, 'upr': 8}, {'lr': 3e-4, 'upr': 8}]),
    'T3': ('DDQN', [{'lr': 1e-3, 'upr': 4}, {'lr': 3e-4, 'upr': 4}, {'lr': 1e-3, 'upr': 8}, {'lr': 3e-4, 'upr': 8}]),
    'T4': ('MAPPO', [{'lr': 1e-3, 'ent': 0.01}, {'lr': 3e-4, 'ent': 0.01}, {'lr': 1e-3, 'ent': 0.03}, {'lr': 3e-4, 'ent': 0.03}]),
}


def scen_ctx(scen):
    c = E.RLC_SCENARIOS[scen]
    return np.array([c['deadline_ms'] / 1000.0, c['bandwidth_mbps'][0] / 20.0, c['bandwidth_mbps'][1] / 20.0, c['latency_ms'][1] / 200.0])


def make_v2(track, ci):
    kind = X.TRACKS[track]['kind']; hp = V2[track][1][ci]
    if kind == 'SEL': return L.LinTSSelect(v=hp['v'], seed=X.LEARNER_SEED)
    tier, actions, default, feat, mask = P.TRACK_SPECS[kind]; dim = len(feat(X._example_obs(kind))) + CTX_DIM
    if kind == 'SCH': return L.PPOAgent(actions, feat, mask, dim, gamma=X.GAMMA, lr=hp['lr'], central=True, ent_coef=hp['ent'], seed=X.LEARNER_SEED)
    return L.DQNAgent(actions, feat, mask, dim, gamma=X.GAMMA, lr=hp['lr'], double=True, updates_per_round=hp['upr'], seed=X.LEARNER_SEED)


def with_ctx(blob, scen):
    p = pickle.loads(blob); p.ctx = scen_ctx(scen); return pickle.dumps(p)


def job_train_v2(args):
    track, ci, n_ep, cells = args
    t0 = time.time(); agent = make_v2(track, ci); agent.learning = True; curve = []; decisions = 0; tag = X.TRACKS[track]['hook']
    for i in range(n_ep):
        scen, d = cells[i % len(cells)]; seed = V2_TRAIN_SEEDS[(i // len(cells)) % len(V2_TRAIN_SEEDS)]
        agent.eps = P.RLC_EPS[0] + (P.RLC_EPS[1] - P.RLC_EPS[0]) * i / max(n_ep - 1, 1); agent.ctx = scen_ctx(scen)
        te = time.time(); g = X.run_episode(d, seed, {**E.RLC_SCENARIOS[scen], **X.TRACKS[track]['env']}, X._hooks(track, agent), 'train')
        s = X.summarise(g, 'train'); decisions += int(g.attrs['reward_counts'].get(tag, 0))
        curve.append({'track': track, 'method': V2[track][0], 'config': ci, 'episode': i + 1, 'scenario': scen, 'dataset': d, 'seed': seed,
                      'epsilon': agent.eps if track in ('T2', 'T3') else np.nan, 'final_val_accuracy': s['final_val_accuracy'],
                      'final_val_loss': s['final_val_loss'], 'total_bits': s['total_bits'],
                      'mean_reward': next((v for k, v in s.items() if k.startswith('mean_reward_')), np.nan),
                      'optimizer_updates': agent.updates, 'episode_time_s': time.time() - te})
    agent.ctx = None
    info = {'train_time_s': time.time() - t0, 'optimizer_updates': int(agent.updates), 'env_decisions_rewarded': decisions, 'train_episodes': n_ep}
    return (track, ci), pickle.dumps(X.freeze(agent)), curve, info

_safe_v2 = X._safe(job_train_v2)
def safe_train_v2(a): return _safe_v2(a)


def run_track_v2(track, out, pool, smoke, log):
    name, grid = V2[track]; fm = X.fixed_methods(track); base = X.TRACKS[track]['baseline']
    cells = [(s, d) for s in X.SCENARIOS for d in X.DATASETS] if not smoke else [('Moderate', 'MNIST'), ('Tight', 'Fashion-MNIST')]
    n_ep = V2_TRAIN_EPISODES if not smoke else 4
    val_seeds = X.VAL_SEEDS if not smoke else X.VAL_SEEDS[:2]; test_seeds = V2_TEST_SEEDS if not smoke else V2_TEST_SEEDS[:2]
    tag = f'v2_{track}'; pdir = os.path.join(out, 'policies_v2'); os.makedirs(pdir, exist_ok=True)
    log(f'== v2 {track} ({X.TRACKS[track]["name"]}): {name}, {len(grid)} configs x {n_ep} pooled episodes over {len(cells)} cells')
    res, errs_t = X._pmap(pool, safe_train_v2, [(track, ci, n_ep, cells) for ci in range(len(grid))], f'{tag} train', log)
    blobs = {}; curves = []; compute = []
    for key, blob, curve, info in res:
        blobs[key[1]] = blob; curves += curve
        compute.append({'track': track, 'method': name, 'config': key[1], **grid[key[1]], **info})
        open(os.path.join(pdir, f'{tag}__c{key[1]}.pkl'), 'wb').write(blob)
    pd.DataFrame(curves).to_csv(os.path.join(out, f'{tag}_training_curves.csv'), index=False)
    jobs = [(track, s, d, m, -1, None, sd, 'val', None, None) for (s, d) in cells for m in fm if fm[m][1] != 'oracle' for sd in val_seeds]
    jobs += [(track, s, d, name, ci, with_ctx(b, s), sd, 'val', None, None) for ci, b in blobs.items() for (s, d) in cells for sd in val_seeds]
    vres, errs_v = X._pmap(pool, X.safe_eval, jobs, f'{tag} validation', log)
    val = pd.DataFrame(vres); val['label'] = [m if c < 0 else f'{m} c{c}' for m, c in zip(val.method, val.config)]
    val.to_csv(os.path.join(out, f'{tag}_validation_per_seed.csv'), index=False)
    vrel = A.cell_relative(val.assign(method=val.label), base, 'final_val_accuracy')
    labels = [f'{name} c{ci}' for ci in blobs]
    w, ties, _ = A.choose(vrel, labels)
    if w is None: w = vrel[vrel.method.isin(labels)].sort_values('acc_delta_pp', ascending=False).iloc[0].method
    ci = int(w.split(' c')[-1])
    t = vrel.copy(); t['config_chosen'] = t.method == w; t['role'] = t.method.map(lambda m: 'v2 candidate' if m in labels else fm.get(m, (None, '?'))[1])
    t.sort_values('comm_ratio').to_csv(os.path.join(out, f'{tag}_validation_selection.csv'), index=False)
    rel_pol = vrel[vrel.method.isin([w] + [m for m in fm if fm[m][2]])].replace({w: name})
    within = bool(rel_pol.set_index('method').loc[name, 'acc_delta_pp'] >= -A.WINNER_MARGIN_PP)
    rule_winner, rule_ties, _ = A.choose(rel_pol, [name] + [m for m in fm if fm[m][2]])
    win = {'track': track, 'version': 2, 'algorithm': name, 'config_index': ci, 'config': grid[ci], 'config_ties': ties,
           'within_1pp_of_baseline_on_validation': within, 'rule_winner_among_v2_and_fixed_policies': rule_winner, 'rule_ties': rule_ties,
           'failures': sorted({str(e[0]) for e in errs_t + errs_v})}
    json.dump(win, open(os.path.join(out, f'{tag}_choice.json'), 'w'), indent=1, default=str)
    log(f'  {tag}: chose {w} {grid[ci]}; within 1 pp on validation: {within}; rule winner incl. fixed policies: {rule_winner}')
    jobs = [(track, s, d, m, -1, None, sd, 'test', None, None) for (s, d) in cells for m in fm for sd in test_seeds]
    jobs += [(track, s, d, name, ci, with_ctx(blobs[ci], s), sd, 'test', None, None) for (s, d) in cells for sd in test_seeds]
    tres, errs_e = X._pmap(pool, X.safe_eval, jobs, f'{tag} held-out', log)
    test = pd.DataFrame(tres); test['role'] = test.method.map(lambda m: 'v2 candidate' if m == name else fm[m][1])
    test.to_csv(os.path.join(out, f'{tag}_heldout_per_seed.csv'), index=False)
    cdf = pd.DataFrame(compute); cdf['chosen'] = cdf.config == ci
    X.report_track(track, test, cdf.assign(scenario='ALL', dataset='ALL'), {name: ci}, out, log, tag=tag)
    return win


def run_combo_v2(out, pool, roots, smoke, log):
    pols = {}; choices = {}
    for t in ('T1', 'T2', 'T3', 'T4'):
        f = X._find(roots, f'v2_{t}_choice.json')
        if f is None: raise FileNotFoundError(f'v2_{t}_choice.json not found under {roots}')
        choices[t] = json.load(open(f)); pols[t] = open(X._find(roots, f'v2_{t}__c{choices[t]["config_index"]}.pkl'), 'rb').read()
    cells = [(s, d) for s in X.SCENARIOS for d in X.DATASETS] if not smoke else [('Moderate', 'MNIST')]
    seeds = V2_COMBO_SEEDS if not smoke else V2_COMBO_SEEDS[:2]; hook = {t: X.TRACKS[t]['hook'] for t in X.TRACKS}
    frozen = {'T1': 'Random-k (baseline)', 'T2': 'HAFI-FL TopK fixed 10% (baseline)', 'T3': 'Always send (baseline)', 'T4': 'Always sync (baseline)'}
    heur = {'T1': 'FedCS', 'T2': 'Fit deadline <=10%', 'T3': 'Skip if late', 'T4': 'Periodic tau=2'}
    v2 = {t: 'V2' for t in X.TRACKS}
    methods = {'Frozen baseline (Random-k, 10%, send, sync)': frozen,
               'All available + fixed (reference, no k limit)': {**frozen, 'T1': 'All available (reference, no k limit)'},
               'ALL heuristics (FedCS, fit<=10%, skip-if-late, tau=2)': heur,
               'v2 combined (bandit, DDQN, DDQN, MAPPO; frozen)': v2,
               'Oracle selection + fixed (privileged upper bound)': {**frozen, 'T1': 'Oracle (privileged upper bound)'}}
    for t in X.TRACKS: methods[f'v2 {t} only ({V2[t][0]})'] = {**frozen, t: 'V2'}
    log(f'== v2 COMBO: {len(methods)} methods x {len(cells)} cells x {len(seeds)} seeds (untouched seeds {seeds})')
    jobs = []
    for mname, choice in methods.items():
        for (s, d) in cells:
            hs = {hook[t]: (with_ctx(pols[t], s) if choice[t] == 'V2' else ('fixed', t, choice[t])) for t in X.TRACKS}
            for sd in seeds: jobs.append(('COMBO', s, d, mname, -1, None, sd, 'test', X.SEL_ENV, hs))
    res, errs = X._pmap(pool, X.safe_eval, jobs, 'v2 COMBO held-out', log)
    test = pd.DataFrame(res); test.to_csv(os.path.join(out, 'v2_COMBO_heldout_per_seed.csv'), index=False)
    base = 'Frozen baseline (Random-k, 10%, send, sync)'
    A.paired_table(test, base).to_csv(os.path.join(out, 'v2_COMBO_paired_vs_baseline.csv'), index=False)
    A.pareto(A.cell_relative(test, base, 'final_test_accuracy')).to_csv(os.path.join(out, 'v2_COMBO_relative.csv'), index=False)
    b = test[test.method == base].set_index(['scenario', 'dataset', 'seed']); c = test[test.method.str.startswith('v2 combined')].set_index(['scenario', 'dataset', 'seed'])
    singles = [m for m in methods if m.startswith('v2 T')]; rows = []
    for metric, f in (('final_test_accuracy', lambda x, y: 100 * (x - y)), ('total_bits', lambda x, y: 100 * (x / y - 1)), ('cloud_facing_bits', lambda x, y: 100 * (x / y - 1))):
        comb = f(c[metric], b[metric]); add = sum(f(test[test.method == m].set_index(['scenario', 'dataset', 'seed'])[metric], b[metric]) for m in singles)
        inter = (comb - add).groupby(level='seed').mean()
        rows.append({'metric': metric, 'combined_effect_mean': float(comb.groupby(level='seed').mean().mean()),
                     'sum_of_single_effects_mean': float(add.groupby(level='seed').mean().mean()),
                     **{f'interaction_{k}': v for k, v in A.paired_stats(inter.values, np.zeros(len(inter))).items()}})
    pd.DataFrame(rows).to_csv(os.path.join(out, 'v2_COMBO_interactions.csv'), index=False)
    test.groupby(['scenario', 'dataset', 'method']).agg(n=('seed', 'count'), test_acc_mean=('final_test_accuracy', 'mean'), test_acc_std=('final_test_accuracy', 'std'),
        total_Mbit=('total_bits', lambda x: x.mean() / 1e6), cloud_Mbit=('cloud_facing_bits', lambda x: x.mean() / 1e6), client_misses=('client_misses', 'mean'),
        edge_misses=('edge_misses', 'mean'), delivered_rate=('mean_delivered_rate', 'mean'), jain_delivered=('jain_delivered', 'mean'),
        mean_fraction=('mean_fraction', 'mean'), skipped_per_round=('skipped_per_round', 'mean'), held_per_round=('held_per_round', 'mean'),
        selected_per_round=('selected_per_round', 'mean')).reset_index().to_csv(os.path.join(out, 'v2_COMBO_summary.csv'), index=False)
    json.dump({'choices': choices, 'methods': methods, 'seeds': seeds, 'env': X.SEL_ENV, 'errors': len(errs)}, open(os.path.join(out, 'v2_COMBO_manifest.json'), 'w'), indent=1, default=str)
    return choices


def main(track='T2', mode='full', out='hafi_fl_results', synthetic=False, workers=None, policy_roots=None, rounds=None):
    smoke = mode == 'smoke'; rounds = rounds or (6 if smoke else None)
    os.makedirs(out, exist_ok=True); logf = open(os.path.join(out, f'v2_{track}_log.txt'), 'a')
    def log(msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'; print(line, flush=True); logf.write(line + '\n'); logf.flush()
    t0 = time.time(); X._init_worker(synthetic, rounds)
    log(f'v2 track={track} mode={mode} rounds={rounds or S.CFG["rounds"]} cpus={os.cpu_count()} data={X._SRC}')
    workers = workers or max(1, os.cpu_count() or 1)
    pool = mp.get_context('spawn').Pool(workers, initializer=X._init_worker, initargs=(synthetic, rounds)) if workers > 1 else None
    try:
        if track == 'JOINT':
            from .joint import run_joint
            res = run_joint(out, pool, smoke, log)
        elif track == 'COMBO': res = run_combo_v2(out, pool, policy_roots or [out], smoke, log)
        else: res = run_track_v2(track, out, pool, smoke, log)
    finally:
        if pool is not None: pool.close(); pool.join()
    json.dump({'version': 2, 'track': track, 'mode': mode, 'rounds': rounds or S.CFG['rounds'], 'data_source': X._SRC, 'algorithms': V2,
               'train_episodes': V2_TRAIN_EPISODES if not smoke else 4, 'train_seeds': V2_TRAIN_SEEDS, 'val_seeds': X.VAL_SEEDS,
               'test_seeds': V2_TEST_SEEDS, 'combo_seeds': V2_COMBO_SEEDS, 'scenario_context': 'deadline/1000, bw_lo/20, bw_hi/20, lat_hi/200',
               'frozen_settings': X.FROZEN, 'tracks': X.TRACKS, 'gamma': X.GAMMA, 'workers': workers, 'wall_time_s': time.time() - t0,
               'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(), 'result': res},
              open(os.path.join(out, f'v2_{track}_manifest.json'), 'w'), indent=1, default=str)
    log(f'done in {(time.time() - t0) / 60:.1f} min'); logf.close()
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', default='T2', choices=['T1', 'T2', 'T3', 'T4', 'COMBO', 'JOINT']); ap.add_argument('--mode', default='full', choices=['full', 'smoke'])
    ap.add_argument('--out', default='hafi_fl_results'); ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--workers', type=int, default=None); ap.add_argument('--rounds', type=int, default=None); ap.add_argument('--policies', nargs='*', default=None)
    a = ap.parse_args(); main(a.track, a.mode, a.out, a.synthetic, a.workers, a.policies, a.rounds)
