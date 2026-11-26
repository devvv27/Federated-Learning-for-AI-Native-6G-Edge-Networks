"""Four-track comparison of DQN, DDQN, PPO and MAPPO for HAFI-FL control, plus the frozen combination.

Usage (also what the Kaggle notebooks run):
    python -m hafi_rl.experiment --track T2 --mode full --out results/
    python -m hafi_rl.experiment --track COMBO --mode full --out results/ --policies <dir with the four track outputs>
    python -m hafi_rl.experiment --track T3 --mode smoke --synthetic --out /tmp/x      # quick local check

Protocol (see README.md): train on seeds 101-108 (two passes = 16 episodes for every learner), choose one of two
configurations per learner and the track winner on validation seeds 151-155 using validation-pool accuracy only
(the test set is not even passed to training/validation workers), report held-out seeds 201-210 (the existing
manifests' evaluation seeds), and evaluate the frozen combination on untouched seeds 301-310.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')
import argparse, copy, io, json, pickle, platform, sys, time, traceback
import multiprocessing as mp
import numpy as np
import pandas as pd

from . import sim_base as S
from . import env as E
from . import policies as P
from . import learners as L
from . import analysis as A
from .selectors import (RandomSelector, FedCSSelector, PowerOfChoiceSelector, OortSelector, LinUCBSelector,
                        ThompsonLinearSelector, OracleSelector)

TRAIN_SEEDS = list(range(101, 109))      # existing RL manifests (rlcomm_*_manifest.json)
VAL_SEEDS = list(range(151, 156))        # new; disjoint from training and evaluation seeds
TEST_SEEDS = list(range(201, 211))       # existing RL manifests' evaluation seeds
COMBO_SEEDS = list(range(301, 311))      # untouched by any training, tuning or selection
TRAIN_EPISODES = 16                      # = two passes over TRAIN_SEEDS, identical for every learner
LEARNER_SEED = 7                         # existing train_agent() used seed=7
SCENARIOS = list(E.RLC_SCENARIOS)        # Nominal, Moderate, Tight
DATASETS = list(E.RLC_DATASETS)          # MNIST, Fashion-MNIST

# ---- frozen settings (defined from the existing implementation) ----
FROZEN = {'sel': 'all available clients (no selection limit; existing HAFI-FL TopK)', 'ac': 'Top-K 10% (RLC_DEFAULT_FRACTION)',
          'com': 'always send', 'sch': 'always sync (hold limit TAU_MAX=4 still enforced)'}
SEL_ENV = {'num_clients': 40, 'selector_k': 3, 'link_model': 'persistent'}   # client_selection.ipynb option A (rl_cfg)
TRACKS = {
    'T1': dict(name='client selection', kind='SEL', hook='sel', env=SEL_ENV, baseline='Random-k (baseline)'),
    'T2': dict(name='compression level', kind='AC', hook='ac', env={}, baseline='HAFI-FL TopK fixed 10% (baseline)'),
    'T3': dict(name='client send/skip', kind='COM', hook='com', env={}, baseline='Always send (baseline)'),
    'T4': dict(name='edge sync/hold', kind='SCH', hook='sch', env={}, baseline='Always sync (baseline)'),
}
LEARNERS = ['DQN', 'DDQN', 'PPO', 'MAPPO', 'TabQ', 'TabQ-g0']
CANDIDATES = ['DQN', 'DDQN', 'PPO', 'MAPPO']
GRID = {'DQN': [{'lr': 1e-3}, {'lr': 3e-4}], 'DDQN': [{'lr': 1e-3}, {'lr': 3e-4}],
        'PPO': [{'lr': 1e-3}, {'lr': 3e-4}], 'MAPPO': [{'lr': 1e-3}, {'lr': 3e-4}],
        'TabQ': [{'alpha': 0.15}, {'alpha': 0.30}], 'TabQ-g0': [{'alpha': 0.15}, {'alpha': 0.30}]}
GAMMA = P.RLC_GAMMA

# fixed policies per track: name -> (factory(seed) -> policy or None, role, eligible for winner)
def fixed_methods(track):
    if track == 'T1':
        return {'Random-k (baseline)': (lambda s: RandomSelector(seed=s), 'baseline', True),
                'FedCS': (lambda s: FedCSSelector(), 'heuristic', True),
                'PowerOfChoice': (lambda s: PowerOfChoiceSelector(seed=s), 'heuristic', True),
                'Oort': (lambda s: OortSelector(seed=s), 'heuristic', True),
                'LinUCB': (lambda s: LinUCBSelector(), 'existing bandit', True),
                'Thompson': (lambda s: ThompsonLinearSelector(seed=s), 'existing bandit', True),
                'All available (reference, no k limit)': (lambda s: None, 'reference', False),
                'Oracle (privileged upper bound)': (lambda s: OracleSelector(), 'oracle', False)}
    if track == 'T2':
        return {'HAFI-FL TopK fixed 10% (baseline)': (lambda s: P.FixedPolicy(E.RLC_DEFAULT_FRACTION), 'baseline', True),
                'Fixed 100% (full precision)': (lambda s: P.FixedPolicy(1.0), 'heuristic', True),
                'Fit deadline': (lambda s: P.FitDeadlineCompression(1.0), 'heuristic', True),
                'Fit deadline <=10%': (lambda s: P.FitDeadlineCompression(E.RLC_DEFAULT_FRACTION), 'heuristic', True)}
    if track == 'T3':
        return {'Always send (baseline)': (lambda s: P.FixedPolicy(True), 'baseline', True),
                'Skip if late': (lambda s: P.SkipIfLate(None), 'heuristic', True)}
    if track == 'T4':
        return {'Always sync (baseline)': (lambda s: P.FixedPolicy(True), 'baseline', True),
                'Periodic tau=2': (lambda s: P.PeriodicSync(2), 'heuristic', True),
                'Periodic tau=4': (lambda s: P.PeriodicSync(4), 'heuristic', True)}
    raise ValueError(track)

# names of the same deterministic policies in the existing results (for the exact-reproduction check)
EXISTING_NAME = {'HAFI-FL TopK fixed 10% (baseline)': 'HAFI-FL TopK (fixed 10%)', 'Always send (baseline)': 'HAFI-FL TopK (fixed 10%)',
                 'Always sync (baseline)': 'HAFI-FL TopK (fixed 10%)', 'Fit deadline': 'AC heuristic: fit deadline',
                 'Fit deadline <=10%': 'AC heuristic: fit deadline <=10%', 'Skip if late': 'COM heuristic: skip if late',
                 'Periodic tau=2': 'SCH periodic tau=2', 'Periodic tau=4': 'SCH periodic tau=4'}


def make_learner(track, method, cfg_idx):
    kind = TRACKS[track]['kind']; hp = GRID[method][cfg_idx]
    if kind == 'SEL':
        if method in ('DQN', 'DDQN'): return L.DQNSelect(P.SEL_DIM, gamma=GAMMA, lr=hp['lr'], double=(method == 'DDQN'), seed=LEARNER_SEED)
        if method in ('PPO', 'MAPPO'): return L.PPOSelect(P.SEL_DIM, gamma=GAMMA, lr=hp['lr'], central=(method == 'MAPPO'), seed=LEARNER_SEED, n_edges=S.CFG['edge_clusters'])
        return P.make_q('SEL', 0.0 if method == 'TabQ-g0' else GAMMA, LEARNER_SEED, alpha=hp['alpha'])
    tier, actions, default, feat, mask = P.TRACK_SPECS[kind]; dim = len(feat(_example_obs(kind)))
    if method in ('DQN', 'DDQN'): return L.DQNAgent(actions, feat, mask, dim, gamma=GAMMA, lr=hp['lr'], double=(method == 'DDQN'), seed=LEARNER_SEED)
    if method in ('PPO', 'MAPPO'): return L.PPOAgent(actions, feat, mask, dim, gamma=GAMMA, lr=hp['lr'], central=(method == 'MAPPO'), seed=LEARNER_SEED)
    return P.make_q(kind, 0.0 if method == 'TabQ-g0' else GAMMA, LEARNER_SEED, alpha=hp['alpha'])


def _example_obs(kind):
    return {'AC': {'feasible': [True] * 5, 'progress': 0.0, 'res_ratio': 1.0},
            'COM': {'pred_ms': 1.0, 'budget_ms': 2.0, 'norm_ratio': 1.0, 'staleness': 0},
            'SCH': {'hold_count': 0, 'bh_feasible': True, 'drift_ratio': 1.0, 'progress': 0.0}}[kind]


def freeze(agent):
    """Drop training-only buffers so the frozen policy is small and evaluation cannot keep learning."""
    agent.learning = False; agent.eps = 0.0
    for a in ('buf', 'traj', 'pending', 'cur', 'round_steps', 'cid_step', 'last'):
        if hasattr(agent, a): setattr(agent, a, [] if a == 'buf' else {})
    return agent

# ------------------------------------------------------------------------------------------------------- workers
_DATA = {}; _SRC = {}

def _init_worker(synthetic, rounds):
    global _DATA, _SRC
    if not _DATA:
        _DATA, _SRC = S.load_datasets(DATASETS, allow_synthetic=synthetic)
    os.environ['HAFI_ROUNDS'] = str(rounds or '')

def _rounds():
    r = os.environ.get('HAFI_ROUNDS', ''); return int(r) if r else None

def _env_args(dataset, split):
    """Training and validation never receive the test set: a 1-example placeholder stands in for it."""
    Xtr, ytr, Xte, yte = _DATA[dataset]
    if split == 'test': return Xtr, ytr, Xte, yte
    return Xtr, ytr, Xtr[:1], ytr[:1]

def run_episode(dataset, seed, cfg, hooks, split):
    Xtr, ytr, Xte, yte = _env_args(dataset, split)
    return E.run_hafi_comm(dataset, Xtr, ytr, Xte, yte, seed, cfg_overrides=cfg, rounds=_rounds(), **hooks)

def summarise(g, split):
    last = g.iloc[-1]
    rs = g.attrs.get('reward_sums', {}); rc = g.attrs.get('reward_counts', {})
    return {'final_test_accuracy': float(last.primary_accuracy) if split == 'test' else np.nan,
            'final_val_accuracy': float(last.val_accuracy), 'final_val_loss': float(last.val_loss),
            'total_bits': float(g.total_communication_bits.sum()), 'client_uplink_bits': float(g.client_uplink_bits.sum()),
            'cloud_facing_bits': float(g.cloud_facing_bits.sum()),
            'successful_bits': float(g.successful_client_uplink_bits.sum() + g.successful_backhaul_bits.sum()),
            'client_misses': float(g.client_deadline_misses.sum()), 'edge_misses': float(g.edge_e2e_deadline_misses.sum()),
            'edge_quorum_misses': float(g.edge_quorum_misses.sum()), 'mean_delivered_rate': float(g.delivered_client_rate.mean()),
            'delivered_updates': float(g.delivered_clients.sum()), 'attempted_uploads': float(g.attempted_uploads.sum()),
            'mean_fraction': float(g.mean_fraction.mean()), 'skipped_per_round': float(g.skipped_clients.mean()),
            'held_per_round': float(g.held_edges.mean()), 'synced_per_round': float(g.synced_edges.mean()),
            'selected_per_round': float(g.selected_clients.mean()), 'available_per_round': float(g.available_clients.mean()),
            'jain_selected': float(g.attrs['jain_selected']), 'jain_delivered': float(g.attrs['jain_delivered']),
            **{f'mean_reward_{k}': rs[k] / max(rc[k], 1) for k in rs}}

def _hooks(track, policy):
    return {} if policy is None else {TRACKS[track]['hook']: policy}

def job_train(args):
    track, scen, dataset, method, ci, n_ep = args
    t0 = time.time(); agent = make_learner(track, method, ci); agent.learning = True; curve = []; decisions = 0
    tag = TRACKS[track]['hook']
    cfg = {**E.RLC_SCENARIOS[scen], **TRACKS[track]['env']}
    for i in range(n_ep):
        seed = TRAIN_SEEDS[i % len(TRAIN_SEEDS)]
        agent.eps = P.RLC_EPS[0] + (P.RLC_EPS[1] - P.RLC_EPS[0]) * i / max(n_ep - 1, 1)
        te = time.time(); g = run_episode(dataset, seed, cfg, _hooks(track, agent), 'train')
        s = summarise(g, 'train'); decisions += int(g.attrs['reward_counts'].get(tag, 0))
        curve.append({'track': track, 'scenario': scen, 'dataset': dataset, 'method': method, 'config': ci, 'episode': i + 1, 'seed': seed,
                      'epsilon': agent.eps if method in ('DQN', 'DDQN', 'TabQ', 'TabQ-g0') else np.nan,
                      'final_val_accuracy': s['final_val_accuracy'], 'final_val_loss': s['final_val_loss'], 'total_bits': s['total_bits'],
                      'mean_reward': next((v for k, v in s.items() if k.startswith('mean_reward_')), np.nan),
                      'optimizer_updates': agent.updates, 'episode_time_s': time.time() - te})
    info = {'train_time_s': time.time() - t0, 'optimizer_updates': int(agent.updates),
            'env_decisions_rewarded': decisions, 'train_episodes': n_ep,
            'q_states': len(agent.Q) if hasattr(agent, 'Q') else np.nan}
    return (track, scen, dataset, method, ci), pickle.dumps(freeze(agent)), curve, info

def job_eval(args):
    track, scen, dataset, method, ci, policy_blob, seed, split, cfg_extra, hooks_spec = args
    t0 = time.time()
    if hooks_spec is not None:          # combination: dict hook -> blob or ('fixed', track, method)
        hooks = {}
        for h, spec in hooks_spec.items():
            if spec is None: continue
            if isinstance(spec, tuple) and spec[0] == 'fixed':
                p = fixed_methods(spec[1])[spec[2]][0](seed)
                if p is not None: hooks[h] = p
            else: hooks[h] = pickle.loads(spec)
        cfg = {**E.RLC_SCENARIOS[scen], **cfg_extra}
    else:
        cfg = {**E.RLC_SCENARIOS[scen], **TRACKS[track]['env']}
        policy = pickle.loads(policy_blob) if policy_blob is not None else fixed_methods(track)[method][0](seed)
        hooks = _hooks(track, policy)
    g = run_episode(dataset, seed, cfg, hooks, split)
    return {'track': track, 'scenario': scen, 'dataset': dataset, 'method': method, 'config': ci, 'split': split, 'seed': seed,
            **summarise(g, split), 'eval_time_s': time.time() - t0}

def _safe(fn):
    def w(a):
        try: return ('ok', fn(a))
        except Exception: return ('error', (a[:5] if isinstance(a, tuple) else a, traceback.format_exc()))
    return w
_safe_train = _safe(job_train); _safe_eval = _safe(job_eval)
def safe_train(a): return _safe_train(a)
def safe_eval(a): return _safe_eval(a)

def _pmap(pool, fn, jobs, label, log):
    out = []; errs = []; t0 = time.time(); n = len(jobs)
    it = pool.imap_unordered(fn, jobs) if pool is not None else map(fn, jobs)
    for i, (status, res) in enumerate(it, 1):
        (out if status == 'ok' else errs).append(res)
        if i == 1 or i % max(1, n // 20) == 0 or i == n:
            el = time.time() - t0; log(f'  {label}: {i}/{n} ({el / 60:.1f} min, ~{el / i * (n - i) / 60:.0f} min left, {len(errs)} errors)')
    for a, tb in errs: log(f'  ERROR in {label} job {a}:\n{tb}')
    return out, errs

# ------------------------------------------------------------------------------------------------------- track
def run_track(track, out, pool, smoke, log):
    spec = TRACKS[track]; fm = fixed_methods(track); base = spec['baseline']
    cells = [(s, d) for s in SCENARIOS for d in DATASETS] if not smoke else [('Moderate', 'MNIST')]
    n_ep = TRAIN_EPISODES if not smoke else 2
    val_seeds = VAL_SEEDS if not smoke else VAL_SEEDS[:2]; test_seeds = TEST_SEEDS if not smoke else TEST_SEEDS[:2]
    pdir = os.path.join(out, 'policies', track); os.makedirs(pdir, exist_ok=True)
    log(f'== {track} ({spec["name"]}): {len(cells)} cells, learners {LEARNERS} x {len(GRID["DQN"])} configs, {n_ep} training episodes each')
    # 1. training
    jobs = [(track, s, d, m, ci, n_ep) for (s, d) in cells for m in LEARNERS for ci in range(len(GRID[m]))]
    res, errs_t = _pmap(pool, safe_train, jobs, f'{track} train', log)
    blobs = {}; curves = []; compute = []
    for key, blob, curve, info in res:
        blobs[key] = blob; curves += curve
        compute.append({'track': track, 'scenario': key[1], 'dataset': key[2], 'method': key[3], 'config': key[4], **GRID[key[3]][key[4]], **info})
        with open(os.path.join(pdir, f'{key[1]}__{key[2]}__{key[3]}__c{key[4]}.pkl'), 'wb') as f: f.write(blob)
    pd.DataFrame(curves).to_csv(os.path.join(out, f'algo_{track}_training_curves.csv'), index=False)
    compute = pd.DataFrame(compute)
    # 2. validation (validation-pool accuracy only; no test data in these workers)
    jobs = [(track, s, d, m, -1, None, sd, 'val', None, None) for (s, d) in cells for m in fm if fm[m][1] != 'oracle' for sd in val_seeds]
    jobs += [(track, k[1], k[2], k[3], k[4], b, sd, 'val', None, None) for k, b in blobs.items() for sd in val_seeds]
    vres, errs_v = _pmap(pool, safe_eval, jobs, f'{track} validation', log)
    val = pd.DataFrame(vres); val['label'] = [m if c < 0 else f'{m} c{c}' for m, c in zip(val.method, val.config)]
    val.to_csv(os.path.join(out, f'algo_{track}_validation_per_seed.csv'), index=False)
    vrel = A.cell_relative(val.assign(method=val.label), base, 'final_val_accuracy')
    # 2a. one configuration per learner (same rule as the winner, validation only)
    chosen_cfg = {}; cfg_rows = []
    for m in LEARNERS:
        labels = [f'{m} c{ci}' for ci in range(len(GRID[m]))]
        w, ties, t = A.choose(vrel, labels)
        if w is None:   # none within the margin: keep the most accurate configuration, flagged
            sub = vrel[vrel.method.isin(labels)].sort_values('acc_delta_pp', ascending=False); w = sub.iloc[0].method if len(sub) else None
        if w is None: continue
        chosen_cfg[m] = int(w.split(' c')[-1])
        for _, r in vrel[vrel.method.isin(labels)].iterrows():
            cfg_rows.append({'method': m, 'label': r.method, **GRID[m][int(r.method.split(' c')[-1])], 'val_acc_delta_pp': r.acc_delta_pp,
                             'val_comm_ratio': r.comm_ratio, 'chosen': r.method == w})
    pd.DataFrame(cfg_rows).to_csv(os.path.join(out, f'algo_{track}_config_selection.csv'), index=False)
    # 2b. winner among eligible policies (fixed baselines/heuristics + chosen learner configs)
    vrel2 = vrel.copy(); vrel2['policy'] = vrel2.method
    for m, ci in chosen_cfg.items(): vrel2.loc[vrel2.method == f'{m} c{ci}', 'policy'] = m
    vpol = vrel2[vrel2.method.isin([f'{m} c{ci}' for m, ci in chosen_cfg.items()] + [m for m in fm])].copy()
    vpol['method'] = vpol.policy
    eligible = [m for m in fm if fm[m][2]] + list(chosen_cfg)
    winner, ties, wtab = A.choose(vpol, eligible)
    vpar = A.pareto(vpol[vpol.method.isin(eligible)])
    roles = {**{m: fm[m][1] for m in fm}, **{m: ('candidate' if m in CANDIDATES else 'tabular baseline') for m in LEARNERS}}
    wtab = wtab.merge(vpar[['method', 'pareto_optimal']], on='method', how='left'); wtab['role'] = wtab.method.map(roles)
    wtab['winner'] = wtab.method == winner; wtab['tied_with_winner'] = wtab.method.isin(ties)
    wtab.sort_values('comm_ratio').to_csv(os.path.join(out, f'algo_{track}_validation_selection.csv'), index=False)
    failures = sorted({e[0][3] for e in errs_t} | {e[0][3] for e in errs_v})
    cand = [m for m in chosen_cfg if m in CANDIDATES]
    best_candidate = A.choose(vpol, cand)[0] if cand else None
    win = {'track': track, 'name': spec['name'], 'baseline': base, 'winner': winner, 'ties': ties,
           'winner_config': GRID[winner][chosen_cfg[winner]] if winner in chosen_cfg else None,
           'winner_config_index': chosen_cfg.get(winner), 'chosen_configs': chosen_cfg, 'best_rl_candidate_within_margin': best_candidate,
           'rule': f'validation seeds {val_seeds}; equal weight per (scenario, dataset); eligible if accuracy >= baseline - {A.WINNER_MARGIN_PP} pp; '
                   f'lowest total communication; ties within {100 * A.COMM_TIE_REL:.0f}% broken by higher validation accuracy',
           'failures': failures}
    json.dump(win, open(os.path.join(out, f'algo_{track}_winner.json'), 'w'), indent=1, default=str)
    log(f'  {track} validation winner: {winner} (ties: {ties}); best RL candidate within margin: {best_candidate}')
    # 3. held-out evaluation: every fixed policy + the chosen configuration of every learner
    jobs = [(track, s, d, m, -1, None, sd, 'test', None, None) for (s, d) in cells for m in fm for sd in test_seeds]
    jobs += [(track, s, d, m, ci, blobs[(track, s, d, m, ci)], sd, 'test', None, None)
             for (s, d) in cells for m, ci in chosen_cfg.items() if (track, s, d, m, ci) in blobs for sd in test_seeds]
    tres, errs_e = _pmap(pool, safe_eval, jobs, f'{track} held-out', log)
    test = pd.DataFrame(tres); test['role'] = test.method.map(roles)
    test.to_csv(os.path.join(out, f'algo_{track}_heldout_per_seed.csv'), index=False)
    report_track(track, test, compute, chosen_cfg, out, log)
    return win

def report_track(track, test, compute, chosen_cfg, out, log, tag=None):
    base = TRACKS[track]['baseline']; tag = tag or f'algo_{track}'
    summ = test.groupby(['scenario', 'dataset', 'method', 'role']).agg(
        n=('seed', 'count'), test_acc_mean=('final_test_accuracy', 'mean'), test_acc_std=('final_test_accuracy', 'std'),
        total_Mbit=('total_bits', lambda x: x.mean() / 1e6), cloud_Mbit=('cloud_facing_bits', lambda x: x.mean() / 1e6),
        client_Mbit=('client_uplink_bits', lambda x: x.mean() / 1e6), client_misses=('client_misses', 'mean'), edge_misses=('edge_misses', 'mean'),
        delivered_rate=('mean_delivered_rate', 'mean'), jain_delivered=('jain_delivered', 'mean'), mean_fraction=('mean_fraction', 'mean'),
        skipped_per_round=('skipped_per_round', 'mean'), held_per_round=('held_per_round', 'mean'), selected_per_round=('selected_per_round', 'mean'),
        eval_time_s=('eval_time_s', 'mean')).reset_index()
    summ.to_csv(os.path.join(out, f'{tag}_heldout_summary.csv'), index=False)
    pt = A.paired_table(test, base); pt.to_csv(os.path.join(out, f'{tag}_paired_vs_baseline.csv'), index=False)
    rel = A.pareto(A.cell_relative(test, base, 'final_test_accuracy')); rel['role'] = rel.method.map(dict(zip(test.method, test.role)))
    rel.to_csv(os.path.join(out, f'{tag}_heldout_relative.csv'), index=False)
    # candidates head-to-head (aggregate, Holm within the family of 6 pairs)
    rows = []
    for i, a in enumerate(CANDIDATES):
        for b in CANDIDATES[i + 1:]:
            ja = test[test.method == a].merge(test[test.method == b], on=['scenario', 'dataset', 'seed'], suffixes=('', '_b'))
            if ja.empty: continue
            d = ja.assign(_d=100 * (ja.final_test_accuracy - ja.final_test_accuracy_b)).groupby('seed')._d.mean()
            c = ja.assign(_d=100 * (ja.total_bits / ja.total_bits_b - 1)).groupby('seed')._d.mean()
            rows.append({'method': a, 'versus': b, 'metric': 'final_test_accuracy', 'unit': 'pp', **A.paired_stats(d.values, np.zeros(len(d)))})
            rows.append({'method': a, 'versus': b, 'metric': 'total_bits', 'unit': 'pct', **A.paired_stats(c.values, np.zeros(len(c)))})
    h2h = pd.DataFrame(rows)
    if len(h2h):
        for m_, idx in h2h.groupby('metric').groups.items(): h2h.loc[idx, 'p_holm'] = A.holm(h2h.loc[idx, 'p_t'].fillna(1).values)
    h2h.to_csv(os.path.join(out, f'{tag}_candidates_head_to_head.csv'), index=False)
    if len(compute):
        comp = compute.copy(); comp['chosen'] = [chosen_cfg.get(m) == c for m, c in zip(comp.method, comp.config)]
        comp.to_csv(os.path.join(out, f'{tag}_compute.csv'), index=False)
    # exact reproduction of the existing deterministic policies (only meaningful with the real datasets)
    ref = pd.read_csv(os.path.join(os.path.dirname(__file__), 'reference', 'existing_deterministic_per_seed.csv'))
    rr = []
    if track != 'T1':
        for m, old in EXISTING_NAME.items():
            mine = test[test.method == m]
            if mine.empty: continue
            j = mine.merge(ref[ref.method == old], on=['scenario', 'dataset', 'seed'], suffixes=('', '_old'))
            for _, r in j.iterrows():
                rr.append({'method': m, 'existing_method': old, 'scenario': r.scenario, 'dataset': r.dataset, 'seed': r.seed,
                           'acc_new': r.final_test_accuracy, 'acc_old': r.final_accuracy, 'bits_new': r.total_bits, 'bits_old': r.total_bits_old,
                           'cloud_new': r.cloud_facing_bits, 'cloud_old': r.cloud_facing_bits_old,
                           'match': bool(abs(r.final_test_accuracy - r.final_accuracy) < 1e-9 and r.total_bits == r.total_bits_old and r.cloud_facing_bits == r.cloud_facing_bits_old)})
    rr = pd.DataFrame(rr); rr.to_csv(os.path.join(out, f'{tag}_reproduction_check.csv'), index=False)
    if len(rr): log(f'  {tag} reproduction of existing deterministic results: {int(rr.match.sum())}/{len(rr)} per-seed rows match exactly')
    plot_track(track, test, rel, out, tag)

def plot_track(track, test, rel, out, tag=None):
    tag = tag or f'algo_{track}'
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except Exception: return
    pdir = os.path.join(out, 'plots'); os.makedirs(pdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for _, r in rel.iterrows():
        mk = {'candidate': 'o', 'baseline': 's', 'oracle': '*', 'reference': 'D'}.get(r.role, '^')
        ax.scatter(100 * (r.comm_ratio - 1), r.acc_delta_pp, marker=mk, s=60)
        ax.annotate(r.method, (100 * (r.comm_ratio - 1), r.acc_delta_pp), fontsize=7, xytext=(3, 3), textcoords='offset points')
    ax.axhline(-A.WINNER_MARGIN_PP, ls='--', lw=0.8, c='grey'); ax.axhline(0, lw=0.6, c='k'); ax.axvline(0, lw=0.6, c='k')
    ax.set_xlabel('total communication vs baseline (%)'); ax.set_ylabel('test accuracy vs baseline (pp)')
    ax.set_title(f'{track} {TRACKS[track]["name"]}: held-out seeds, mean over 6 cells'); fig.tight_layout()
    fig.savefig(os.path.join(pdir, f'{tag}_pareto.png'), dpi=130); plt.close(fig)

# ------------------------------------------------------------------------------------------------------- combination
def run_combination(out, pool, policy_roots, smoke, log):
    wins = {}; blobs = {}
    for t in ('T1', 'T2', 'T3', 'T4'):
        wf = _find(policy_roots, f'algo_{t}_winner.json')
        if wf is None: raise FileNotFoundError(f'winner file for {t} not found under {policy_roots}')
        wins[t] = json.load(open(wf)); blobs[t] = os.path.join(os.path.dirname(wf), 'policies', t)
    cells = [(s, d) for s in SCENARIOS for d in DATASETS] if not smoke else [('Moderate', 'MNIST')]
    seeds = COMBO_SEEDS if not smoke else COMBO_SEEDS[:2]
    hook = {t: TRACKS[t]['hook'] for t in TRACKS}

    def spec_for(t, method, s, d):
        if method in fixed_methods(t): return ('fixed', t, method)
        ci = wins[t]['chosen_configs'][method]
        return open(os.path.join(blobs[t], f'{s}__{d}__{method}__c{ci}.pkl'), 'rb').read()
    frozen = {'T1': 'Random-k (baseline)', 'T2': 'HAFI-FL TopK fixed 10% (baseline)', 'T3': 'Always send (baseline)', 'T4': 'Always sync (baseline)'}
    heur = {'T1': 'FedCS', 'T2': 'Fit deadline <=10%', 'T3': 'Skip if late', 'T4': 'Periodic tau=2'}
    tab = {t: 'TabQ' for t in TRACKS}
    win = {t: wins[t]['winner'] or frozen[t] for t in TRACKS}
    methods = {'Frozen baseline (Random-k, 10%, send, sync)': frozen,
               'All available + fixed (reference, no k limit)': {**frozen, 'T1': 'All available (reference, no k limit)'},
               'ALL heuristics (FedCS, fit<=10%, skip-if-late, tau=2)': heur,
               'ALL tabular Q (TabQ in every track)': tab,
               'Combined winners (frozen)': win,
               'Oracle selection + fixed (privileged upper bound)': {**frozen, 'T1': 'Oracle (privileged upper bound)'}}
    for t in TRACKS:
        if win[t] != frozen[t]: methods[f'Winner {t} only ({win[t]})'] = {**frozen, t: win[t]}
    log(f'== COMBO: winners {win}; {len(methods)} methods x {len(cells)} cells x {len(seeds)} seeds (untouched seeds {seeds})')
    jobs = []
    for name, choice in methods.items():
        for (s, d) in cells:
            hs = {hook[t]: spec_for(t, choice[t], s, d) for t in TRACKS}
            for sd in seeds: jobs.append(('COMBO', s, d, name, -1, None, sd, 'test', SEL_ENV, hs))
    res, errs = _pmap(pool, safe_eval, jobs, 'COMBO held-out', log)
    test = pd.DataFrame(res); test['role'] = 'combination'
    test.to_csv(os.path.join(out, 'algo_COMBO_heldout_per_seed.csv'), index=False)
    base = 'Frozen baseline (Random-k, 10%, send, sync)'
    pt = A.paired_table(test, base); pt.to_csv(os.path.join(out, 'algo_COMBO_paired_vs_baseline.csv'), index=False)
    rel = A.pareto(A.cell_relative(test, base, 'final_test_accuracy')); rel.to_csv(os.path.join(out, 'algo_COMBO_relative.csv'), index=False)
    # interaction: combined effect minus the sum of single-winner effects (paired per seed, equal weight per cell)
    rows = []
    singles = [m for m in methods if m.startswith('Winner ')]
    if singles:
        b = test[test.method == base].set_index(['scenario', 'dataset', 'seed'])
        c = test[test.method == 'Combined winners (frozen)'].set_index(['scenario', 'dataset', 'seed'])
        for metric, f in (('final_test_accuracy', lambda x, y: 100 * (x - y)), ('total_bits', lambda x, y: 100 * (x / y - 1)),
                          ('cloud_facing_bits', lambda x, y: 100 * (x / y - 1))):
            comb = f(c[metric], b[metric]); add = sum(f(test[test.method == m].set_index(['scenario', 'dataset', 'seed'])[metric], b[metric]) for m in singles)
            inter = (comb - add).groupby(level='seed').mean()
            rows.append({'metric': metric, 'combined_effect_mean': float(comb.groupby(level='seed').mean().mean()),
                         'sum_of_single_effects_mean': float(add.groupby(level='seed').mean().mean()), **{f'interaction_{k}': v for k, v in A.paired_stats(inter.values, np.zeros(len(inter))).items()}})
    pd.DataFrame(rows).to_csv(os.path.join(out, 'algo_COMBO_interactions.csv'), index=False)
    summ = test.groupby(['scenario', 'dataset', 'method']).agg(n=('seed', 'count'), test_acc_mean=('final_test_accuracy', 'mean'),
        test_acc_std=('final_test_accuracy', 'std'), total_Mbit=('total_bits', lambda x: x.mean() / 1e6), cloud_Mbit=('cloud_facing_bits', lambda x: x.mean() / 1e6),
        client_misses=('client_misses', 'mean'), edge_misses=('edge_misses', 'mean'), delivered_rate=('mean_delivered_rate', 'mean'),
        jain_delivered=('jain_delivered', 'mean'), mean_fraction=('mean_fraction', 'mean'), skipped_per_round=('skipped_per_round', 'mean'),
        held_per_round=('held_per_round', 'mean'), selected_per_round=('selected_per_round', 'mean')).reset_index()
    summ.to_csv(os.path.join(out, 'algo_COMBO_summary.csv'), index=False)
    json.dump({'winners': wins, 'methods': methods, 'seeds': seeds, 'env': SEL_ENV, 'fine_tuned_combination': 'not run'},
              open(os.path.join(out, 'algo_COMBO_manifest.json'), 'w'), indent=1, default=str)
    return wins

def _find(roots, name):
    for r in roots:
        for dp, _, fs in os.walk(r):
            if name in fs: return os.path.join(dp, name)
    return None

def quick_reproduction(out, log):
    """Full-length (40-round) runs of the deterministic existing policies on two (cell, seed) pairs, compared with the
    existing per-seed results. Only meaningful on the real Kaggle data."""
    ref = pd.read_csv(os.path.join(os.path.dirname(__file__), 'reference', 'existing_deterministic_per_seed.csv'))
    rows = []
    for track, m in (('T2', 'HAFI-FL TopK fixed 10% (baseline)'), ('T2', 'Fit deadline'), ('T3', 'Skip if late'), ('T4', 'Periodic tau=2')):
        for scen, d, seed in (('Nominal', 'MNIST', 201), ('Tight', 'Fashion-MNIST', 203)):
            r = job_eval((track, scen, d, m, -1, None, seed, 'test', None, None))
            o = ref[(ref.method == EXISTING_NAME[m]) & (ref.scenario == scen) & (ref.dataset == d) & (ref.seed == seed)].iloc[0]
            ok = abs(r['final_test_accuracy'] - o.final_accuracy) < 1e-9 and r['total_bits'] == o.total_bits and r['cloud_facing_bits'] == o.cloud_facing_bits
            rows.append({'track': track, 'method': m, 'scenario': scen, 'dataset': d, 'seed': seed, 'acc_new': r['final_test_accuracy'],
                         'acc_old': o.final_accuracy, 'bits_new': r['total_bits'], 'bits_old': o.total_bits, 'match': bool(ok)})
            log(f'  reproduction {m} {scen}/{d}/{seed}: acc {r["final_test_accuracy"]:.4f} vs {o.final_accuracy:.4f}, bits {r["total_bits"]:.0f} vs {o.total_bits:.0f} -> {"MATCH" if ok else "DIFFERENT"}')
    pd.DataFrame(rows).to_csv(os.path.join(out, 'algo_quick_reproduction_check.csv'), index=False)
    return rows

# ------------------------------------------------------------------------------------------------------- main
def main(track='T2', mode='full', out='hafi_fl_results', synthetic=False, workers=None, policy_roots=None, rounds=None):
    smoke = mode == 'smoke'; rounds = rounds or (6 if smoke else None)
    os.makedirs(out, exist_ok=True); logf = open(os.path.join(out, f'algo_{track}_log.txt'), 'a')
    def log(msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'; print(line, flush=True); logf.write(line + '\n'); logf.flush()
    t0 = time.time(); _init_worker(synthetic, rounds)
    log(f'track={track} mode={mode} rounds={rounds or S.CFG["rounds"]} cpus={os.cpu_count()} data={_SRC}')
    if any(v == 'synthetic' for v in _SRC.values()): log('WARNING: synthetic data - results are for plumbing checks only, not findings')
    workers = workers or max(1, (os.cpu_count() or 1))
    # spawn, not fork: forking a Jupyter kernel whose BLAS threads are already running can deadlock the workers
    ctx = mp.get_context('spawn')
    pool = ctx.Pool(workers, initializer=_init_worker, initargs=(synthetic, rounds)) if workers > 1 else None
    try:
        if track == 'REPRO': os.environ['HAFI_ROUNDS'] = ''; res = quick_reproduction(out, log)
        elif track == 'COMBO': res = run_combination(out, pool, policy_roots or [out], smoke, log)
        else: res = run_track(track, out, pool, smoke, log)
    finally:
        if pool is not None: pool.close(); pool.join()
    manifest = {'track': track, 'mode': mode, 'rounds': rounds or S.CFG['rounds'], 'data_source': _SRC, 'train_seeds': TRAIN_SEEDS,
                'train_episodes': TRAIN_EPISODES if not smoke else 2, 'val_seeds': VAL_SEEDS, 'test_seeds': TEST_SEEDS, 'combo_seeds': COMBO_SEEDS,
                'scenarios': E.RLC_SCENARIOS, 'datasets': DATASETS, 'tracks': TRACKS, 'frozen_settings': FROZEN, 'grid': GRID, 'gamma': GAMMA,
                'epsilon_schedule': P.RLC_EPS, 'learner_seed': LEARNER_SEED, 'base_cfg': S.CFG, 'lr_map': S.selected_lr_map,
                'reward': {'lambda': E.RLC_LAMBDA, 'miss_penalty': E.RLC_MISS_PENALTY, 'com_skip_cost': E.RLC_COM_SKIP_COST,
                           'loss_scale': E.RLC_LOSS_SCALE, 'sel_loo_clip': E.SEL_LOO_CLIP}, 'csi_noise_sigma': E.RLC_CSI_NOISE,
                'workers': workers, 'wall_time_s': time.time() - t0, 'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
                'result': res}
    json.dump(manifest, open(os.path.join(out, f'algo_{track}_manifest.json'), 'w'), indent=1, default=str)
    log(f'done in {(time.time() - t0) / 60:.1f} min'); logf.close()
    return res

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', default='T2', choices=['T1', 'T2', 'T3', 'T4', 'COMBO', 'REPRO'])
    ap.add_argument('--mode', default='full', choices=['full', 'smoke'])
    ap.add_argument('--out', default='hafi_fl_results'); ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--workers', type=int, default=None); ap.add_argument('--rounds', type=int, default=None)
    ap.add_argument('--policies', nargs='*', default=None)
    a = ap.parse_args()
    main(a.track, a.mode, a.out, a.synthetic, a.workers, a.policies, a.rounds)
