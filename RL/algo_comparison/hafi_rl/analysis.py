"""Paired statistics, Holm correction, validation-only selection rules and Pareto fronts."""
import math
import numpy as np
import pandas as pd
from scipy import stats as st

WINNER_MARGIN_PP = 1.0      # eligible if validation accuracy is within 1.0 pp of the track baseline
COMM_TIE_REL = 0.01         # two eligible policies whose relative communication differs by <= 1 % are a tie


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


def paired_stats(a, b):
    """Mean of a-b, 95% t-interval half-width, paired t-test p and Wilcoxon signed-rank p (NaN if undefined)."""
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    if n == 0: return dict(n=0, mean=np.nan, ci_lo=np.nan, ci_hi=np.nan, p_t=np.nan, p_wilcoxon=np.nan)
    mean = float(d.mean())
    if n < 2 or np.allclose(d, d[0]):
        p = 1.0 if np.allclose(d, 0) else 0.0
        return dict(n=n, mean=mean, ci_lo=mean, ci_hi=mean, p_t=p, p_wilcoxon=p)
    hw = float(st.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n))
    p_t = float(st.ttest_1samp(d, 0.0).pvalue)
    try: p_w = float(st.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError: p_w = np.nan
    return dict(n=n, mean=mean, ci_lo=mean - hw, ci_hi=mean + hw, p_t=p_t, p_wilcoxon=p_w)


def paired_table(per_seed, baseline, value_cols=('final_test_accuracy',), cell_keys=('scenario', 'dataset')):
    """Per-cell and equal-weight aggregate paired comparisons of every method against `baseline`.
    Accuracy in percentage points; communication as % change of the per-seed ratio method/baseline.
    Holm is applied across all methods within each (level, metric) family."""
    rows = []
    base = per_seed[per_seed.method == baseline]
    for method in sorted(set(per_seed.method) - {baseline}):
        m = per_seed[per_seed.method == method]
        j = m.merge(base, on=list(cell_keys) + ['seed'], suffixes=('', '_b'))
        if j.empty: continue
        metrics = {}
        for c in value_cols: metrics[c] = (100 * j[c], 100 * j[c + '_b'], 'pp')
        for c in ('total_bits', 'cloud_facing_bits', 'client_uplink_bits'):
            ratio = 100 * (j[c] / j[c + '_b'].where(j[c + '_b'] > 0) - 1)
            metrics[c] = (ratio.fillna(0.0), np.zeros(len(j)), 'pct')
        for c in ('client_misses', 'edge_misses', 'mean_delivered_rate', 'jain_delivered'):
            if c in j: metrics[c] = (j[c], j[c + '_b'], 'abs')
        for name, (a, b, unit) in metrics.items():
            for cell, g in j.assign(_a=np.asarray(a), _b=np.asarray(b)).groupby(list(cell_keys)):
                rows.append(dict(level='cell', **dict(zip(cell_keys, cell)), method=method, versus=baseline, metric=name, unit=unit,
                                 **paired_stats(g._a, g._b)))
            agg = j.assign(_d=np.asarray(a) - np.asarray(b)).groupby('seed')._d.mean()   # equal weight per cell
            rows.append(dict(level='aggregate', **{k: 'ALL' for k in cell_keys}, method=method, versus=baseline, metric=name, unit=unit,
                             **paired_stats(agg.values, np.zeros(len(agg)))))
    out = pd.DataFrame(rows)
    if out.empty: return out
    out['p_holm'] = np.nan
    for (lvl, metric), idx in out.groupby(['level', 'metric']).groups.items():
        out.loc[idx, 'p_holm'] = holm(out.loc[idx, 'p_t'].fillna(1.0).values)
    return out


def cell_relative(per_seed, baseline, acc_col, cell_keys=('scenario', 'dataset')):
    """Per method: accuracy delta (pp) and communication ratio vs baseline, averaged with equal weight per cell."""
    g = per_seed.groupby(['method'] + list(cell_keys)).agg(acc=(acc_col, 'mean'), bits=('total_bits', 'mean'),
                                                            cloud=('cloud_facing_bits', 'mean')).reset_index()
    b = g[g.method == baseline].drop(columns='method')
    j = g.merge(b, on=list(cell_keys), suffixes=('', '_b'))
    j['acc_delta_pp'] = 100 * (j.acc - j.acc_b); j['comm_ratio'] = j.bits / j.bits_b; j['cloud_ratio'] = j.cloud / j.cloud_b
    return j.groupby('method').agg(acc_delta_pp=('acc_delta_pp', 'mean'), comm_ratio=('comm_ratio', 'mean'),
                                   cloud_ratio=('cloud_ratio', 'mean'), worst_cell_acc_delta_pp=('acc_delta_pp', 'min'),
                                   n_cells=('acc_delta_pp', 'count')).reset_index()


def choose(rel, eligible_methods, margin_pp=WINNER_MARGIN_PP, tie_rel=COMM_TIE_REL):
    """Validation-only rule: among eligible policies with acc_delta >= -margin, the lowest total communication wins.
    Returns (winner, ties, table). Ties (comm within tie_rel of the winner) are reported; the tie-break is the higher
    validation accuracy. If nothing qualifies, winner is None."""
    t = rel[rel.method.isin(eligible_methods)].copy()
    t['within_margin'] = t.acc_delta_pp >= -margin_pp
    q = t[t.within_margin].sort_values(['comm_ratio', 'acc_delta_pp'], ascending=[True, False])
    if q.empty: return None, [], t
    best = q.iloc[0]
    ties = q[(q.comm_ratio - best.comm_ratio).abs() <= tie_rel * best.comm_ratio]
    winner = ties.sort_values('acc_delta_pp', ascending=False).iloc[0].method
    return winner, [m for m in ties.method if m != winner], t


def pareto(rel):
    """Non-dominated set on (accuracy delta: higher better, comm ratio: lower better)."""
    t = rel.copy(); flags = []
    for _, r in t.iterrows():
        dom = ((t.acc_delta_pp >= r.acc_delta_pp) & (t.comm_ratio <= r.comm_ratio) &
               ((t.acc_delta_pp > r.acc_delta_pp) | (t.comm_ratio < r.comm_ratio))).any()
        flags.append(not dom)
    t['pareto_optimal'] = flags
    return t
