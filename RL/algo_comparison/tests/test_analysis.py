"""Statistics and the validation-only selection rule."""
import numpy as np
import pandas as pd
from hafi_rl import analysis as A, experiment as X


def test_holm_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(A.holm(p), [0.04, 0.09, 0.09, 0.20])


def test_paired_stats_basic():
    r = A.paired_stats([1, 2, 3, 4], [0, 0, 0, 0])
    assert r['n'] == 4 and abs(r['mean'] - 2.5) < 1e-12 and r['ci_lo'] < 2.5 < r['ci_hi'] and r['p_t'] < 0.05
    z = A.paired_stats([1, 1], [1, 1]); assert z['p_t'] == 1.0 and z['mean'] == 0.0


def _rel(rows): return pd.DataFrame(rows, columns=['method', 'acc_delta_pp', 'comm_ratio'])


def test_choose_rule_margin_and_lowest_comm():
    rel = _rel([('base', 0.0, 1.0), ('a', -0.9, 0.5), ('b', -1.1, 0.2), ('c', 0.5, 0.7)])
    w, ties, t = A.choose(rel, ['base', 'a', 'b', 'c'])
    assert w == 'a' and ties == []                       # b is cheaper but more than 1 pp worse


def test_choose_reports_ties_and_breaks_by_accuracy():
    rel = _rel([('base', 0.0, 1.0), ('a', -0.5, 0.500), ('b', 0.2, 0.503)])
    w, ties, _ = A.choose(rel, ['base', 'a', 'b'])
    assert w == 'b' and ties == ['a']


def test_choose_none_when_nothing_qualifies():
    w, ties, _ = A.choose(_rel([('a', -3.0, 0.5)]), ['a'])
    assert w is None


def test_oracle_and_reference_never_eligible():
    fm = X.fixed_methods('T1')
    assert not fm['Oracle (privileged upper bound)'][2] and not fm['All available (reference, no k limit)'][2]


def test_cell_relative_weights_cells_equally():
    df = pd.DataFrame([
        dict(method='base', scenario='s1', dataset='d', seed=1, acc=0.8, total_bits=100, cloud_facing_bits=10),
        dict(method='base', scenario='s2', dataset='d', seed=1, acc=0.5, total_bits=1000, cloud_facing_bits=10),
        dict(method='m', scenario='s1', dataset='d', seed=1, acc=0.8, total_bits=50, cloud_facing_bits=10),
        dict(method='m', scenario='s2', dataset='d', seed=1, acc=0.52, total_bits=1000, cloud_facing_bits=10)])
    r = A.cell_relative(df, 'base', 'acc').set_index('method')
    assert abs(r.loc['m', 'comm_ratio'] - 0.75) < 1e-12 and abs(r.loc['m', 'acc_delta_pp'] - 1.0) < 1e-9


def test_val_and_train_workers_never_see_test_set():
    X._DATA['MNIST'] = (np.zeros((5, 3)), np.arange(5), np.ones((7, 3)), np.arange(7))
    for split in ('train', 'val'):
        a = X._env_args('MNIST', split)
        assert a[2].shape[0] == 1 and np.array_equal(a[2], np.zeros((1, 3)))
    assert X._env_args('MNIST', 'test')[2].shape[0] == 7
    del X._DATA['MNIST']
