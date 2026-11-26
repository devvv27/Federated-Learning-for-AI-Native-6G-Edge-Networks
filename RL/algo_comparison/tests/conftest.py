import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from hafi_rl import sim_base as S


@pytest.fixture(scope='session')
def data():
    """Small deterministic synthetic MNIST-shaped data (784 features, 10 classes). Plumbing only."""
    return S.make_local_dataset('MNIST', 3000, 400, 42)


@pytest.fixture(scope='session')
def run(data):
    from hafi_rl import env as E
    Xtr, ytr, Xte, yte = data
    def _run(seed=11, rounds=4, cfg=None, **hooks):
        return E.run_hafi_comm('MNIST', Xtr, ytr, Xte, yte, seed, cfg_overrides=cfg or {}, rounds=rounds, **hooks)
    return _run
