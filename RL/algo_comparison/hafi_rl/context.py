"""Scenario context for pooled policies (used by the final joint model).

A pooled policy is trained on all network scenarios at once, so every observation gets 4 numbers describing the
network configuration it runs in (known configuration, not a measured trace):
[deadline_ms / 1000, client bandwidth low / 20, client bandwidth high / 20, client max latency / 200].
"""
import pickle
import numpy as np
from . import env as E

CTX_DIM = 4


def scen_ctx(scen):
    c = E.RLC_SCENARIOS[scen]
    return np.array([c['deadline_ms'] / 1000.0, c['bandwidth_mbps'][0] / 20.0, c['bandwidth_mbps'][1] / 20.0, c['latency_ms'][1] / 200.0])


def with_ctx(blob, scen):
    """Return a pickled policy with the scenario context set."""
    p = pickle.loads(blob); p.ctx = scen_ctx(scen); return pickle.dumps(p)
