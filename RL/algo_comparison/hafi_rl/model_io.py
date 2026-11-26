"""Save / load a trained joint model as plain NumPy arrays (.npz) + model_card.json.

Each part is stored as <part>.npz holding only arrays (network weights, or the bandit's posterior) and the metadata
needed to rebuild it (algorithm, kind, action list). Loading does not unpickle anything.

    from hafi_rl.model_io import load_model
    model = load_model('final_model')        # {'client_selection': LinTSSelect, 'compression': PPOAgent, ...}
"""
import json, os
import numpy as np

from . import learners as L, policies as P, experiment as X

KIND = {'client_selection': 'SEL', 'compression': 'AC', 'adaptive_comm': 'COM', 'scheduling': 'SCH'}


def _mlp_arrays(prefix, net):
    out = {}
    for i, (w, b) in enumerate(zip(net.W, net.b)): out[f'{prefix}_W{i}'] = w; out[f'{prefix}_b{i}'] = b
    return out


def _mlp_load(net, arrs, prefix):
    i = 0; W = []; B = []
    while f'{prefix}_W{i}' in arrs: W.append(np.array(arrs[f'{prefix}_W{i}'])); B.append(np.array(arrs[f'{prefix}_b{i}'])); i += 1
    net.W = W; net.b = B


def to_arrays(agent):
    if isinstance(agent, L.LinTSSelect):
        return {'algo': 'bandit', 'A': agent.A, 'b': agent.b, 'mu': agent.mu, 'v': np.array(agent.v)}
    if isinstance(agent, L.DQNAgent):
        return {'algo': 'ddqn' if agent.double else 'dqn', **_mlp_arrays('q', agent.net), 'gamma': np.array(agent.gamma)}
    if isinstance(agent, L.PPOAgent):
        return {'algo': 'mappo' if agent.central else 'ppo', **_mlp_arrays('pi', agent.pi), **_mlp_arrays('vf', agent.vf), 'gamma': np.array(agent.gamma)}
    raise TypeError(type(agent))


def export_model(parts, card, out_dir):
    os.makedirs(out_dir, exist_ok=True); files = {}
    for p, agent in parts.items():
        arrs = to_arrays(agent); algo = arrs.pop('algo')
        np.savez(os.path.join(out_dir, f'{p}.npz'), **arrs); files[p] = {'file': f'{p}.npz', 'algo': algo, 'kind': KIND[p]}
    card = {**card, 'files': files, 'format': 'numpy .npz (no pickle); rebuild with hafi_rl.model_io.load_model'}
    json.dump(card, open(os.path.join(out_dir, 'model_card.json'), 'w'), indent=1, default=str)
    return card


def load_model(model_dir):
    card = json.load(open(os.path.join(model_dir, 'model_card.json'))); parts = {}
    for p, f in card['files'].items():
        arrs = dict(np.load(os.path.join(model_dir, f['file'])))
        if f['algo'] == 'bandit':
            a = L.LinTSSelect(v=float(arrs['v'])); a.A, a.b, a.mu = arrs['A'], arrs['b'], arrs['mu']
        else:
            tier, actions, default, feat, mask = P.TRACK_SPECS[f['kind']]
            dim = arrs['q_W0' if f['algo'] in ('dqn', 'ddqn') else 'pi_W0'].shape[0]
            if f['algo'] in ('dqn', 'ddqn'):
                a = L.DQNAgent(actions, feat, mask, dim, double=f['algo'] == 'ddqn'); _mlp_load(a.net, arrs, 'q'); a.tgt.copy_from(a.net)
            else:
                a = L.PPOAgent(actions, feat, mask, dim, central=f['algo'] == 'mappo'); _mlp_load(a.pi, arrs, 'pi'); _mlp_load(a.vf, arrs, 'vf')
        a.learning = False; a.eps = 0.0; parts[p] = a
    return parts, card
