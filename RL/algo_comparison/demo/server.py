"""Live demo: run HAFI-FL with any mix of saved RL models and rules, side by side, in the browser.

    python RL/algo_comparison/demo/server.py            then open http://localhost:8765

No extra packages (Python standard library + numpy/pandas/scikit-learn already used by the project).
Data: real MNIST / Fashion-MNIST if found (Kaggle input folders, or RL/algo_comparison/demo/data/<kaggle-slug>/),
otherwise deterministic synthetic data (labelled as such in the UI: accuracy is then not meaningful).
"""
import glob, json, os, pickle, sys, threading, time, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import numpy as np
from hafi_rl import sim_base as S, env as E, experiment as X, model_io
from hafi_rl.context import scen_ctx

PARTS = {'client_selection': ('T1', 'sel', 'client_selection'), 'compression': ('T2', 'ac', 'compression'),
         'adaptive_comm': ('T3', 'com', 'adaptive_comm'), 'scheduling': ('T4', 'sch', 'scheduling')}
LEARNERS = ['DQN', 'DDQN', 'PPO', 'MAPPO', 'TabQ', 'TabQ-g0']
JOINT_ALGO = {'client_selection': 'bandit', 'compression': 'MAPPO', 'adaptive_comm': 'DDQN', 'scheduling': 'DDQN'}


def _final_model_dir():
    for c in glob.glob(os.path.join(ROOT, 'kaggle', '**', 'final_model', 'model_card.json'), recursive=True) + \
             glob.glob(os.path.join(HERE, 'final_model', 'model_card.json')):
        return os.path.dirname(c)
    return None


def build_catalog():
    cat = {}
    for part, (t, hook, folder) in PARTS.items():
        opts = [{'id': f'rule:{m}', 'label': m, 'kind': 'rule' if role not in ('oracle', 'reference') else role}
                for m, (_, role, _) in X.fixed_methods(t).items()]
        res = os.path.join(ROOT, 'kaggle', folder, 'results'); wf = os.path.join(res, f'algo_{t}_winner.json')
        if os.path.exists(wf):
            chosen = json.load(open(wf))['chosen_configs']
            for m in LEARNERS:
                if m in chosen and glob.glob(os.path.join(res, 'policies', t, f'*__{m}__c{chosen[m]}.pkl')):
                    opts.append({'id': f'v1:{m}', 'label': f'{m} (v1, trained for this part)', 'kind': 'v1', 'config': chosen[m]})
        if _final_model_dir(): opts.append({'id': 'joint', 'label': f'{JOINT_ALGO[part]} (final joint model)', 'kind': 'joint'})
        cat[part] = opts
    presets = {'Baseline (plain HAFI-FL TopK)': {p: f'rule:{n}' for p, n in (('client_selection', 'Random-k (baseline)'), ('compression', 'HAFI-FL TopK fixed 10% (baseline)'),
                                                                               ('adaptive_comm', 'Always send (baseline)'), ('scheduling', 'Always sync (baseline)'))},
               'All heuristics': {'client_selection': 'rule:FedCS', 'compression': 'rule:Fit deadline <=10%', 'adaptive_comm': 'rule:Skip if late', 'scheduling': 'rule:Periodic tau=2'},
               'All tabular Q (original style)': {p: 'v1:TabQ' for p in PARTS},
               'v1 winners combined': {'client_selection': 'v1:MAPPO', 'compression': 'v1:DQN', 'adaptive_comm': 'rule:Skip if late', 'scheduling': 'v1:DDQN'},
               'v1 safest picks (MAPPO, MAPPO, DDQN, DDQN)': {'client_selection': 'v1:MAPPO', 'compression': 'v1:MAPPO', 'adaptive_comm': 'v1:DDQN', 'scheduling': 'v1:DDQN'},
               'Oracle selection (cheats, upper bound)': {'client_selection': 'rule:Oracle (privileged upper bound)', 'compression': 'rule:HAFI-FL TopK fixed 10% (baseline)',
                                                          'adaptive_comm': 'rule:Always send (baseline)', 'scheduling': 'rule:Always sync (baseline)'}}
    if _final_model_dir(): presets = {'Final joint model (all four learned together)': {p: 'joint' for p in PARTS}, **presets}
    ids = {p: {o['id'] for o in cat[p]} for p in cat}
    presets = {k: v for k, v in presets.items() if all(v[p] in ids[p] for p in PARTS)}
    return {'parts': cat, 'presets': presets, 'scenarios': list(E.RLC_SCENARIOS), 'datasets': list(E.RLC_DATASETS), 'data': DATA_SOURCE}


def _harder_synthetic(name, seed):
    """Synthetic 784-feature, 10-class data with close class centres, so accuracy climbs over the rounds
    (about 0.9 for 'MNIST', 0.8 for 'Fashion-MNIST' with the baseline) instead of saturating at 100%."""
    sep = 0.045 if name == 'MNIST' else 0.035
    rng = np.random.default_rng(seed); C = rng.normal(0, 1, (10, 784)).astype(np.float32) * sep
    def sample(m):
        y = np.arange(m) % 10; rng.shuffle(y)
        return C[y] + rng.normal(0, 0.35, (m, 784)).astype(np.float32), y.astype(np.int64)
    Xtr, ytr = sample(15000); Xte, yte = sample(3000)
    return Xtr, ytr, Xte, yte


def load_data():
    S.DATA_ROOT_CANDIDATES[:0] = [os.path.join(HERE, 'data')]
    data, src = {}, {}
    for i, d in enumerate(E.RLC_DATASETS):
        try:
            dd, ss = S.load_datasets([d], allow_synthetic=False); data.update(dd); src[d] = 'real'
        except FileNotFoundError:
            data[d] = _harder_synthetic(d, 42 + i); src[d] = 'synthetic'
    return data, src


def make_policy(part, choice, scen, dataset, seed):
    t, hook, folder = PARTS[part]
    if choice.startswith('rule:'):
        return X.fixed_methods(t)[choice[5:]][0](seed)
    if choice.startswith('v1:'):
        m = choice[3:]; res = os.path.join(ROOT, 'kaggle', folder, 'results')
        ci = json.load(open(os.path.join(res, f'algo_{t}_winner.json')))['chosen_configs'][m]
        p = pickle.load(open(os.path.join(res, 'policies', t, f'{scen}__{dataset}__{m}__c{ci}.pkl'), 'rb'))
        p.learning = False; p.eps = 0.0; return p
    if choice == 'joint':
        parts, _ = model_io.load_model(_final_model_dir()); p = parts[part]; p.ctx = scen_ctx(scen); return p
    raise ValueError(choice)


def run_setup(setup, scen, dataset, seed, clients, edges, k, rounds):
    hooks = {}
    for part, choice in setup.items():
        pol = make_policy(part, choice, scen, dataset, seed)
        if pol is not None: hooks[PARTS[part][1]] = pol
    cfg = {**E.RLC_SCENARIOS[scen], 'num_clients': clients, 'edge_clusters': edges, 'selector_k': k, 'link_model': 'persistent'}
    tr = []; t0 = time.time()
    Xtr, ytr, Xte, yte = DATA[dataset]
    E.run_hafi_comm(dataset, Xtr, ytr, Xte, yte, seed, cfg_overrides=cfg, rounds=rounds, trace=tr, **hooks)
    return {'trace': tr, 'seconds': round(time.time() - t0, 1)}


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype='application/json'):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path in ('/', '/index.html'): return self._send(200, open(os.path.join(HERE, 'index.html'), 'rb').read(), 'text/html; charset=utf-8')
        if self.path == '/api/catalog': return self._send(200, json.dumps(build_catalog()))
        self._send(404, '{}')
    def do_POST(self):
        if self.path != '/api/run': return self._send(404, '{}')
        try:
            q = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            clients = int(np.clip(q['clients'], 8, 200)); edges = int(np.clip(q['edges'], 1, 10)); k = int(np.clip(q['k'], 1, 10))
            rounds = int(np.clip(q['rounds'], 5, 80)); seed = int(q['seed']); scen = q['scenario']; ds = q['dataset']
            if clients < 2 * edges: raise ValueError('need at least 2 clients per edge')
            out = {'A': run_setup(q['A'], scen, ds, seed, clients, edges, k, rounds), 'B': run_setup(q['B'], scen, ds, seed, clients, edges, k, rounds),
                   'data': DATA_SOURCE[ds]}
            self._send(200, json.dumps(out))
        except Exception as e:
            traceback.print_exc(); self._send(400, json.dumps({'error': f'{type(e).__name__}: {e}'}))


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8765))
    print('loading data ...', flush=True)
    DATA, DATA_SOURCE = load_data()
    print(f'data: {DATA_SOURCE}; final joint model: {_final_model_dir() or "not available yet"}', flush=True)
    print(f'open http://localhost:{port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
