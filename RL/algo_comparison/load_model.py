"""Load the saved joint model and run one federated-learning episode with it, next to the frozen baseline.

    python RL/algo_comparison/load_model.py <model_dir> [--scenario Tight] [--dataset MNIST] [--seed 701] [--synthetic]

<model_dir> is the `final_model/` folder from the Kaggle output (model_card.json + one .npz per part).
Without --synthetic the real MNIST / Fashion-MNIST files must be under /kaggle/input (or DATA_ROOT_CANDIDATES).
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hafi_rl import sim_base as S, env as E, experiment as X
from hafi_rl.model_io import load_model
from hafi_rl.context import scen_ctx

HOOK = {'client_selection': 'sel', 'compression': 'ac', 'adaptive_comm': 'com', 'scheduling': 'sch'}


def run(model_dir, scenario='Tight', dataset='MNIST', seed=701, synthetic=False, rounds=None):
    parts, card = load_model(model_dir)
    data, _ = S.load_datasets([dataset], allow_synthetic=synthetic); Xtr, ytr, Xte, yte = data[dataset]
    cfg = {**E.RLC_SCENARIOS[scenario], **card['environment']}
    for a in parts.values(): a.ctx = scen_ctx(scenario)
    model = E.run_hafi_comm(dataset, Xtr, ytr, Xte, yte, seed, cfg_overrides=cfg, rounds=rounds, **{HOOK[p]: a for p, a in parts.items()})
    base = E.run_hafi_comm(dataset, Xtr, ytr, Xte, yte, seed, cfg_overrides=cfg, rounds=rounds, sel=X.fixed_methods('T1')['Random-k (baseline)'][0](seed))
    return model, base, card


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('model_dir'); ap.add_argument('--scenario', default='Tight')
    ap.add_argument('--dataset', default='MNIST'); ap.add_argument('--seed', type=int, default=701); ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--rounds', type=int, default=None)
    a = ap.parse_args()
    m, b, card = run(a.model_dir, a.scenario, a.dataset, a.seed, a.synthetic, a.rounds)
    print(f"{card['model']} | {a.scenario} / {a.dataset} / seed {a.seed}")
    for name, g in (('model', m), ('baseline', b)):
        print(f"  {name:8s} accuracy {g.primary_accuracy.iloc[-1]:.4f}  total {g.total_communication_bits.sum() / 8e6:.1f} MB  "
              f"cloud {g.cloud_facing_bits.sum() / 8e6:.2f} MB  mean fraction {g.mean_fraction.mean():.3f}  skipped/round {g.skipped_clients.mean():.2f}  "
              f"held/round {g.held_edges.mean():.2f}")
