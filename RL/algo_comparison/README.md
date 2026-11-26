# RL algorithms for HAFI-FL control: DQN · DDQN · PPO · MAPPO

This folder compares four deep RL algorithms on the four decisions that the earlier tabular agents in `RL/` make. It
then trains one model where all four decisions are learned together, saves it, and includes a live demo you can run in
your browser.

| Part | Decision, every round | Earlier study in this repo |
|---|---|---|
| **client_selection** | each edge picks which 3 of its available clients train | `RL/client_selection/` |
| **compression** | each edge picks the Top-K level (2 / 5 / 10 / 25 / 100%) | `RL/communication/compression/` |
| **adaptive_comm** | each client sends its update now, or skips | `RL/communication/adaptive_comm/` |
| **scheduling** | each edge syncs with the cloud now, or holds (max 4 in a row) | `RL/communication/scheduling/` |

## Results at a glance

Held-out seeds that were never used for training or choosing. Full tables, confidence intervals and caveats are in
**[RESULTS.md](RESULTS.md)**.

| | Best RL algorithm | Effect vs the baseline |
|---|---|---|
| **client_selection** | MAPPO | +1.5 pp accuracy (not significant); the simple FedCS rule did better (+2.8 pp); all gain on the Tight network |
| **compression** | MAPPO / PPO (DQN saves most) | **−51…−60% total traffic with +0.7…+1.2 pp accuracy**: the clearest RL win |
| **adaptive_comm** (send/skip) | DDQN | −1.5% traffic, +0.4 pp; little to gain (only the Tight network) |
| **scheduling** (sync/hold) | DDQN | **−8.7% cloud traffic**, no accuracy loss; fixed rules lose 6–9 pp |
| **Final joint model** (bandit + MAPPO + DDQN + DDQN) | all four together | **−80% total traffic, −79% cloud traffic, +2.7 pp accuracy**; +13.7 / +5.2 pp and no missed deadlines on the Tight network; worst cell −1.3 pp |

Main findings:
- The DQN family learns fastest with a small training budget.
- PPO/MAPPO excel only at compression.
- In the joint model, compression does almost all of the work, and client selection helps only in combination with it.
- Training the four parts together did not beat training them one at a time (validation picked the checkpoint taken
  before joint training).

## Where things are

```
RL/algo_comparison/
├── README.md               this file: what was done and where everything is
├── RESULTS.md              all results, tables and conclusions
├── hafi_rl/                the code (one Python package)
│   ├── sim_base.py         FL simulator, copied unchanged from the notebooks (data, clients, model, network, run_fl)
│   ├── selectors.py        client-selection baselines, copied unchanged (Random, FedCS, Oort, LinUCB, Thompson, Oracle…)
│   ├── env.py              HAFI-FL TopK environment with the four decision hooks + accounting + per-round trace
│   ├── policies.py         fixed rules, heuristics and the original tabular Q-agent (copied), shared observation features
│   ├── learners.py         DQN, DDQN, PPO, MAPPO, contextual bandit (NumPy, no deep-learning library)
│   ├── analysis.py         paired statistics, Holm correction, winner rule, Pareto front
│   ├── experiment.py       v1 study: one part at a time (train → validate → choose → held-out test)
│   ├── final.py            final run: all four parts trained together, saved as a model
│   ├── context.py          scenario context used by the final model
│   ├── model_io.py         save / load the final model as .npz weights + model_card.json
│   └── reference/          earlier per-seed results, used for the reproduction check
├── tests/                  67 pytest tests (run: python -m pytest tests -q)
├── kaggle/                 the notebooks exactly as they ran on Kaggle, with their downloaded results
│   ├── smoke/              plumbing check + exact reproduction of the earlier results (8/8 match)
│   ├── client_selection/   v1 run for client_selection   (Kaggle: saranjpalani/hafi-fl-rl-algos-t1)
│   ├── compression/        v1 run for compression        (Kaggle: saranjpalani/hafi-fl-rl-algos-t2)
│   ├── adaptive_comm/      v1 run for send/skip          (Kaggle: saranjpalani/hafi-fl-rl-algos-t3)
│   ├── scheduling/         v1 run for sync/hold          (Kaggle: saranjpalani/hafi-fl-rl-algos-t4)
│   └── final_joint/        final joint model             (Kaggle: saranjpalani/hafi-fl-rl-final-joint)
├── demo/                   live demo web app (server.py + index.html); data/ is git-ignored
├── load_model.py           load the saved final model and run one episode next to the baseline
└── build_kaggle.py         regenerates kaggle/*/ notebooks from hafi_rl/ (only needed before a new run)
```

Each `kaggle/<part>/results/` folder holds:
- the per-seed results for validation and held-out seeds;
- the summary, paired-comparison and head-to-head tables (with Holm-adjusted p values);
- the validation choice (`*_winner.json`) and compute statistics;
- training curves, the reproduction check, the run manifest and a Pareto plot;
- **every trained model** (`policies/`).

The internal ids `T1`–`T4` in file names and Kaggle notebook names are client_selection, compression, adaptive_comm
and scheduling, in that order.

## Live demo

```bash
python RL/algo_comparison/demo/server.py      # then open http://localhost:8765
```

Pick a network (Nominal / Moderate / Tight), a dataset and two set-ups. Under "Customise" you can also choose the
number of clients, edges, picks per edge, rounds and the seed. For each of the four parts a set-up uses the
Baseline, DQN, DDQN, PPO or MAPPO (the saved v1 models) or the final joint model. Presets: Baseline, Best RL per
decision, one algorithm everywhere, and the Joint model. Both set-ups run on the same seed and play back side by
side, showing which clients are picked, skip or miss the deadline, each edge's compression level and sync/hold
state, and the accuracy and data curves. It uses only the Python standard library plus the project's numpy, pandas
and scikit-learn.

**Data:** put the Kaggle datasets in `demo/data/<kaggle-slug>/`. That folder is git-ignored.

```bash
kaggle datasets download -d hojjatk/mnist-dataset -p RL/algo_comparison/demo/data/hojjatk/mnist-dataset --unzip
kaggle datasets download -d zalando-research/fashionmnist -p RL/algo_comparison/demo/data/zalando-research/fashionmnist --unzip
```

Without them the demo uses synthetic data, labelled in the page, where accuracy is not meaningful. The "Joint model"
options load the saved model from `kaggle/final_joint/results/final_model/`.

## What was done

### v1: one part at a time

In each part only that decision is learned. The other three stay at the plain HAFI-FL TopK values from the existing
code: all available clients, Top-K 10%, always send, always sync. This is **not** a 4^4 sweep.

- **Environments:** compression, adaptive_comm and scheduling use the existing RL-communication set-up unchanged
  (20 clients, 4 edges, 40 rounds). client_selection uses the earlier client-selection study's set-up (40 clients,
  k = 3 per edge, persistent links), because with 20 clients an edge has almost no choice. Every part covers 3
  networks (Nominal 1000 ms, Moderate 350 ms, Tight 250 ms deadline) × 2 datasets (MNIST, Fashion-MNIST) = 6 cells.
- **Algorithms:** DQN, DDQN, PPO (independent critic) and MAPPO (centralised critic, used only in training). They are
  compared with the tabular Q-agent (γ = 0.9 and γ = 0), all the existing heuristics and baselines, and, for
  selection, an Oracle that is marked as a privileged upper bound.
- **Same information and actions:** within a part, every learner gets the same observation variables. The tabular
  agent discretises them. Actions are per client or per edge with one shared network, and limits are enforced
  (exactly k per edge, hold masked after 4 holds, only the supported compression levels).
- **Rewards:** unchanged from the existing agents. They use the clients' validation data only.
- **Seeds:** training 101–108 (two passes = 16 episodes for every learner), validation 151–155, held-out 201–210.
  **Training and validation never see the test set:** a placeholder replaces it, and a test checks this.
- **Choosing:** two configurations per learner. A configuration and the part's winner are chosen on validation only,
  weighting each (network, dataset) cell equally. Policies within 1.0 pp of the baseline are eligible, and the lowest
  total communication wins. Ties and Pareto trade-offs are reported.
- **Statistics:** paired per-seed differences, 95% CIs, t-test and Wilcoxon p values, Holm correction.

### Final joint model: all four parts trained together

Based on v1: client_selection = **contextual bandit** (Thompson sampling, top-3), compression = **MAPPO**,
adaptive_comm = **DDQN**, scheduling = **DDQN**.

- Trained in the 40-client set-up with all four decisions active, as one model for all 6 cells (each observation
  carries a 4-number description of the network).
- Training: 48 warm-up episodes per part with the others frozen, then 192 joint episodes with all four learning at 0.3×
  learning rate, on fresh seeds 601–664. Four configurations, with checkpoints every 64 joint episodes.
- The configuration and checkpoint are chosen on validation (151–155). Held-out testing uses untouched seeds 701–710,
  against the frozen baseline, all heuristics, the oracle and ablations (each part switched off, each part alone).
- Saved to `kaggle/final_joint/results/final_model/`: one `.npz` per part, `model_card.json` and all checkpoints.
  Load it with `load_model.py` or `hafi_rl.model_io.load_model`.
- **Outcome:** validation chose configuration 1 at checkpoint 0 (end of warm-up). On held-out seeds it gives −80%
  total traffic and +2.7 pp accuracy against the frozen baseline. Ablations show compression carries the saving; see
  RESULTS.md.

### Known limits
- Floating-point noise: communication reproduces the earlier results exactly. Accuracy reproduces exactly only with
  the original BLAS threading; otherwise it moves by about 0.5 pp on average. See RESULTS.md.
- 16 training episodes per learner in v1 is small for PPO/MAPPO; in two parts they never left the default action.
- Not measured: energy, real hardware latency, runs longer than 40 rounds.

## Reproduce

```bash
cd RL/algo_comparison
python -m pytest tests -q                                                   # ~1.5 min, synthetic data
python -m hafi_rl.experiment --track T3 --mode smoke --synthetic --out /tmp/s # quick local plumbing check
python -m hafi_rl.final --mode smoke --synthetic --out /tmp/f                 # final pipeline, quick
cd ../.. && bash run_on_kaggle.sh RL/algo_comparison/kaggle/compression       # rerun a part on Kaggle
bash run_on_kaggle.sh RL/algo_comparison/kaggle/final_joint                   # rerun the final joint model
```
