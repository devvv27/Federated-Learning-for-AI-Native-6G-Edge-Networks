# DQN vs DDQN vs PPO vs MAPPO for HAFI-FL control

Branch `differentrlalgotest`. This study compares four deep RL algorithms on the decisions the existing
tabular agents make in `RL/communication/` and `RL/client_selection/`. It runs on the same simulator.
The aim was to measure validly, not to make the RL look good.

**Results: see [RESULTS.md](RESULTS.md)** (written from the Kaggle outputs in `results/`).

## Four separate tracks

In each track exactly one decision is controlled by the policy under test. The other three stay at the
documented baseline. This is **not** a 4^4 sweep.

| Track | Decision (entity) | Actions and limits | Frozen settings for the other three decisions |
|---|---|---|---|
| **T1** client selection (each edge) | which available clients train this round | exactly `min(k, available)` per edge, `k = 3`; only clients that did not drop out | Top-K 10%, always send, always sync |
| **T2** compression (each edge) | Top-K fraction for its clients' uplink and its backhaul | {2%, 5%, 10%, 25%, 100%} (the supported levels) | all available clients, always send, always sync |
| **T3** send/skip (each client) | upload now, or keep the update in the error-feedback residual | {send, skip} | all available clients, Top-K 10%, always sync |
| **T4** sync/hold (each edge) | sync with the cloud now, or hold and keep aggregating | {sync, hold}; hold is **masked** after 4 consecutive holds (`TAU_MAX`), and the env also forces the sync | all available clients, Top-K 10%, always send |

The frozen values come from the existing code: `RLC_DEFAULT_FRACTION = 0.10`, `FixedPolicy(True)` for send and sync,
and HAFI-FL TopK uses every available client.

**Environments.** T2-T4 use the existing RL-communication setup unchanged: 20 clients, 4 edges, i.i.d. per-round
links, 40 rounds, HAFI-FL TopK with error feedback. T1 uses the client-selection study's "option A" setup
(`rl_cfg` in `client_selection.ipynb`): 40 clients, `k = 3` per edge, persistent AR(1) links. With 20 clients each
edge has only about 3-4 available clients, so a selector has almost no choice. That earlier study found exactly this.
Every track uses the same 3 network scenarios (Nominal 1000 ms, Moderate 350 ms, Tight 250 ms) and 2 datasets (MNIST,
Fashion-MNIST), which gives 6 cells.

## Algorithms (same actions, same information)

| | Network | Notes |
|---|---|---|
| **DQN** | shared MLP 64-64 (tanh), Q(o_i, a) | replay 20k, batch 64, Huber loss, target net every 200 updates, 4 updates per round after 256 transitions, ε 0.30 → 0.05 (same schedule as the tabular agent) |
| **DDQN** | as DQN | online network picks the next action, target network evaluates it |
| **PPO** | shared actor + **per-entity critic V(o_i)** (independent PPO) | clip 0.2, GAE λ 0.95, 4 epochs, entropy 0.01, greedy at evaluation |
| **MAPPO** | shared actor + **centralised critic V(s)** | s = mean/min/max of all entities' observations this round + previous round's public summary. Used only in training; actors see only their own observation |
| TabQ, TabQ γ=0 | existing `QAgent` (copied unchanged) | baselines; γ=0 is the contextual bandit |

γ = 0.9 everywhere (the existing `RLC_GAMMA`). Every learner of a track gets the **same observation variables**. The
tabular agent discretises them; the networks get the continuous values (`policies.TRACK_SPECS`):
- T2: feasibility of each level under the noisy CSI estimate, progress, edge residual load
- T3: predicted access time / wait budget, update norm ratio, staleness
- T4: hold count, predicted backhaul feasibility, drift ratio, progress
- T1: the 10-D context the existing LinUCB/Thompson selectors use. All of it is EMA estimates from past rounds, never the current round's trace.

**Factorised actions.** Decisions are per entity with one shared network. There is no joint action space. For T1,
DQN/DDQN/TabQ score each client with Q(select) − Q(not) and take the top k. PPO/MAPPO sample an ordered k-subset from
a Plackett-Luce distribution over per-client scores; the log-probability and its gradient are exact (tested).

**Rewards** are unchanged from the existing agents. T2: validation-loss drop + delivery − bit cost − miss penalty. T3:
COM reward v2 (≤ 0). T4: validation-loss drop − bit cost − miss penalty. T1: leave-one-out validation cross-entropy
gain per bit (clipped to ±2, as in the client-selection study) for a selected client that delivered, −0.5 for one that
missed the deadline, and 0 for unselected clients (they neither train nor communicate). All rewards use the pooled
client validation splits. They are checked to be finite, and an episode with a non-finite reward fails loudly.

## Baselines (held-out evaluation in every track)

- T1: **Random-k (documented baseline**, the existing Stage C reference), FedCS, PowerOfChoice, Oort, LinUCB,
  Thompson (existing client-selection baselines, copied unchanged), TabQ, TabQ γ=0. Two rows are **not eligible to win**:
  "All available (reference, no k limit)", which breaks the limit, and **"Oracle (privileged upper bound)"**, which sees
  the realised link trace.
- T2: **fixed 10% (documented baseline)**, fixed 100%, fit-deadline, fit-deadline ≤10%, TabQ, TabQ γ=0
- T3: **always send (documented baseline)**, skip-if-late, TabQ, TabQ γ=0
- T4: **always sync (documented baseline)**, periodic τ=2, periodic τ=4, TabQ, TabQ γ=0
- Combination: ALL heuristics, ALL tabular Q ("all-Q learning"), frozen baseline, all-available reference, oracle-selection upper bound

## Seeds, budgets and selection

| Use | Seeds | Note |
|---|---|---|
| training | 101-108, two passes = **16 episodes for every learner** | the existing manifests' training seeds |
| tuning + winner selection | **151-155** (validation) | new and disjoint. Uses validation-pool accuracy only: **the test set is not passed** to training or validation workers (a 1-example placeholder takes its place; tested) |
| held-out report per track | 201-210 | the existing manifests' evaluation seeds; reporting only |
| frozen combination | **301-310** | untouched by any training, tuning or selection |

- **Tuning budget**: 2 configurations per learner (DQN/DDQN/PPO/MAPPO: lr ∈ {1e-3, 3e-4}; TabQ: α ∈ {0.15, 0.30}).
  The configuration is chosen with the same validation rule as the winner.
- **Winner rule** (validation only): average accuracy delta vs the track's documented baseline and the communication
  ratio, weighting each (scenario, dataset) cell equally. Policies within **1.0 pp** of the baseline are eligible, and
  the lowest total communication wins. Ties (communication within 1%) are reported and broken by higher validation
  accuracy. Baselines and heuristics can win too. The best RL candidate is reported separately.
- **Paired conditions**: data partition, dropout, link trace, CSI noise and local-training seeds are fixed by the
  episode seed and do not depend on the policy. With a selector, CSI noise is drawn for every available client, so it
  does not depend on who was selected (tested).
- **Statistics**: paired per-seed differences against the baseline, per cell and as an equal-weight aggregate over the
  6 cells (n = 10 seeds). Each comes with a t-based 95% CI, paired t-test and Wilcoxon p-values, and Holm correction
  across all methods within each (level, metric) family. The four candidates are also compared head to head (6 pairs, Holm).
- **Reported**: test accuracy; total, cloud-facing and client-uplink communication (separately); client access and
  edge end-to-end deadline misses; delivery rate; participation (selected per round) and Jain fairness of selection and
  delivery; decisions (mean fraction, skips, holds); optimizer updates; training and evaluation compute time.
  **Not measurable here**: energy, real wall-clock latency on hardware, and convergence beyond 40 rounds.

## Combination

The four validation winners are frozen and evaluated together on seeds 301-310 in the T1 environment: 40 clients,
k = 3, persistent links. That is the only setup where all four decisions are active. The compression, send/skip and
sync/hold policies were trained in the 20-client environment and act on their own per-entity observations, so the
combination is a transfer test. Each winner is also evaluated alone in the same environment, so the interaction
(combined effect − sum of single effects, paired per seed) is measured, not assumed. **No fine-tuned combination was
run.**

## Code and tests

```
hafi_rl/sim_base.py   simulator copied verbatim from the notebooks (data, clients, model, network, run_fl)
hafi_rl/selectors.py  client-selection infrastructure and selectors copied verbatim from client_selection.ipynb
hafi_rl/env.py        run_hafi_comm (copied) + selection hook, masks, end_round hook, extra accounting
hafi_rl/policies.py   existing heuristics and tabular QAgent (copied) + shared featurizers + tabular selector
hafi_rl/learners.py   NumPy MLP/Adam, DQN, DDQN, PPO, MAPPO, and their selection versions
hafi_rl/analysis.py   paired stats, Holm, validation-only selection rule, Pareto
hafi_rl/experiment.py tracks, budgets, train → validate → select → held-out, combination, outputs
tests/                63 tests (pytest): action effects and limits, accounting, parity with run_fl, determinism,
                      leakage (test set, future trace, selection context), rewards, learner gradients/toy problems, stats
build_kaggle.py       writes kaggle/*/ notebooks that embed hafi_rl
```

Reproduce:

```bash
cd RL/algo_comparison
python -m pytest tests -q                                                    # ~1 min, synthetic data
python -m hafi_rl.experiment --track T3 --mode smoke --synthetic --out /tmp/s  # plumbing check
python build_kaggle.py --user <kaggle-user>                                  # regenerate notebooks
cd ../.. && bash run_on_kaggle.sh RL/algo_comparison/kaggle/t2_compression    # one track on Kaggle (repeat for t1, t3, t4)
bash run_on_kaggle.sh RL/algo_comparison/kaggle/combination                   # after the four tracks finished
```
