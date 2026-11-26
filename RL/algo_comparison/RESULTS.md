# Results: DQN vs DDQN vs PPO vs MAPPO for HAFI-FL control

Setup and protocol: [README.md](README.md). Every number below comes from the Kaggle outputs committed under
`kaggle/<run>/results/`. Nothing was rerun or edited by hand. **Held-out** means evaluation seeds that were never
used for training, tuning or choosing a winner. "pp" means percentage points of test accuracy.

## Summary

| Part (original name) | Winner under the rule (validation) | Held-out effect vs baseline | Best RL algorithm | Verdict |
|---|---|---|---|---|
| **client_selection** | MAPPO (ties with 7 others on traffic) | +1.5 pp, traffic ±0% (not significant) | MAPPO | ➖ small gain; the simple FedCS rule did better (+2.8 pp). All gain is on the Tight network |
| **compression** | DQN | **−60% total traffic**, +0.65 pp | MAPPO / PPO (safest: +1.2 / +1.0 pp, significant) | ✅ clear win for RL: −51…−60% traffic with *higher* accuracy |
| **adaptive_comm** (send/skip) | Skip-if-late (heuristic) | −12% traffic, **−1.1 pp** (−4.8 pp worst cell) | DDQN (−1.5% traffic, +0.4 pp) | ➖ little to gain: only the Tight network has anything to skip |
| **scheduling** (sync/hold) | DDQN | **−8.7% cloud traffic**, −0.04 pp | DDQN | ✅ RL wins: saves cloud traffic without the accuracy collapse of fixed rules |

Overall:
- **The DQN family (DQN, DDQN)** was best or close to it in three of the four parts. With 16 training episodes, off-policy replay learns fastest.
- **PPO and MAPPO** shine only in **compression**. In send/skip and sync/hold they never moved off the default action (always send / always sync).
- **Rules can beat RL:** FedCS for client selection, and skip-if-late saves more traffic for send/skip (at an accuracy cost).

## Reading the numbers

- Each table is the mean over the 6 cells (3 networks × 2 datasets) × 10 held-out seeds (201–210), paired by seed
  against the part's documented baseline. CI = 95% t-interval of the paired difference (n = 10 seeds, equal weight per
  cell); p values are Holm-corrected across all methods in the part.
- "Worst cell" is the lowest per-cell accuracy change. A method can look fine on average and still hurt one network.
- **Floating-point noise floor (important).** Rerunning the fixed baseline reproduces the earlier notebooks' **communication
  exactly** (all 480 rows: total and cloud bits). Accuracy reproduces exactly only with the original multi-threaded
  BLAS (the Kaggle smoke run matched 8/8 rows at full length). In the parallel runs, workers use 1 BLAS thread; this
  changes the last floating-point bits, and SGD amplifies that to a **mean |Δaccuracy| of 0.4–0.8 pp** (up to ~7 pp on
  Tight Fashion-MNIST). Every comparison here is made inside one run with identical settings, so it is unaffected,
  but **differences below ~0.5 pp should be read as noise**.

## 1. client_selection (each edge picks 3 of its available clients)

40 clients, 4 edges, persistent links. Baseline: Random-k. Every method sends exactly 3 clients per edge, so **total
traffic is the same for all of them (within 0.4%)**. Selection can only change accuracy, which is why the
lowest-traffic rule ended in an 8-way tie on validation, broken by validation accuracy in favour of MAPPO.

| Method | Δ accuracy | 95% CI | Holm p | Worst cell | Client deadline misses / run | Jain fairness (selection) |
|---|---|---|---|---|---|---|
| Oracle (privileged upper bound) | +3.76 | [+1.30, +6.21] | 0.09 | −0.4 | 0.1 | 0.67 |
| All available (breaks k, +117% traffic; reference) | +2.89 | [+1.67, +4.12] | 0.006 | +1.1 | 30.6 | 0.99 |
| FedCS | **+2.83** | [+0.03, +5.64] | 0.48 | −1.4 | 4.2 | 0.68 |
| **MAPPO** | **+1.48** | [−0.51, +3.47] | 1.0 | −0.5 | 4.2 | 0.52 |
| TabQ γ=0 | +0.66 | [−1.14, +2.47] | 1.0 | −4.0 | 5.2 | 0.68 |
| PowerOfChoice | +0.65 | [−0.97, +2.26] | 1.0 | −1.0 | 11.1 | 0.77 |
| TabQ | +0.37 | [−0.80, +1.54] | 1.0 | −0.8 | 7.1 | 0.86 |
| Oort | +0.28 | [−1.57, +2.13] | 1.0 | −1.5 | 9.5 | 0.69 |
| Random-k (baseline) | 0 | | | 0 | 12.0 | 0.95 |
| PPO | −0.24 | [−1.79, +1.30] | 1.0 | −4.4 | 4.0 | 0.54 |
| DDQN | −0.46 | [−1.87, +0.95] | 1.0 | −2.7 | 4.9 | 0.54 |
| DQN | −0.48 | [−2.86, +1.89] | 1.0 | −2.9 | 4.2 | 0.51 |
| LinUCB | −1.61 | [−3.10, −0.13] | 0.40 | −10.1 | 12.4 | 0.72 |
| Thompson | −1.70 | [−3.44, +0.04] | 0.49 | −4.6 | 10.6 | 0.74 |

- **All the headroom is on the Tight network:** on Fashion-MNIST the oracle gains +15.4 pp, FedCS +13.4 and MAPPO +5.0.
  On Nominal and Moderate every method is within about ±1 pp of random.
- The learned selectors cut deadline misses by about 3× compared with random, but they **concentrate on the same
  reliable clients** (fairness 0.5 vs 0.95). That trade-off matters in a real deployment.
- Nothing is significant after Holm correction. MAPPO captures about 40% of the oracle's gain.

## 2. compression (each edge picks the Top-K level: 2 / 5 / 10 / 25 / 100%)

20 clients, 4 edges. Baseline: fixed 10%.

| Method | Δ accuracy | 95% CI | Holm p | Total traffic | Cloud traffic | Worst cell |
|---|---|---|---|---|---|---|
| **DQN** (rule winner) | +0.65 | [+0.15, +1.15] | 0.06 | **−60.2%** | −60.8% | −2.2 |
| DDQN | +0.75 | [+0.19, +1.30] | 0.06 | −59.1% | −59.6% | −1.3 |
| **PPO** | **+1.00** | [+0.55, +1.45] | **0.004** | −58.9% | −57.3% | −0.8 |
| **MAPPO** | **+1.20** | [+0.73, +1.66] | **0.002** | −51.3% | −49.6% | **−0.3** |
| TabQ | +0.87 | [+0.15, +1.60] | 0.06 | −37.8% | −41.0% | −1.5 |
| TabQ γ=0 | +1.15 | [+0.73, +1.57] | 0.001 | −37.5% | −40.4% | −1.0 |
| Fit deadline ≤10% | +1.06 | [+0.51, +1.60] | 0.009 | −5.1% | −0.5% | −0.1 |
| Fit deadline | +0.33 | [−0.55, +1.22] | 0.41 | +221% | +219% | −2.0 |
| Fixed 100% (full precision) | −45.7 | [−47.3, −44.1] | <0.001 | +483% | +124% | −77.9 |

- Every RL algorithm cuts traffic by more than half **and** raises accuracy. On the Tight network accuracy rises by
  +6 to +7 pp (Fashion-MNIST) with 72–79% less data, because smaller updates beat the deadline.
- DQN saves the most but loses 2.2 pp on Nominal Fashion-MNIST. **PPO and MAPPO are the only RL methods with a
  significant accuracy gain**, and they have the best worst case.
- Full precision collapses: 290 missed client deadlines per run.

## 3. adaptive_comm (each client sends now or skips and keeps its update)

20 clients, 4 edges. Baseline: always send.

| Method | Δ accuracy | 95% CI | Holm p | Total traffic | Worst cell |
|---|---|---|---|---|---|
| **Skip if late** (rule winner) | −1.06 | [−2.34, +0.22] | 0.47 | **−11.7%** | **−4.8** |
| TabQ γ=0 | −0.25 | [−1.15, +0.64] | 1.0 | −8.0% | −2.3 |
| TabQ | +0.20 | [−0.36, +0.76] | 1.0 | −4.9% | −0.9 |
| DQN | +0.32 | [−0.17, +0.80] | 0.70 | −2.5% | −0.1 |
| **DDQN** | **+0.39** | [+0.07, +0.71] | 0.17 | −1.5% | 0.0 |
| MAPPO | +0.23 | [+0.00, +0.45] | 0.28 | −0.9% | −0.3 |
| PPO | 0 | | | 0% (always send) | 0 |

- Nominal and Moderate deliver almost everything, so every learner correctly keeps sending. Only the Tight network
  has anything to save. There DQN and DDQN save 4–8% at the same or better accuracy (+2.0 / +2.2 pp on Fashion-MNIST).
- **The winner rule picked a heuristic that loses 4.8 pp in one cell.** The 1 pp margin is an average over cells.
  A per-cell guard would have excluded it.
- The earlier tabular agent (8 episodes) saved 5–7% on the Tight network. DQN now saves 7–8% there with better accuracy.

## 4. scheduling (each edge syncs with the cloud now or holds, up to 4 times)

20 clients, 4 edges. Baseline: always sync. Holding changes only **cloud-facing** traffic (about 20% of the total).

| Method | Δ accuracy | 95% CI | Holm p | Cloud traffic | Total traffic | Worst cell |
|---|---|---|---|---|---|---|
| **DDQN** (rule winner) | −0.04 | [−0.39, +0.31] | 1.0 | **−8.7%** | −1.8% | −0.8 |
| DQN | +0.10 | [−0.02, +0.21] | 0.25 | −2.6% | −0.6% | 0.0 |
| PPO | +0.02 | [+0.00, +0.04] | 0.15 | −0.2% | −0.05% | 0.0 |
| MAPPO | 0 | | | 0% (always sync) | 0% | 0 |
| TabQ γ=0 | −0.56 | [−0.97, −0.14] | 0.07 | −9.6% | −1.8% | −2.9 |
| TabQ | −3.72 | [−5.20, −2.24] | 0.002 | −25.9% | −5.1% | −10.4 |
| Periodic τ=2 | −6.16 | [−7.36, −4.96] | <0.001 | −47.9% | −9.5% | −20.9 |
| Periodic τ=4 | −8.76 | [−11.2, −6.30] | <0.001 | −73.5% | −14.6% | −25.7 |

- DDQN holds on Nominal and Moderate (up to −41% cloud traffic on Nominal Fashion-MNIST) and **learned not to hold on
  the Tight network**, where every fixed rule collapses (−14 to −26 pp).
- MAPPO and PPO stayed at "always sync". 16 episodes were not enough for the on-policy methods to learn the
  delayed effect of holding.

## Compute and optimizer updates (chosen configuration, per (scenario, dataset) policy)

| Part | Episodes | Decisions rewarded | DQN/DDQN updates | PPO/MAPPO updates | TabQ updates | Train time per policy | Run wall time (4 CPUs) |
|---|---|---|---|---|---|---|---|
| client_selection | 16 | 7,680 | 2,524 | 320 | 19,180 | ~5 min | 241 min |
| compression | 16 | 2,560 | 2,304 | 192 | 2,560 | ~4 min | 150 min |
| adaptive_comm | 16 | 9,582 | 2,488 | 640 | 9,582 | ~2 min | 77 min |
| scheduling | 16 | ~2,400 | 2,278 | ~180 | ~2,400 | ~4 min | 146 min |

Every learner had the same number of environment episodes. PPO/MAPPO make far fewer optimizer updates (one batch
update per episode, 4 epochs) than DQN (4 updates per round). That is part of why they learned less within this budget.
Edge end-to-end deadline misses were 0 for every method in every part. **Not measurable here:** energy, real network
latency, and behaviour beyond 40 rounds.

## Final joint model (all four parts trained together)

_Pending: the Kaggle run `saranjpalani/hafi-fl-rl-final-joint` is still running. This section will be filled in from its outputs._

## v2

Cancelled by the user before any results. It is not reported. Its scenario-context and bandit code is reused by the final joint run.

## Files

| Run | Folder |
|---|---|
| Smoke + reproduction check | `kaggle/smoke/results/` |
| client_selection | `kaggle/t1_selection/results/` |
| compression | `kaggle/t2_compression/results/` |
| adaptive_comm | `kaggle/t3_send_skip/results/` |
| scheduling | `kaggle/t4_sync_hold/results/` |

Each holds the per-seed results (`*_heldout_per_seed.csv`, `*_validation_per_seed.csv`), summary and paired tables
with Holm p values, validation selection, head-to-head comparisons, compute, training curves, the reproduction
check, the manifest, a Pareto plot and every trained policy (`policies/`).
