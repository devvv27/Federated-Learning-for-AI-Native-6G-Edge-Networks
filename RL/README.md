# RL for HAFI-FL Communication

HAFI-FL is our federated learning system for 6G edge networks. Phones and other devices (**clients**) train a shared AI model on their own data, send their updates to a nearby **edge server**, and the edge servers forward them to a **cloud server**, which combines everything into one model and sends it back. This repeats for many rounds.

Sending these updates over the network is expensive, so we trained three small **reinforcement learning (RL) agents** to decide *how much* and *when* to send. Each agent is compared with plain HAFI-FL, which always uses the same fixed settings.

## The three network scenarios

Every agent was tested on three simulated networks, from easy to hard. In each round, an update has to reach its edge server **before a deadline**, otherwise it is thrown away and does not help the model.

| Scenario | In plain English | Client speed | Deadline per round |
|---|---|---|---|
| **Nominal** | A good, normal network. Almost every update arrives on time. | 5–20 Mbps | 1000 ms (1 second) |
| **Moderate** | A busy network. Connections are slower and the deadline is shorter, so some updates arrive too late. | 2–10 Mbps | 350 ms |
| **Tight** | The same busy network, but with an even stricter deadline. Many updates risk being late. | 2–10 Mbps | 250 ms |

## How to read the tables

- **Accuracy x% → y%**: how often the final model gets the right answer on test images. *x* is plain HAFI-FL (fixed settings), *y* is with the RL agent. Higher is better.
- **Data sent x → y**: how much data was sent over the network in one full training run, in megabytes (MB). Lower is better. The % shows how much it went down (−) or up (+).
- **MNIST** = handwritten digits, **Fashion-MNIST** = pictures of clothes.
- Every number is the average of 10 separate training runs.

## 1. Compression agent

**What it decides:** how much of each update an edge server sends to the cloud (2%, 5%, 10%, 25% or 100%). Plain HAFI-FL always sends 10%.

| Scenario | Dataset | Accuracy | Total data sent |
|---|---|---|---|
| Nominal | MNIST | 90.7% → 90.3% | 23.1 → 22.5 MB (−3%) |
| Nominal | Fashion-MNIST | 79.3% → 77.9% | 23.1 → 23.3 MB (+1%) |
| Moderate | MNIST | 90.6% → 90.4% | 23.1 → 12.0 MB (**−48%**) |
| Moderate | Fashion-MNIST | 79.2% → 77.9% | 23.1 → 11.0 MB (**−52%**) |
| Tight | MNIST | 89.1% → 90.3% | 21.9 → 12.4 MB (**−43%**) |
| Tight | Fashion-MNIST | 71.0% → 77.4% | 21.9 → 9.5 MB (**−57%**) |

**Result: ✅ works.** On busy networks it sends about **half the data**. Accuracy stays close, and on the Tight network it even goes up, because smaller updates arrive on time more often. On a good network there is nothing to save, so it changes little.

## 2. Adaptive communication agent

**What it decides:** whether each client sends its update this round or skips it. Plain HAFI-FL always sends.

| Scenario | Dataset | Accuracy | Total data sent |
|---|---|---|---|
| Nominal | MNIST | 90.7% → 90.7% | 23.1 → 23.0 MB (0%) |
| Nominal | Fashion-MNIST | 79.3% → 73.2% | 23.1 → 16.4 MB (−29%) |
| Moderate | MNIST | 90.6% → 87.4% | 23.1 → 17.8 MB (−23%) |
| Moderate | Fashion-MNIST | 79.2% → 71.2% | 23.1 → 15.5 MB (−33%) |
| Tight | MNIST | 89.1% → 85.6% | 21.9 → 15.6 MB (−29%) |
| Tight | Fashion-MNIST | 71.0% → 66.6% | 21.9 → 15.0 MB (−31%) |

**Result: ❌ does not work yet.** It saves data, but only by skipping too many clients (about 4–6 every round, even on a good network), so the model learns less and accuracy drops by 3–8 points. The likely cause is a flaw in how the agent is rewarded, which we plan to fix.

## 3. Scheduling agent

**What it decides:** whether each edge server sends its combined update to the cloud now, or holds it and waits (for up to 4 rounds). Plain HAFI-FL sends every round. This agent targets the **edge → cloud** link, so the table shows the data sent to the cloud.

| Scenario | Dataset | Accuracy | Data sent to the cloud |
|---|---|---|---|
| Nominal | MNIST | 90.7% → 91.3% | 4.87 → 3.86 MB (**−21%**) |
| Nominal | Fashion-MNIST | 79.3% → 79.0% | 4.88 → 3.85 MB (**−21%**) |
| Moderate | MNIST | 90.6% → 90.8% | 4.87 → 4.44 MB (−9%) |
| Moderate | Fashion-MNIST | 79.2% → 79.1% | 4.87 → 4.37 MB (−10%) |
| Tight | MNIST | 89.1% → 89.0% | 3.72 → 2.75 MB (**−26%**) |
| Tight | Fashion-MNIST | 71.0% → 68.2% | 3.71 → 3.48 MB (−6%) |

**Result: ✅ works.** It cuts cloud traffic by 6–26% while accuracy stays about the same in most cases (the one clear drop is Tight Fashion-MNIST, −2.8 points). It is also much safer than a simple fixed rule like "send to the cloud every 2 rounds", which collapses on the Tight network (14–23 points lower accuracy) while the RL agent does not.

## Summary

| Agent | Works? | In one line |
|---|---|---|
| Compression | ✅ | About half the data on busy networks, same or better accuracy |
| Adaptive communication | ❌ | Saves data but loses accuracy; needs a fix |
| Scheduling | ✅ | 6–26% less cloud traffic at about the same accuracy |

We also ran all three agents together in one system. On the Tight network that sent **67% less data** and was 1.5–5.4 points *more* accurate, but on the good network it lost accuracy because of the adaptive communication agent.

## Where the files are

| Folder | Contents |
|---|---|
| `communication/compression/` | Compression agent notebook and `results/` |
| `communication/adaptive_comm/` | Adaptive communication agent notebook and `results/` (also holds the "all three together" results) |
| `communication/scheduling/` | Scheduling agent notebook and `results/` |
| `client_selection/` | A separate RL study: choosing which clients take part in each round |
| `dashboard/` | Local browser dashboard (its `hafi_fl_results/` is test data, not real results) |

The numbers above come from `results/rlcomm_*_summary.csv` in each folder.
