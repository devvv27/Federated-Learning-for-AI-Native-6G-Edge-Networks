# RL for HAFI-FL Communication

HAFI-FL is our federated learning system for 6G edge networks. Phones and other devices (**clients**) train a shared AI model on their own data, send their updates to a nearby **edge server**, and the edge servers forward them to a **cloud server**, which combines everything into one model and sends it back. This repeats for many rounds.

Sending these updates over the network is expensive, so we trained three small **reinforcement learning (RL) agents** to decide *how much* and *when* to send. Each agent is compared with plain HAFI-FL, which always uses the same fixed settings.

## The three network scenarios

Every agent was tested on three simulated networks, from easy to hard. In each round, an update has to reach its edge server **before a deadline**, otherwise it is thrown away and does not help the model.

| Scenario | What it means | Client speed | Deadline per round |
|---|---|---|---|
| **Nominal** | A good, normal network. Almost every update arrives on time. | 5–20 Mbps | 1000 ms (1 second) |
| **Moderate** | A busy network. Connections are slower and the deadline is shorter, so some updates arrive too late. | 2–10 Mbps | 350 ms |
| **Tight** | The same busy network, but with an even stricter deadline. Many updates risk being late. | 2–10 Mbps | 250 ms |

## How to read the tables

- **Accuracy x% → y%**: how often the final model gets the right answer on test images. *x* is plain HAFI-FL (fixed settings), *y* is with the RL agent. Higher is better.
- **Data x → y MB**: how much data was sent over the network in one full training run, in megabytes. Lower is better. The % shows how much it went down (−) or up (+).
- **MNIST** = handwritten digits, **Fashion-MNIST** = pictures of clothes.
- Every number is the average of 10 separate training runs.

## 1. Compression agent

**What it decides:** how much of each update an edge server sends to the cloud (2%, 5%, 10%, 25% or 100%). Plain HAFI-FL always sends 10%.

| Scenario | MNIST | Fashion-MNIST |
|---|---|---|
| **Nominal** | Accuracy: 90.7% → 90.3%<br>Data: 23.1 → 22.5 MB (−3%) | Accuracy: 79.3% → 77.9%<br>Data: 23.1 → 23.3 MB (+1%) |
| **Moderate** | Accuracy: 90.6% → 90.4%<br>Data: 23.1 → 12.0 MB (**−48%**) | Accuracy: 79.2% → 77.9%<br>Data: 23.1 → 11.0 MB (**−52%**) |
| **Tight** | Accuracy: 89.1% → 90.3%<br>Data: 21.9 → 12.4 MB (**−43%**) | Accuracy: 71.0% → 77.4%<br>Data: 21.9 → 9.5 MB (**−57%**) |

**Result: ✅ works.** On busy networks it sends about **half the data**. Accuracy stays close, and on the Tight network it even goes up, because smaller updates arrive on time more often. On a good network there is nothing to save, so it changes little.

## 2. Scheduling agent

**What it decides:** whether each edge server sends its combined update to the cloud now, or holds it and waits (for up to 4 rounds). Plain HAFI-FL sends every round. This agent targets the **edge → cloud** link, so the table shows the data sent to the cloud.

| Scenario | MNIST | Fashion-MNIST |
|---|---|---|
| **Nominal** | Accuracy: 90.7% → 91.3%<br>Cloud data: 4.87 → 3.86 MB (**−21%**) | Accuracy: 79.3% → 79.0%<br>Cloud data: 4.88 → 3.85 MB (**−21%**) |
| **Moderate** | Accuracy: 90.6% → 90.8%<br>Cloud data: 4.87 → 4.44 MB (−9%) | Accuracy: 79.2% → 79.1%<br>Cloud data: 4.87 → 4.37 MB (−10%) |
| **Tight** | Accuracy: 89.1% → 89.0%<br>Cloud data: 3.72 → 2.75 MB (**−26%**) | Accuracy: 71.0% → 68.2%<br>Cloud data: 3.71 → 3.48 MB (−6%) |

**Result: ✅ works.** It cuts cloud traffic by 6–26% while accuracy stays about the same in most cases (the one clear drop is Tight Fashion-MNIST, −2.8 points). It is also much safer than a simple fixed rule like "send to the cloud every 2 rounds", which collapses on the Tight network (14–23 points lower accuracy) while the RL agent does not.

## 3. Adaptive communication agent

**What it decides:** whether each client sends its update this round or skips it. Plain HAFI-FL always sends.

| Scenario | MNIST | Fashion-MNIST |
|---|---|---|
| **Nominal** | Accuracy: 90.7% → 90.7%<br>Data: 23.1 → 23.0 MB (0%) | Accuracy: 79.3% → 73.2%<br>Data: 23.1 → 16.4 MB (−29%) |
| **Moderate** | Accuracy: 90.6% → 87.4%<br>Data: 23.1 → 17.8 MB (−23%) | Accuracy: 79.2% → 71.2%<br>Data: 23.1 → 15.5 MB (−33%) |
| **Tight** | Accuracy: 89.1% → 85.6%<br>Data: 21.9 → 15.6 MB (−29%) | Accuracy: 71.0% → 66.6%<br>Data: 21.9 → 15.0 MB (−31%) |

**Result: ❌ does not work yet.** It saves data, but only by skipping too many clients (about 4–6 every round, even on a good network), so the model learns less and accuracy drops by 3–8 points. The likely cause is a flaw in how the agent is rewarded, which we plan to fix.

## 4. All three agents together

**What it does:** compression, scheduling and adaptive communication all switched on at the same time, in one training run.

| Scenario | MNIST | Fashion-MNIST |
|---|---|---|
| **Nominal** | Accuracy: 90.7% → 89.6%<br>Data: 23.1 → 15.9 MB (−31%) | Accuracy: 79.3% → 67.6%<br>Data: 23.1 → 12.1 MB (−48%) |
| **Moderate** | Accuracy: 90.6% → 90.1%<br>Data: 23.1 → 9.4 MB (**−59%**) | Accuracy: 79.2% → 76.2%<br>Data: 23.1 → 9.4 MB (**−59%**) |
| **Tight** | Accuracy: 89.1% → 90.6%<br>Data: 21.9 → 7.2 MB (**−67%**) | Accuracy: 71.0% → 76.4%<br>Data: 21.9 → 7.3 MB (**−67%**) |

**Result: ⚠️ mixed.** On the Tight network it is the best result overall: **two-thirds less data and higher accuracy**. On the good network it loses accuracy (up to 11.7 points on Fashion-MNIST), mainly because the adaptive communication agent skips too many clients.

## Summary

| Agent | Works? | In one line |
|---|---|---|
| Compression | ✅ | About half the data on busy networks, same or better accuracy |
| Scheduling | ✅ | 6–26% less cloud traffic at about the same accuracy |
| Adaptive communication | ❌ | Saves data but loses accuracy; needs a fix |
| All three together | ⚠️ | 59–67% less data on busy networks; loses accuracy on a good network |

## Where the files are

| Folder | Contents |
|---|---|
| `communication/compression/` | Compression agent notebook and `results/` |
| `communication/scheduling/` | Scheduling agent notebook and `results/` |
| `communication/adaptive_comm/` | Adaptive communication agent notebook and `results/` (also holds the "all three together" results) |
| `client_selection/` | A separate RL study: choosing which clients take part in each round |
| `dashboard/` | Local browser dashboard (its `hafi_fl_results/` is test data, not real results) |

The numbers above come from `results/rlcomm_*_summary.csv` in each folder.
