# HAFI-FL Worklet

HAFI-FL (**H**ierarchical **A**daptive **F**ederated **I**ntelligence) is our federated learning system for 6G edge networks.

In federated learning, many devices (**clients**) train one shared AI model without sending their private data anywhere. Each client trains on its own data and only sends a model **update**. In normal federated learning (**FedAvg**), every client sends its update straight to one **cloud server**.

HAFI-FL adds a middle layer of **edge servers** close to the clients:

1. Clients send their updates to a nearby edge server.
2. Each edge server combines the updates it received, giving more weight to clients it trusts more (**reputation**), and sends **one** combined update to the cloud.
3. The cloud combines the edge updates into the new model and sends it back to everyone.

Because the cloud gets 4 updates instead of 20, much less data has to travel over the expensive link to the cloud. **HAFI-FL TopK** goes further: each client only sends the 10% most important parts of its update.

## Setup

| | |
|---|---|
| Clients | 20 devices, grouped under 4 edge servers |
| Training | 40 rounds per run |
| Repeats | Every number is the average of 5 runs (3 runs for the stress tests) |
| Datasets | **MNIST** = handwritten digits, **Fashion-MNIST** = pictures of clothes, **ECG** = heartbeat signals, **AG News** = news headlines |
| Compared with | FedAvg (standard), FedAvg TopK, FedProx, SCAFFOLD, Personalized-FL (FedPer) |

## How to read the tables

- **Accuracy x% → y%**: how often the final model gets the right answer on test data. *x* is standard FedAvg, *y* is HAFI-FL. Higher is better.
- **Data x → y MB**: how much data was sent in one full training run, in megabytes. Lower is better. The % shows how much it went down (−) or up (+).
- **Cloud data** is what reaches the cloud server. **Total data** also counts the client → edge traffic.

## 1. Main result: HAFI-FL vs standard FedAvg

| Method | MNIST | Fashion-MNIST |
|---|---|---|
| **HAFI-FL** | Accuracy: 90.6% → 90.8%<br>Cloud data: 121.7 → 32.6 MB (**−73%**)<br>Total data: 121.7 → 154.3 MB (+27%) | Accuracy: 78.5% → 78.4%<br>Cloud data: 121.7 → 32.5 MB (**−73%**)<br>Total data: 121.7 → 154.3 MB (+27%) |
| **HAFI-FL TopK** | Accuracy: 90.6% → 90.4%<br>Cloud data: 121.7 → 4.9 MB (**−96%**)<br>Total data: 121.7 → 23.1 MB (**−81%**) | Accuracy: 78.5% → 78.7%<br>Cloud data: 121.7 → 4.9 MB (**−96%**)<br>Total data: 121.7 → 23.1 MB (**−81%**) |

**Result: ✅ same accuracy, far less cloud traffic.** HAFI-FL keeps the same accuracy as FedAvg while sending about **a quarter of the data to the cloud**. Plain HAFI-FL sends more data in total, because every update now makes two trips (client → edge → cloud). HAFI-FL TopK fixes that and cuts total traffic by 81%.

### All methods

| Method | MNIST | Fashion-MNIST | Cloud data |
|---|---|---|---|
| FedAvg (standard) | 90.6% | 78.5% | 121.7 MB |
| FedAvg TopK | 90.3% | 78.8% | 18.2 MB |
| FedProx | 90.5% | 79.0% | 121.7 MB |
| SCAFFOLD | 91.7% | 77.4% | 121.7 MB |
| Personalized-FL | 89.2% | 79.0% | 121.7 MB |
| **HAFI-FL** | 90.8% | 78.4% | 32.6 MB |
| **HAFI-FL TopK** | 90.4% | 78.7% | **4.9 MB** |
| *All data on one machine (no federated learning)* | *96.4%* | *84.3%* | *—* |

All federated methods land within about 2 points of each other. HAFI-FL TopK sends the least data to the cloud by far. The last row is the best possible accuracy if privacy did not matter and all data were collected in one place.

## 2. Different network conditions

In each round, an update has to arrive **before a deadline**, otherwise it is thrown away. Here the deadline covers the whole trip, from the client all the way to the cloud.

| Scenario | What it means | Client speed | Deadline per round |
|---|---|---|---|
| **Nominal** | A good, normal network. Almost every update arrives on time. | 5–20 Mbps | 1000 ms (1 second) |
| **Moderate** | A busy network. Connections are slower and the deadline is shorter, so some updates arrive too late. | 2–10 Mbps | 350 ms |
| **Congested** | A very bad network. Very slow connections and a very short deadline. | 0.5–5 Mbps | 150 ms |

Comparison: **FedAvg → HAFI-FL TopK**.

| Scenario | MNIST | Fashion-MNIST |
|---|---|---|
| **Nominal** | Accuracy: 88.6% → 88.3%<br>Cloud data: 60.9 → 2.4 MB (**−96%**) | Accuracy: 75.5% → 75.6%<br>Cloud data: 60.9 → 2.4 MB (**−96%**) |
| **Moderate** | Accuracy: 85.6% → **88.5%**<br>Cloud data: 60.9 → 2.4 MB (**−96%**) | Accuracy: 70.1% → **75.8%**<br>Cloud data: 60.9 → 2.4 MB (**−96%**) |
| **Congested** | Accuracy: 10.5% → 10.5%<br>Nothing arrives in time for either method | Accuracy: 10.5% → 10.5%<br>Nothing arrives in time for either method |

**Result: ✅ HAFI-FL TopK handles a busy network much better.** On the Moderate network, FedAvg's large updates miss the deadline about 56% of the time and accuracy drops. HAFI-FL TopK's small updates almost always arrive on time, so it keeps its accuracy (+2.9 and +5.7 points over FedAvg).

Things to know:
- **Plain HAFI-FL (without TopK) fails on the Moderate network** (about 16% accuracy). Its full-size updates cannot make two trips inside 350 ms. On busy networks, HAFI-FL should always be used with TopK.
- On the Congested network every method fails (10% is the same as random guessing). If each hop gets its own deadline instead of one shared deadline, HAFI-FL TopK still reaches **88.5% (MNIST) and 74.2% (Fashion-MNIST)** there, while every other method stays near 10–37%.

## 3. Devices dropping out

Real devices go offline (battery, signal, user turns it off). Here a share of clients randomly drop out every round. Comparison: **FedAvg → HAFI-FL**.

| Clients dropping out | MNIST | Fashion-MNIST |
|---|---|---|
| **0%** | 88.7% → 88.8% | 77.1% → 76.3% |
| **10%** | 88.6% → 88.8% | 77.0% → 76.3% |
| **20%** | 88.2% → 88.4% | 76.4% → 76.1% |
| **30%** | 88.8% → 88.7% | 75.5% → 75.3% |
| **40%** | 87.0% → 87.0% | 75.4% → 75.3% |
| **50%** | 87.1% → 87.1% | 72.7% → 73.3% |

**Result: ✅ holds up as well as FedAvg.** Even with half the clients missing every round, both lose only 1.6–4.5 points. On Fashion-MNIST, HAFI-FL loses a little less than FedAvg at 50% dropout (−3.0 vs −4.5 points from where each started).

## 4. Uneven data across devices

In real life, each device has a different mix of data (one phone has mostly photos of cats, another mostly cars). This is called **non-IID** data. Comparison: **FedAvg → HAFI-FL**.

| How uneven the data is | MNIST | Fashion-MNIST |
|---|---|---|
| **Very uneven** (each client sees only a few classes) | 83.6% → 83.2% | 70.0% → 69.9% |
| **Uneven** (the default in all other tests) | 88.6% → 88.8% | 75.5% → 75.6% |
| **Fairly even** (each client sees most classes) | 90.3% → 90.2% | 79.1% → 78.9% |

**Result: ➖ same as FedAvg.** More uneven data hurts every method by the same amount. HAFI-FL is neither better nor worse here.

## 5. Different kinds of data in one system

Here different clients hold completely different data: some have **images** (MNIST), some have **heartbeat signals** (ECG), and some have **news text** (AG News). HAFI-FL trains **one shared system** for all three through the edge servers. It is compared with training a separate FedAvg model for each data type.

**Hardest class** = accuracy on the class the model is worst at. For ECG this is the rare, dangerous heartbeat types, which matter most.

| Data type | Accuracy (separate FedAvg → shared HAFI-FL) | Hardest class (separate FedAvg → shared HAFI-FL) |
|---|---|---|
| **Images** (MNIST) | 92.4% → 92.4% | 81.7% → 83.8% |
| **Heartbeats** (ECG) | 93.6% → 91.4% | 20.8% → **50.6%** |
| **News text** (AG News) | 80.0% → 65.1% | 61.8% → 23.4% |

**Result: ⚠️ mixed.** For images there is no loss. For heartbeats, overall accuracy drops slightly, but the shared model finds the **rare heartbeat types more than twice as often** (50.6% vs 20.8%), which is what matters for medical use. For text the shared model is clearly worse (−15 points), so text should keep its own model for now.

## Summary

| Test | Result | In one line |
|---|---|---|
| Main benchmark | ✅ | Same accuracy as FedAvg, 73% less cloud data (96% with TopK) |
| Busy network | ✅ | HAFI-FL TopK keeps its accuracy where FedAvg drops 3–6 points |
| Very bad network | ❌ | Every method fails with one shared deadline |
| Devices dropping out | ✅ | As robust as FedAvg, even with 50% of clients missing |
| Uneven data | ➖ | Same as FedAvg |
| Mixed data types | ⚠️ | Great for rare heartbeats, worse for text |

## Where the files are

| File | Contents |
|---|---|
| `worklet.ipynb` | The full notebook (runs on Kaggle) |
| `results/homogeneous_final_summary.csv` | Main benchmark (section 1) |
| `results/network_stress_sweep.csv` | Network conditions (section 2) |
| `results/dropout_sweep.csv` | Devices dropping out (section 3) |
| `results/noniid_severity_sweep.csv` | Uneven data (section 4) |
| `results/heterogeneous_*.csv` | Mixed data types (section 5) |
| `results/plots/` | Graphs for each test |
| `results/run.log` | Kaggle run log |

The RL agents built on top of HAFI-FL are described in [`../RL/README.md`](../RL/README.md).
