# Federated Learning for AI-Native 6G Edge Networks

**Samsung PRISM worklet · Work-let area: 6G Edge AI**

## The problem

6G networks are expected to be **AI-native**: AI will be built into the network itself, so it can predict congestion, allocate resources, detect failures and adapt to users in real time. To do that, AI models have to be trained on data that is generated all over the network, by base stations, phones, IoT sensors, vehicles and drones.

That data cannot simply be collected in one place:

- **Privacy:** the data belongs to many users and many network operators.
- **Bandwidth:** sending all raw data to a central cloud uses a huge amount of network capacity.
- **Limited devices:** edge devices have little compute and bandwidth, so classical distributed training does not work.
- **Uneven data (non-IID):** every edge node sees a different mix of data, which makes a shared model learn slowly and badly.
- **Unreliable links:** devices go offline, and slow connections miss the time limit of a training round.

## The idea: federated learning

In **federated learning (FL)**, the data never leaves the device. Each device trains a copy of the model on its own data and sends only the **model update** to a server. The server combines the updates into a better global model and sends it back. This repeats for many rounds.

![How federated learning works](Resources/FL.png)

## Where it fits in a 6G network

![AI-native edge network architecture for 6G](Resources/architecture.png)

Our work sits in the middle layers: **edge devices** train locally (Layer 2), the **FL coordination layer** combines their updates (Layer 3), and the **AI control layer** decides who trains, when and how (Layer 4).

## Goal

Build a federated learning framework for 6G edge networks that reaches **high accuracy with minimal communication**, and compare it with standard FL algorithms on accuracy, communication cost, convergence speed, uneven data and devices dropping out.

## Our approach: HAFI-FL

**HAFI-FL** (Hierarchical Adaptive Federated Intelligence) adds a layer of **edge servers** between the devices and the cloud:

```mermaid
flowchart LR
    C1["Client 1"] --> E1["Edge server 1"]
    C2["Client 2"] --> E1
    C3["Client 3 ... 5"] --> E1
    C4["Client 16 ... 18"] --> E4["Edge server 4"]
    C5["Client 19"] --> E4
    C6["Client 20"] --> E4
    E1 -->|"1 combined update"| Cloud["Cloud server"]
    E4 -->|"1 combined update"| Cloud
    Cloud -.->|"new global model"| E1
    Cloud -.->|"new global model"| E4
```

1. **Clients** train on their own data and send their update to the nearest edge server.
2. Each **edge server** checks every update against the others. Clients whose updates agree with their peers build up a higher **reputation** and count more, so a broken or noisy client cannot drag the model down.
3. Each edge sends **one** combined update to the cloud, instead of every client sending its own.
4. **HAFI-FL TopK** goes further: only the 10% most important parts of each update are sent, and the rest is saved and sent in a later round (error feedback), so nothing is lost for good.

We compare it with **FedAvg** (the standard method, every client sends straight to the cloud), **FedAvg TopK**, **FedProx**, **SCAFFOLD** and **Personalized-FL (FedPer)**.

## How we simulate the network

We do not have a real 6G network, so everything runs as a **simulation in Python (NumPy)** on Kaggle. No real packets are sent. Instead, for every message we **calculate how long it would take** on a link with a given speed and delay, and decide whether it arrives in time.

### The setup

| Part | How it's simulated |
|---|---|
| **Clients** | 20 simulated devices, grouped under 4 edge servers (each edge gets a similar amount of data) |
| **Data on each device** | A real dataset is split across the 20 clients unevenly (a *Dirichlet* split), so each client sees mostly a few classes, like real devices do. 80% is used for training, 20% for checking. |
| **Model** | A small neural network (input → 64 hidden units → classes), written by hand in NumPy. For MNIST it has 50,890 weights. |
| **Message size** | Each weight is 32 bits, so a full MNIST update is **1.63 Mbit**. A TopK update sends 10% of the weights plus their positions, about **0.24 Mbit**. |
| **Client links** | Every round, each client gets a random **bandwidth** (5–20 Mbps) and **delay** (20–120 ms), so link quality changes from round to round |
| **Edge → cloud links** | Every round, each edge gets a random bandwidth (10–40 Mbps) and delay (10–60 ms) |
| **Devices going offline** | Every round, a random 20–30% of clients are switched off and do not take part |
| **Deadline** | Each round has a time limit (1000 ms by default). An update that would arrive later is thrown away. |

### The key formula

Every message's travel time is calculated as:

> **time = delay + message size ÷ bandwidth**

If the time is longer than the deadline, the message **misses the round** and is dropped. For example, a full MNIST update (1.63 Mbit) on a 2 Mbps link with 150 ms delay takes 150 + 815 = **965 ms**, which misses a 350 ms deadline. The same update compressed with TopK (0.24 Mbit) takes 150 + 122 = **272 ms** and arrives in time.

### One training round, step by step

1. **Who is online:** 20–30% of clients are randomly switched off this round.
2. **Local training:** every online client trains the current model on its own data for one pass.
3. **Upload:** each client's update is sent over its link. The simulator calculates its travel time and drops it if it misses the deadline.
4. **Combining:**
   - **FedAvg-style methods:** the cloud averages all updates that arrived, giving bigger clients more weight.
   - **HAFI-FL:** each edge waits only as long as it can afford. It keeps back enough time for its own upload to the cloud, so clients that arrive later are left out. If fewer than half of its clients arrived, the edge skips this round. Otherwise it combines the updates using data size × reputation, and sends **one** update to the cloud. The whole trip, from the slowest included client through the edge to the cloud, must fit inside the deadline.
5. **New model:** the cloud combines everything into the new global model and sends it back.
6. **Measure:** the new model is tested on held-out test data, and the simulator records accuracy, how much data was sent on each link, and how many updates missed the deadline.

This is repeated for **40 rounds** per training run, and every experiment is repeated with several random seeds.

### Keeping the comparison fair

- Within one seed, **every algorithm sees exactly the same** data split, the same clients switching off, and the same link speeds and delays in every round. The only difference is the algorithm.
- FedAvg sends one hop (client → cloud). HAFI-FL sends two hops (client → edge → cloud) and has to pay for the extra hop inside the **same** deadline.
- FedAvg TopK uses the same compression as HAFI-FL TopK, so the savings from compression are not wrongly credited to the edge layer.

### Testing harder conditions

The same simulator is reused with different settings:

| Test | What changes |
|---|---|
| **Network stress** | Slower links and shorter deadlines: *Nominal* (1000 ms), *Moderate* (350 ms), *Congested* (150 ms) |
| **Dropout** | 0% to 50% of clients offline every round |
| **Uneven data** | From very uneven to fairly even data across clients |
| **Mixed data types** | Some clients hold images, some heartbeat signals (ECG), some news text |

### Datasets

| Dataset | What it is |
|---|---|
| **MNIST** | Handwritten digits (0–9) |
| **Fashion-MNIST** | Pictures of clothes (10 types) |
| **ECG Heartbeat** | Heartbeat signals, 5 types, some of them rare and dangerous |
| **AG News** | News headlines in 4 topics |

## Results at a glance

- HAFI-FL reaches **the same accuracy as FedAvg** while sending **73% less data to the cloud** (96% less with TopK).
- On a busy network, HAFI-FL TopK keeps its accuracy while FedAvg drops 3–6 points, because its small updates still arrive in time.
- It is as robust as FedAvg when up to half of the devices go offline.

Full tables are in [`Worklet/README.md`](Worklet/README.md).

## Why we are trying RL

HAFI-FL works well, but it runs on **fixed rules**: always send 10% of each update, always sync with the cloud every round, always use every client. A real 6G network does not stay the same. Bandwidth, delay and device quality change all the time, and a fixed setting that suits a good network wastes data, while the same setting on a busy network misses deadlines or even collapses.

Writing a hand-made rule for every possible situation is not practical. Reinforcement learning lets the system **learn these decisions from experience** and adjust them round by round to the conditions it sees, which is exactly the "who trains, when and how" job of the AI control layer above. The RL experiments run on top of the **same simulator** described above.

So far, three RL agents running together send **about half the data** of plain HAFI-FL on busy networks, with the same or higher accuracy. Full tables are in [`RL/README.md`](RL/README.md).

## What's in this repo

| Folder | Contents |
|---|---|
| [`Worklet/`](Worklet/) | **The main worklet:** the simulator and HAFI-FL compared with FedAvg, FedProx, SCAFFOLD and personalized FL. See its [README](Worklet/README.md) for results. |
| [`RL/`](RL/) | RL agents added on top of HAFI-FL (compression, scheduling, adaptive communication, client selection). See its [README](RL/README.md) for results. |
| [`Resources/`](Resources/) | Presentation and diagrams |
| [`archive/`](archive/) | Older versions of the notebooks and earlier runs |
| [`RL/algo_comparison/`](RL/algo_comparison/) | **Branch `differentrlalgotest`:** DQN / DDQN / PPO / MAPPO compared on the four RL decisions, a final model with all four trained together, and a live browser demo. See its [README](RL/algo_comparison/README.md) and [RESULTS](RL/algo_comparison/RESULTS.md). |
| `run_on_kaggle.sh` | Pushes a notebook folder to Kaggle, waits for it and downloads the results |

### Running a notebook

The notebooks run on Kaggle with these datasets attached: `hojjatk/mnist-dataset`, `zalando-research/fashionmnist`, `shayanfazeli/heartbeat`, `amananandrai/ag-news-classification-dataset`. With the Kaggle CLI set up:

```bash
bash run_on_kaggle.sh Worklet                       # main worklet
bash run_on_kaggle.sh RL/communication/compression  # one of the RL studies
```

Results are downloaded into that folder's `results/`.
