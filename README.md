# Federated Learning for AI-Native 6G Edge Networks

**Samsung PRISM worklet · Work-let area: 6G Edge AI**

## The problem

6G networks are expected to be **AI-native**: AI will be built into the network itself, so it can predict congestion, allocate resources, detect failures and adapt to users in real time. To do that, AI models have to be trained on data that is generated all over the network, by base stations, phones, IoT sensors, vehicles and drones.

That data cannot simply be collected in one place:

- **Privacy:** the data belongs to many users and many network operators.
- **Bandwidth:** sending all raw data to a central cloud uses a huge amount of network capacity.
- **Limited devices:** edge devices have little compute and bandwidth, so classical distributed training does not work.
- **Uneven data (non-IID):** every edge node sees a different mix of data, which makes a shared model learn slowly and badly.

## The idea: federated learning

In **federated learning (FL)**, the data never leaves the device. Each device trains a copy of the model on its own data and sends only the **model update** to a server. The server combines the updates into a better global model and sends it back. This repeats for many rounds.

![How federated learning works](Resources/FL.png)

## Where it fits in a 6G network

![AI-native edge network architecture for 6G](Resources/architecture.png)

Our work sits in the middle layers: **edge devices** train locally (Layer 2), the **FL coordination layer** combines their updates (Layer 3), and the **AI control layer** decides who trains, when and how (Layer 4).

## Goal

Build a federated learning framework for 6G edge networks that reaches **high accuracy with minimal communication**, and compare it with standard FL algorithms (FedAvg, FedProx, SCAFFOLD, personalized FL) on accuracy, communication cost, convergence speed, uneven data and devices dropping out.

Our framework is **HAFI-FL** (Hierarchical Adaptive Federated Intelligence). Clients send updates to a nearby edge server, each edge server combines them and sends one update to the cloud. This cuts the data sent to the cloud by 73–96% at the same accuracy as standard FedAvg.

## Why we are trying RL

HAFI-FL works well, but it runs on **fixed rules**: always send 10% of each update, always sync with the cloud every round, always use every client. A real 6G network does not stay the same. Bandwidth, delay and device quality change all the time, and a fixed setting that suits a good network wastes data, while the same setting on a busy network misses deadlines or even collapses.

Writing a hand-made rule for every possible situation is not practical. Reinforcement learning lets the system **learn these decisions from experience** and adjust them round by round to the conditions it sees, which is exactly the "who trains, when and how" job of the AI control layer above.

## What's in this repo

| Folder | Contents |
|---|---|
| [`Worklet/`](Worklet/) | **The main worklet:** HAFI-FL compared with FedAvg, FedProx, SCAFFOLD and personalized FL. See its [README](Worklet/README.md) for results. |
| [`RL/`](RL/) | RL agents added on top of HAFI-FL (compression, scheduling, adaptive communication, client selection). See its [README](RL/README.md) for results. |
| [`Resources/`](Resources/) | Presentation and diagrams |
| [`archive/`](archive/) | Older versions of the notebooks and earlier runs |
| `run_on_kaggle.sh` | Pushes a notebook folder to Kaggle, waits for it and downloads the results |
