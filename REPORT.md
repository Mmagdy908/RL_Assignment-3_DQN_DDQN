# CMPS458: Reinforcement Learning — Assignment 3 Report

**DQN & Double DQN (DDQN) on Classical Control Environments with Weights & Biases**

**Names:** Belal Mohamed - Mohamed Magdy
**ID:** 1220042 - 1220021

> **Repository Artifacts:**
>
> - **Code & Notebook:** [`src/`](src/), [`configs/`](configs/), [`notebooks/assignment3_dqn_ddqn.ipynb`](notebooks/assignment3_dqn_ddqn.ipynb)
> - **Raw Logs & Tables:** [`results/`](results/)
> - **Recorded Videos (`RecordVideo`):**
>   - `CartPole-v1`: [DQN](videos/CartPole-v1/dqn/CartPole-v1_dqn_trained-episode-0.mp4) | [DDQN](videos/CartPole-v1/ddqn/CartPole-v1_ddqn_trained-episode-0.mp4)
>   - `Acrobot-v1`: [DQN](videos/Acrobot-v1/dqn/Acrobot-v1_dqn_trained-episode-0.mp4) | [DDQN](videos/Acrobot-v1/ddqn/Acrobot-v1_ddqn_trained-episode-0.mp4)
>   - `MountainCar-v0`: [DQN](videos/MountainCar-v0/dqn/MountainCar-v0_dqn_trained-episode-0.mp4) | [DDQN](videos/MountainCar-v0/ddqn/MountainCar-v0_ddqn_trained-episode-0.mp4)

---

## Question 1

**For each of the classical environments: What is the difference between DQN and DDQN in terms of training time and performance?**

### Artifacts — Quantitative Training Comparison

| Environment      | Algorithm | Best 20-Ep Return | Final 20-Ep Return | Final 20-Ep Duration | Mean Predicted Q | Training Time (s) | Throughput (steps/s) | Total Env Steps |
| :--------------- | :-------- | ----------------: | -----------------: | -------------------: | ---------------: | ----------------: | -------------------: | --------------: |
| `CartPole-v1`    | **DQN**   |             17.10 |               9.45 |                 9.45 |     1,354,689.57 |             21.63 |               167.19 |           3,616 |
| `CartPole-v1`    | **DDQN**  |            500.00 |              69.30 |                69.30 |            51.62 |            472.52 |               168.52 |          79,628 |
| `Acrobot-v1`     | **DQN**   |           -119.70 |            -145.90 |               146.90 |          -244.37 |            427.12 |               174.66 |          74,602 |
| `Acrobot-v1`     | **DDQN**  |            -77.80 |             -84.65 |                85.65 |           -47.42 |            267.07 |               163.72 |          43,726 |
| `MountainCar-v0` | **DQN**   |           -114.75 |            -138.45 |               138.45 |             0.88 |            341.88 |               277.82 |          94,981 |
| `MountainCar-v0` | **DDQN**  |           -104.95 |            -134.10 |               134.10 |           156.39 |            397.11 |               244.97 |          97,279 |

### 1.1 `CartPole-v1`

![CartPole-v1 DQN vs DDQN](charts/CartPole-v1_dqn_vs_ddqn.png)

**Answer:**

> In DQN, because the reward is 1 for each step the pole is held up, the agent kept collecting rewards and is affected by the noise of maximization bias leading to very poor performance and failing too early taking less training time.

> In DDQN, a separate target network with gradient clipping removed the maximization bias enabling the agent to manage keeping the pole for more time and getting more rewards.

### 1.2 `Acrobot-v1`

![Acrobot-v1 DQN vs DDQN](charts/Acrobot-v1_dqn_vs_ddqn.png)

**Answer:**

> In DQN, because the reward is -1 in every non-goal state, the agent took much more time collecting more negative rewards.

> In DDQN, due to the stabilized target network, the agent managed to reach goal earlier with better rewards scoring.

### 1.3 `MountainCar-v0`

![MountainCar-v0 DQN vs DDQN](charts/MountainCar-v0_dqn_vs_ddqn.png)

**Answer:**

> The performance was very close in both (-104.95 DDQN vs. -114.75 DQN) due to the lower complexity of the environment and 2D state space (position, velocity). The DDQN takes more time as it has more step time.

---

## Question 2

**For each of the classical environments: How stable are the trained agents? Show with test episode duration figures.**

### Artifacts — 100 Greedy Test Episodes Summary

| Environment      | Algorithm | Tests | Mean Duration | Std Duration | Median Duration | IQR Duration | Min Duration | Max Duration | Mean Reward | Success Rate (%) |
| :--------------- | :-------- | ----: | ------------: | -----------: | --------------: | -----------: | -----------: | -----------: | ----------: | ---------------: |
| `CartPole-v1`    | **DQN**   |   100 |          9.32 |        0.811 |             9.0 |          1.0 |            8 |           11 |        9.32 |             0.0% |
| `CartPole-v1`    | **DDQN**  |   100 |        500.00 |        0.000 |           500.0 |          0.0 |          500 |          500 |      500.00 |           100.0% |
| `Acrobot-v1`     | **DQN**   |   100 |        181.06 |       83.400 |           159.5 |         50.5 |          101 |          500 |     -180.09 |            97.0% |
| `Acrobot-v1`     | **DDQN**  |   100 |         85.43 |       25.404 |            81.0 |         15.0 |           63 |          273 |      -84.43 |           100.0% |
| `MountainCar-v0` | **DQN**   |   100 |        120.12 |       30.790 |           115.0 |         66.0 |           83 |          200 |     -120.12 |            99.0% |
| `MountainCar-v0` | **DDQN**  |   100 |        104.29 |       11.369 |           110.0 |         24.0 |           83 |          114 |     -104.29 |           100.0% |

### 2.1 `CartPole-v1`

![CartPole-v1 Stability](charts/CartPole-v1_stability_ddqn_dqn.png)

**Answer:**

> This is the most stable environment. This is because it has hard steps limit (500), so the DDQN agent managed to keep the pole up for all steps. On the other hand, the DQN fails fast making stable number of steps. (DDQN: 500.00 ± 0.00 steps, 100% success vs. DQN: 9.32 ± 0.81 steps, 0% success).

### 2.2 `Acrobot-v1`

![Acrobot-v1 Stability](charts/Acrobot-v1_stability_ddqn_dqn.png)

**Answer:**

> This is the least stable environment. This is due to its complex physics that any wrong action causing the arm to lose momentum requires starting from the beginning.(DDQN: 85.43 ± 25.40, 100% success vs. DQN: 181.06 ± 83.40, 97% success).

### 2.3 `MountainCar-v0`

![MountainCar-v0 Stability](charts/MountainCar-v0_stability_ddqn_dqn.png)

**Answer:**

> This one has an intermediate stability and this variance may be caused by its random starting position ([-0.6, -0.4]). (DDQN: 104.29 ± 11.37, 100% success vs DQN: 120.12 ± 30.79, IQR=66.0 vs. 24.0, 99% success)

---

## Question 3

**For each of the classical environments: What is the effect of each hyperparameter value on the RL training and performance?**

### 3.1 `CartPole-v1`

![CartPole-v1 Ablations](charts/CartPole-v1_ddqn_ablations.png)

| Hyperparameter                     |     Value | Baseline? | Best 20-Ep Return | Final 20-Ep Return | Final 20-Ep Duration |   Mean Q | Training Time (s) |
| :--------------------------------- | --------: | :-------: | ----------------: | -----------------: | -------------------: | -------: | ----------------: |
| Discount Factor (`gamma`)          |     `0.9` |           |            218.85 |             168.75 |               168.75 |   8.2643 |            305.49 |
| Discount Factor (`gamma`)          |    `0.99` |    Yes    |            426.05 |             426.05 |               426.05 |  36.4749 |            262.93 |
| Discount Factor (`gamma`)          |   `0.999` |           |            476.15 |             131.60 |               131.60 | 113.4008 |            371.99 |
| Epsilon Decay Rate (`eps_decay`)   |   `500.0` |           |            500.00 |             500.00 |               500.00 |  52.3320 |            669.83 |
| Epsilon Decay Rate (`eps_decay`)   |  `2500.0` |    Yes    |            426.05 |             426.05 |               426.05 |  36.4749 |            262.93 |
| Epsilon Decay Rate (`eps_decay`)   | `10000.0` |           |             43.60 |              43.60 |                43.60 |  20.9879 |             80.15 |
| NN Learning Rate (`lr`)            |  `0.0001` |           |            334.10 |             121.90 |               121.90 |  45.8634 |            457.31 |
| NN Learning Rate (`lr`)            |   `0.001` |    Yes    |            426.05 |             426.05 |               426.05 |  36.4749 |            262.93 |
| NN Learning Rate (`lr`)            |    `0.01` |           |            119.10 |              49.05 |                49.05 |  31.4673 |            170.62 |
| Replay Memory Size (`memory_size`) |    `2000` |           |            163.60 |             151.80 |               151.80 |  41.7676 |            157.54 |
| Replay Memory Size (`memory_size`) |   `20000` |    Yes    |            426.05 |             426.05 |               426.05 |  36.4749 |            262.93 |
| Replay Memory Size (`memory_size`) |  `100000` |           |            429.45 |             429.45 |               429.45 |  36.5579 |            154.14 |
| Learning Batch Size (`batch_size`) |      `32` |           |            500.00 |             117.30 |               117.30 |  53.5744 |            371.11 |
| Learning Batch Size (`batch_size`) |      `64` |    Yes    |            426.05 |             426.05 |               426.05 |  36.4749 |            262.93 |
| Learning Batch Size (`batch_size`) |     `256` |           |            451.10 |              97.10 |                97.10 |  44.8074 |            396.47 |

**Answer (`CartPole-v1`):**

- **Discount Factor (`gamma`):** 0.9 cares too little about future steps (218.85 peak / 168.75 final); 0.99 is steady (426.05); 0.999 makes Q-values grow too big (113.4) and drops at the end (476.15 to 131.60).
- **Epsilon Decay Rate (`eps_decay`):** Fast decay 500.0 reaches 500.00 and stays there; 2500.0 gets 426.05; 10000.0 stays random too long and fails (43.60).
- **NN Learning Rate (`lr`):** 0.0001 learns too slowly (121.90 final); 0.001 works best (426.05); 0.01 takes too big steps and fails (49.05 final).
- **Replay Memory Size (`memory_size`):** 2000 forgets old states too fast (163.60 peak); 20000 (426.05) and 100000 (429.45) keep enough history to stay stable.
- **Learning Batch Size (`batch_size`):** 32 (500.00 to 117.30) and 256 (451.10 to 97.10, slowest 396.5s) drop late in training; 64 stays steady (426.05).

---

### 3.2 `Acrobot-v1`

![Acrobot-v1 Ablations](charts/Acrobot-v1_ddqn_ablations.png)

| Hyperparameter                     |     Value | Baseline? | Best 20-Ep Return | Final 20-Ep Return | Final 20-Ep Duration |   Mean Q | Training Time (s) |
| :--------------------------------- | --------: | :-------: | ----------------: | -----------------: | -------------------: | -------: | ----------------: |
| Discount Factor (`gamma`)          |     `0.9` |           |           -158.25 |            -181.30 |               182.30 |  -9.4579 |            450.12 |
| Discount Factor (`gamma`)          |    `0.99` |    Yes    |            -76.35 |             -91.90 |                92.90 | -45.7306 |            251.61 |
| Discount Factor (`gamma`)          |   `0.999` |           |            -75.65 |             -80.20 |                81.20 | -72.7339 |            201.91 |
| Epsilon Decay Rate (`eps_decay`)   |  `1500.0` |           |            -77.05 |             -77.15 |                78.15 | -48.9204 |            202.90 |
| Epsilon Decay Rate (`eps_decay`)   |  `8000.0` |    Yes    |            -76.35 |             -91.90 |                92.90 | -45.7306 |            251.61 |
| Epsilon Decay Rate (`eps_decay`)   | `25000.0` |           |            -89.10 |            -100.90 |               101.90 | -57.0411 |            294.05 |
| NN Learning Rate (`lr`)            |  `0.0001` |           |            -83.95 |             -87.25 |                88.25 | -74.1587 |            262.17 |
| NN Learning Rate (`lr`)            |   `0.001` |    Yes    |            -76.35 |             -91.90 |                92.90 | -45.7306 |            251.61 |
| NN Learning Rate (`lr`)            |    `0.01` |           |           -500.00 |            -500.00 |               500.00 | -89.0265 |            849.05 |
| Replay Memory Size (`memory_size`) |    `2000` |           |            -82.05 |            -103.10 |               104.10 | -37.6442 |            218.68 |
| Replay Memory Size (`memory_size`) |   `20000` |    Yes    |            -76.35 |             -91.90 |                92.90 | -45.7306 |            251.61 |
| Replay Memory Size (`memory_size`) |  `100000` |           |            -80.50 |             -83.50 |                84.50 | -48.4734 |            197.82 |
| Learning Batch Size (`batch_size`) |      `32` |           |            -80.70 |             -80.70 |                81.70 | -54.3613 |            203.28 |
| Learning Batch Size (`batch_size`) |      `64` |    Yes    |            -76.35 |             -91.90 |                92.90 | -45.7306 |            251.61 |
| Learning Batch Size (`batch_size`) |     `256` |           |            -76.15 |             -81.45 |                82.45 | -37.1173 |            277.85 |

**Answer (`Acrobot-v1`):**

- **Discount Factor (`gamma`):** 0.9 does not look far enough ahead to build swings (-158.25 peak / -181.30 final); 0.99 (-76.35 peak) and 0.999 (-75.65 peak / -80.20 final) solve quickly.
- **Epsilon Decay Rate (`eps_decay`):** Fast decay 1500.0 finishes best (-77.15 final); 8000.0 peaks at -76.35; 25000.0 wastes steps on random moves (-100.90 final).
- **NN Learning Rate (`lr`):** 0.0001 (-87.25 final) and 0.001 (-76.35 peak) both learn well; 0.01 breaks training completely (-500.00, 849.05s).
- **Replay Memory Size (`memory_size`):** 2000 is slightly worse (-103.10 final); 20000 has the best peak (-76.35) and 100000 finishes steadiest (-83.50, 197.82s).
- **Learning Batch Size (`batch_size`):** All three solve (-80.70 to -76.15 peak); 32 (-80.70) and 256 (-81.45) end slightly better than 64 (-91.90), while 256 is slowest (277.85s).

---

### 3.3 `MountainCar-v0`

![MountainCar-v0 Ablations](charts/MountainCar-v0_ddqn_ablations.png)

| Hyperparameter                     |     Value | Baseline? | Best 20-Ep Return | Final 20-Ep Return | Final 20-Ep Duration |     Mean Q | Training Time (s) |
| :--------------------------------- | --------: | :-------: | ----------------: | -----------------: | -------------------: | ---------: | ----------------: |
| Discount Factor (`gamma`)          |     `0.9` |           |           -200.00 |            -200.00 |               200.00 |    -9.9136 |            480.51 |
| Discount Factor (`gamma`)          |    `0.99` |    Yes    |           -115.90 |            -126.90 |               126.90 |   -86.3693 |            448.09 |
| Discount Factor (`gamma`)          |   `0.999` |           |           -200.00 |            -200.00 |               200.00 |  -414.1486 |            492.58 |
| Epsilon Decay Rate (`eps_decay`)   |  `2000.0` |           |           -105.30 |            -137.10 |               137.10 |  2002.6715 |            392.63 |
| Epsilon Decay Rate (`eps_decay`)   | `12000.0` |    Yes    |           -115.90 |            -126.90 |               126.90 |   -86.3693 |            448.09 |
| Epsilon Decay Rate (`eps_decay`)   | `35000.0` |           |           -200.00 |            -200.00 |               200.00 |   -91.5839 |            463.41 |
| NN Learning Rate (`lr`)            |  `0.0001` |           |           -142.95 |            -143.85 |               143.85 |   -87.5247 |            456.97 |
| NN Learning Rate (`lr`)            |   `0.001` |    Yes    |           -115.90 |            -126.90 |               126.90 |   -86.3693 |            448.09 |
| NN Learning Rate (`lr`)            |    `0.01` |           |           -200.00 |            -200.00 |               200.00 |   -91.5512 |            467.85 |
| Replay Memory Size (`memory_size`) |    `2000` |           |           -198.70 |            -200.00 |               200.00 |   -91.3011 |            457.14 |
| Replay Memory Size (`memory_size`) |   `20000` |    Yes    |           -115.90 |            -126.90 |               126.90 |   -86.3693 |            448.09 |
| Replay Memory Size (`memory_size`) |  `100000` |           |           -106.50 |            -138.15 |               138.15 |   356.5612 |            378.16 |
| Learning Batch Size (`batch_size`) |      `32` |           |           -148.65 |            -169.60 |               169.60 |   -91.0227 |            423.41 |
| Learning Batch Size (`batch_size`) |      `64` |    Yes    |           -115.90 |            -126.90 |               126.90 |   -86.3693 |            448.09 |
| Learning Batch Size (`batch_size`) |     `256` |           |           -138.10 |            -149.35 |               149.35 | 47733.3948 |            578.24 |

**Answer (`MountainCar-v0`):**

- **Discount Factor (`gamma`):** Only 0.99 solves (-115.90 peak / -126.90 final); 0.9 (-200.00, too short-sighted) and 0.999 (-200.00, Mean Q -414.1) fail completely.
- **Epsilon Decay Rate (`eps_decay`):** 2000.0 peaks highest (-105.30) but Q-values drift up (2002.67); 12000.0 is steadiest (-126.90 final, Mean Q -86.37); 35000.0 fails (-200.00).
- **NN Learning Rate (`lr`):** 0.001 works best (-126.90 final); 0.0001 learns slower (-143.85); 0.01 fails completely (-200.00).
- **Replay Memory Size (`memory_size`):** 2000 fails (-200.00 final) because rare winning runs get pushed out; 20000 is steadiest (-126.90); 100000 peaks at -106.50 with high Q-values (356.56).
- **Learning Batch Size (`batch_size`):** 64 works best (-115.90 peak / -126.90 final); 32 is noisier (-169.60 final); 256 is slowest (578.24s) and Q-values blow up (47,733.39).

---

## Question 4

**For each of the classical environments: Explain from your point of view how well suited DQN/DDQN is to solve this problem.**

### 4.1 `CartPole-v1`

**Answer:**

- **Well suited for DDQN, risky for plain DQN:** Continuous 4D state and 2 discrete actions fit Q-learning well, and +1 per step gives clear feedback right away.
- **Limitation:** Plain DQN diverged (Mean Q 1.35 million, 0% test success), while DDQN reached 100% test success (500.0 steps) though late training still dipped (69.30 final 20-ep return).

### 4.2 `Acrobot-v1`

**Answer:**

- **Well suited for DDQN:** 6D continuous joint states and 3 discrete actions fit neural Q-networks well, and DDQN solved 100% of tests cleanly (85.43 mean steps).
- **Limitation:** Plain DQN was much noisier (83.40 std vs. 25.40 for DDQN) because complex double-pendulum swings need a stable target network.

### 4.3 `MountainCar-v0`

**Answer:**

- **Solvable, but least suited for DQN/DDQN:** Random epsilon-greedy moves left and right in the valley without reaching the flag, so 5 of 11 ablation runs got stuck at -200.00.
- **Better fit:** Even though tuned DDQN achieved 100% test success (104.29 mean steps), methods including n-step returns or unvisited states exploration may perform better
