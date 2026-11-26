# CMPS458 Assignment 3: DQN & DDQN + Weights & Biases

PyTorch implementation of **Deep Q-Network (DQN)** and **Double Deep Q-Network (DDQN)** evaluated on classical Gymnasium environments (`CartPole-v1`, `Acrobot-v1`, `MountainCar-v0`), tracked with **Weights & Biases (W&B)**.

## Quick Start

### 1. Environment Setup (`uv`)
```powershell
uv sync --python 3.12
```

### 2. Authenticate Weights & Biases & Run Quickstart Demo
```powershell
uv run wandb login
uv run python scripts/wandb_quickstart.py
```

### 3. Run Interactive End-to-End Jupyter Notebook
Open **`notebooks/assignment3_dqn_ddqn.ipynb`** in VS Code / Antigravity / Jupyter Lab using the project `.venv` kernel, or launch:
```powershell
uv run jupyter notebook notebooks/assignment3_dqn_ddqn.ipynb
```
The notebook walks through every component (Environment inspection, W&B Quickstart, `DQN` network, `ReplayMemory`, `DQNAgent`, 5-Hyperparameter Ablations, DQN vs. DDQN Training, 100-Episode Stability Tests, Stats/Charts, and `RecordVideo` capture & playback).

### 4. CLI Usage (Optional Alternative to Notebook)
```powershell
# Train a single DQN or DDQN agent
uv run python train.py --env CartPole-v1 --algo ddqn

# Run the 5-hyperparameter OFAT ablations
uv run python scripts/run_ablations.py --env CartPole-v1

# Run head-to-head DQN vs. DDQN comparison
uv run python scripts/run_dqn_vs_ddqn.py --env CartPole-v1

# Evaluate a saved checkpoint over 100 test episodes + record video
uv run python evaluate.py --checkpoint checkpoints/CartPole-v1_ddqn_best.pt --episodes 100 --record-video
```

### 5. Run Automated Tests
```powershell
.\.agents\scripts\run_tests.ps1
```
