# Phase 1 & Phase 2 Task Checklist

## Phase 1: Workspace Bootstrapping, Environment Setup & W&B Quickstart
- [x] **Task 1.1 — Workspace Customizations (`.agents/`)**
  - [x] Create `.agents/AGENTS.md` with project structure, RL invariants, and coding standards
  - [x] Register specialized subagents (`rl-engineer`, `experiment-analyst`, `qa-specialist`)
  - [x] Create `.agents/scripts/run_tests.ps1` and `.agents/scripts/verify_env.ps1`
- [x] **Task 1.2 — Python Environment & Dependencies (`uv`)**
  - [x] Create `pyproject.toml` and initialize `.venv` via `uv sync --python 3.12`
  - [x] Install `torch`, `gymnasium[classic-control]`, `moviepy`, `wandb`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `pyyaml`, `jupyter`, `ipykernel`, `nbclient`, and `pytest`
  - [x] Register `cmps458-dqn` Jupyter kernel and scaffold output directories (`checkpoints/`, `results/`, `charts/`, `videos/`)
- [x] **Task 1.3 — W&B Quickstart Script & Environment Verification Tests**
  - [x] Implement `scripts/wandb_quickstart.py` (Assignment Summary #3)
  - [x] Create and pass `tests/test_env_setup.py`
- [x] **Task 1.4 — Git Setup**
  - [x] Create `.gitignore` and initialize Git repository

## Phase 2: Core DQN & DDQN Engine, Runners & Interactive Notebook
- [x] **Task 2.1 — Core Models & Replay Buffer (`06_Q_Learning.pdf` Slides 27 & 30)**
  - [x] Implement `DQN` in `src/models.py`
  - [x] Implement `Transition` & `ReplayMemory` in `src/replay_buffer.py` with `terminated` vs. `truncated` masking
- [x] **Task 2.2 — Unified `DQNAgent` (`06_Q_Learning.pdf` Slides 28–31 & 42–49)**
  - [x] Implement Lecture `dqn` and Clipped `ddqn` with exponential $\epsilon$-decay, Huber loss, `no_grad` targets, `argmax(dim=1, keepdim=True)` fix, Polyak/hard target sync, and checkpoint save/load
- [x] **Task 2.3 — Configurations, Trainers, Evaluators, `RecordVideo` & Plotting**
  - [x] Author `configs/baselines.yaml` and `configs/ablations.yaml` (all 5 required hyperparameters)
  - [x] Implement `src/env_utils.py`, `src/config.py`, `src/trainer.py`, and `src/plotting.py`
  - [x] Create CLI scripts (`train.py`, `evaluate.py`, `scripts/run_ablations.py`, `scripts/run_dqn_vs_ddqn.py`)
- [x] **Task 2.4 — End-to-End Jupyter Notebook & Verification Suite**
  - [x] Build `notebooks/assignment3_dqn_ddqn.ipynb` integrating every built module and leaving training, 100-test evaluation, stats/charts, and `RecordVideo` cells ready to execute
  - [x] Pass full `pytest` suite (`test_env_setup.py`, `test_models_and_buffer.py`, `test_agent_and_pipeline.py`, `test_notebook_readiness.py`)
  - [x] Commit clean Phase 1 & Phase 2 baseline to Git without running full Phase 3/4 experiments
