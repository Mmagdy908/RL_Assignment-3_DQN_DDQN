# CMPS458 Assignment 3 — Project Roadmap (DQN & DDQN + Weights & Biases)

## Project Overview
Implement **Deep Q-Network (DQN)** and **Double Deep Q-Network (DDQN)** agents in **PyTorch** following `06_Q_Learning.pdf` as source of truth, train and evaluate them across three classical control Gymnasium environments (`CartPole-v1`, `Acrobot-v1`, `MountainCar-v0`) using unmodified environment rewards, track all experiments with **Weights & Biases (W&B)**, study 5 core hyperparameters via controlled one-factor-at-a-time (OFAT) ablations, evaluate stability over 100 test episodes per environment, capture agent videos via `RecordVideo`, and run/present everything through an interactive **Jupyter Notebook** and **Report**.

---

## Architecture & Repository Layout

```text
assignment 3/
├── .agents/
│   ├── ROADMAP.md                      # Master phased development roadmap
│   ├── AGENTS.md                       # Project rules, conventions & multi-agent coordination
│   └── scripts/                        # Helper PowerShell automation scripts (run_tests.ps1, etc.)
├── configs/
│   ├── baselines.yaml                  # Tuned baseline hyperparameters per environment
│   └── ablations.yaml                  # 5-hyperparameter OFAT sweep definitions per environment
├── src/
│   ├── __init__.py
│   ├── models.py                       # PyTorch MLP Q-Network (`06_Q_Learning.pdf` Slide 27)
│   ├── replay_buffer.py                # ReplayMemory (`06_Q_Learning.pdf` Slide 30 + terminated mask)
│   ├── agent.py                        # Unified DQN & DDQN agent (Slides 28-31 & 42-49)
│   ├── config.py                       # ExperimentConfig dataclass & YAML loaders
│   ├── env_utils.py                    # Gymnasium factory, seeding & storage-safe RecordVideo
│   ├── trainer.py                      # Training, 100-test evaluation, ablations & video capture
│   └── plotting.py                     # Matplotlib/Seaborn charts & Pandas stats tables
├── scripts/
│   ├── wandb_quickstart.py             # Summary #3: W&B Quickstart verification demo
│   ├── run_ablations.py                # Summary #8: Automated 5-hyperparameter OFAT CLI runner
│   └── run_dqn_vs_ddqn.py              # Summary #6 & Q1: Head-to-head DQN vs DDQN CLI runner
├── notebooks/
│   └── assignment3_dqn_ddqn.ipynb      # Interactive end-to-end walkthrough, training, stats & videos
├── tests/
│   ├── test_env_setup.py               # Toolchain, Gymnasium, RecordVideo & W&B Quickstart tests
│   ├── test_models_and_buffer.py       # QNetwork & ReplayMemory unit tests
│   ├── test_agent_and_pipeline.py      # DQN vs DDQN Bellman math, Polyak, trainer & plotting tests
│   └── test_notebook_readiness.py      # End-to-end Jupyter Notebook compilation & execution test
├── checkpoints/                        # Saved best/final model weights (.pt) per env & algorithm
├── results/                            # Local JSON/CSV summaries & 100-episode test duration logs
├── charts/                             # Exported W&B & Matplotlib figures for the repo & report
├── videos/                             # Compact RecordVideo .mp4 clips (1 episode per trained agent)
├── train.py                            # Main CLI entry point for training a single DQN/DDQN run
├── evaluate.py                         # Main CLI entry point for 100-episode evaluation + video
├── PHASE_PLAN.md                       # Active phase technical plan
├── PHASE_TASKS.md                      # Active phase granular task checklist
└── pyproject.toml                      # uv-managed Python dependencies & pytest config
```

---

## Phased Development Lifecycle

### Phase 1: Workspace Bootstrapping, Environment Setup & W&B Quickstart `[COMPLETED]`
- Initialized `.agents/AGENTS.md`, specialized subagents, and helper scripts.
- Created local Python 3.12 `.venv` via `uv`, registered the `cmps458-dqn` Jupyter kernel, initialized Git + `.gitignore`, and verified PyTorch, Gymnasium (`classic-control`), `RecordVideo`, and `scripts/wandb_quickstart.py`.

### Phase 2: Core DQN & DDQN Engine, Runners & Interactive Notebook `[COMPLETED]`
- Implemented `DQN`, `ReplayMemory`, `DQNAgent` (`dqn` & `ddqn` anchored to `06_Q_Learning.pdf` with all slide pseudocode bugs fixed), `env_utils`, `config`, `trainer`, `plotting`, CLI scripts (`train.py`, `evaluate.py`, `scripts/run_ablations.py`, `scripts/run_dqn_vs_ddqn.py`), and `notebooks/assignment3_dqn_ddqn.ipynb`.
- Verified with full `pytest` unit, mathematical TD-target, and isolated end-to-end notebook execution tests, stopping cleanly at the threshold of full training/testing/stats runs.

### Phase 3: Hyperparameter Ablations & DQN vs. DDQN Training (W&B Tracked) `[NEXT — READY TO RUN]`
- Authenticate W&B (`uv run wandb login` or Part 1 of the notebook) and execute Part 5 (5-hyperparameter OFAT ablations) and Part 6 (DQN vs. DDQN head-to-head training) across `CartPole-v1`, `Acrobot-v1`, and `MountainCar-v0`.

### Phase 4: 100-Episode Stability Evaluation & `RecordVideo` Capture `[READY IN NOTEBOOK PARTS 7 & 9]`
- Execute Part 7 (100 greedy test episodes per trained agent) and Part 9 (`RecordVideo` capture & inline playback).

### Phase 5: W&B Charts, Report Answers & Final Deliverables `[PENDING TRAINING OUTPUTS]`
- Execute Part 8 to export all summary tables & charts (`charts/`), author `REPORT.md` answering Questions 1–4 per environment, and prepare `submission.txt`.
