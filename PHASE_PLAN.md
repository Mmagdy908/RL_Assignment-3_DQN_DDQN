# Phase 1 & Phase 2 Implementation Plan (`COMPLETED` — Ready for Phase 3 Training)

## 1. Completed Scope (Phases 1 & 2)
1. **Workspace & Toolchain Bootstrap (Phase 1)**:
   - Reproducible Python 3.12 `.venv` managed by `uv` (`pyproject.toml` + `uv.lock`).
   - Registered Jupyter kernelspec `cmps458-dqn` (`Python 3.12 (CMPS458 DQN)`).
   - Configured `.agents/AGENTS.md`, specialized subagents (`rl-engineer`, `experiment-analyst`, `qa-specialist`), PowerShell scripts (`.agents/scripts/`), `.gitignore`, and Git repository.
   - Implemented & verified `scripts/wandb_quickstart.py`.
2. **Core DQN & DDQN Engine (`06_Q_Learning.pdf` Source of Truth — Phase 2)**:
   - `src/models.py`: 3-layer `DQN` MLP (`obs_dim -> 128 -> 128 -> n_actions`, ReLU) matching Slide 27.
   - `src/replay_buffer.py`: `Transition` & `ReplayMemory` matching Slide 30, masking `next_state=None` strictly on `terminated=True` while preserving bootstrapping on time-limit `truncated=True`.
   - `src/agent.py`: Unified `DQNAgent` implementing:
     - Lecture **DQN** (`algo="dqn"`, Slides 26–31, 49): single `policy_net` + `SmoothL1Loss` + `torch.no_grad()` target fix.
     - Lecture **DDQN** (`algo="ddqn"`, Slides 42–49): dual networks (`policy_net` + `target_net`), decoupled Double Q-learning target (`argmax(dim=1, keepdim=True)` + `gather`), Polyak soft update ($\tau$) or periodic hard copy, and `clip_grad_value_(..., 100)`.
   - `src/env_utils.py`, `src/config.py`, `src/trainer.py`, `src/plotting.py`, and CLI scripts (`train.py`, `evaluate.py`, `scripts/run_ablations.py`, `scripts/run_dqn_vs_ddqn.py`).
3. **End-to-End Interactive Jupyter Notebook (`notebooks/assignment3_dqn_ddqn.ipynb`)**:
   - Parts 0, 2, 3, and 4 pre-verified with live component inspection outputs.
   - Parts 1 & 5–9 left clean and ready for W&B login, training ablations, training DQN vs. DDQN, running 100 test episodes, viewing stats/charts, and recording/playing `RecordVideo` `.mp4` clips.

---

## 2. Next Phase Handoff (Phase 3 & 4 Execution)
1. Authenticate W&B once (`uv run wandb login` or uncomment `wandb.login()` in Notebook Part 1).
2. Run Notebook **Part 5** (5-hyperparameter OFAT ablations) and **Part 6** (DQN vs. DDQN comparison).
3. Run Notebook **Part 7** (100-episode test evaluation), **Part 8** (stats & charts), and **Part 9** (`RecordVideo`).
