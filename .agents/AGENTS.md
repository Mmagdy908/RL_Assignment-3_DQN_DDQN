# Project Rules & Architecture Guide (`.agents/AGENTS.md`)

## 1. Project Mission
CMPS458 Reinforcement Learning — Assignment 3: Implement **DQN** and **DDQN** in PyTorch following `06_Q_Learning.pdf` as the conceptual source of truth, train & evaluate on `CartPole-v1`, `Acrobot-v1`, and `MountainCar-v0`, track experiments with **Weights & Biases (W&B)**, run 100-episode stability tests, record compact agent videos via `RecordVideo`, and expose the full workflow in an interactive Jupyter Notebook.

---

## 2. Directory Layout
- `src/`
  - `models.py`: `DQN(nn.Module)` — 3-layer MLP (`obs_dim -> 128 -> 128 -> n_actions`, ReLU) from `06_Q_Learning.pdf` Slide 27.
  - `replay_buffer.py`: `Transition` & `ReplayMemory` (`deque(maxlen=capacity)`) from Slide 30, storing `next_state=None` strictly on `terminated=True` (never on `truncated=True`).
  - `agent.py`: `DQNAgent` supporting both Lecture **DQN** (Slides 26–31, 49: single `policy_net` + `SmoothL1Loss`) and **DDQN** (Slides 42–49: `policy_net` + `target_net`, decoupled action selection $a^* = \arg\max_{a'} Q_{\theta_1}(s', a')$ and evaluation $Q_{\theta_2}(s', a^*)$, Polyak soft update $\theta' \leftarrow \tau\theta + (1-\tau)\theta'$ or periodic hard copy, and `clip_grad_value_`).
  - `config.py`: `ExperimentConfig` dataclass + YAML configuration utilities.
  - `env_utils.py`: Seeding, Gymnasium environment creation, and storage-safe `RecordVideo` wrapping.
  - `trainer.py`: Training loop, 100-episode greedy test evaluator, OFAT hyperparameter ablation runner, and DQN-vs-DDQN comparison runner with W&B + local JSON/CSV logging.
  - `plotting.py`: Matplotlib/Seaborn visualization & summary table builders for training curves, Q-value maximization bias, 100-episode test durations, and hyperparameter ablations.
- `configs/`: `baselines.yaml` and `ablations.yaml`.
- `scripts/`: `wandb_quickstart.py`, `run_ablations.py`, `run_dqn_vs_ddqn.py`.
- `notebooks/`: `assignment3_dqn_ddqn.ipynb` — interactive end-to-end walkthrough & execution notebook.
- `tests/`: Automated `pytest` unit and integration smoke suites.
- `checkpoints/`, `results/`, `charts/`, `videos/`: Output artifact directories.

---

## 3. Source-of-Truth RL Invariants (`06_Q_Learning.pdf` + Fixes)
1. **Unmodified Rewards Only**: Never alter Gymnasium step rewards in `CartPole-v1`, `Acrobot-v1`, or `MountainCar-v0`.
2. **Fixes to Slide Code Flaws**:
   - *Slide 29 (`select_action`)*: Decay $\epsilon = \epsilon_{\text{end}} + (\epsilon_{\text{start}} - \epsilon_{\text{end}}) \exp(-\text{steps\_done} / \text{eps\_decay})$ using instance attribute `self.steps_done` (fixing the `episodes_done` vs `steps_done` global bug).
   - *Slide 30–31 (`ReplayMemory` & `Transition`)*: Concatenate sampled tensors properly and mask terminal states (`next_state is None` when `terminated=True`) while preserving bootstrapping when `truncated=True` and `terminated=False`.
   - *Slide 31 & 47 (`optimize_model`)*: Wrap target Q computations in `with torch.no_grad():` for valid semi-gradient TD updates.
   - *Slide 47–48 (DDQN `argmax`)*: Use `a_next = policy_net(non_final_next_states).argmax(dim=1, keepdim=True)` and `target_net(non_final_next_states).gather(1, a_next).squeeze(1)` (fixing the `.argmax(1)[0]` scalar-indexing crash).
3. **Toolchain**: Always run Python, tests, and scripts via `uv run ...` using the workspace `.venv`.
4. **Video Storage Discipline**: Record only 1–2 evaluation episodes per trained model so `videos/` stays lightweight for GitHub.

---

## 4. Multi-Agent Coordination
- **`rl-engineer`**: Core `src/` RL algorithms, Gymnasium wrappers, CLI scripts, and W&B logging.
- **`experiment-analyst`**: Config tuning (`configs/`), plotting (`src/plotting.py`), and Jupyter Notebook (`notebooks/assignment3_dqn_ddqn.ipynb`).
- **`qa-specialist`**: Unit and smoke testing (`tests/`) via `uv run pytest`, auditing math invariants and notebook readiness.
