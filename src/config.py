"""Experiment Configuration Dataclass & YAML Loaders."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    """Complete configuration for a DQN or DDQN experiment run."""

    # Environment & algorithm
    env_id: str = "CartPole-v1"
    algo: str = "ddqn"  # "dqn" (Slide 31 single-net) or "ddqn" (Slides 42-49 double-net)
    seed: int = 42

    # Training schedule
    num_episodes: int = 350

    # 5 Core Assignment Hyperparameters (Summary Item #8)
    gamma: float = 0.99          # 1. Discount Factor
    eps_decay: float = 2500.0    # 2. Epsilon Decay Rate (in environment steps)
    lr: float = 1e-3             # 3. NN Learning Rate
    memory_size: int = 20000     # 4. Replay Memory Size
    batch_size: int = 64         # 5. Learning Batch Size

    # Exploration bounds & network / target update settings (`06_Q_Learning.pdf` Slides 27-49)
    eps_start: float = 1.0
    eps_end: float = 0.02
    hidden_dim: int = 128
    target_update_mode: str = "soft"  # "soft" (Polyak tau, Slide 47 #2) or "hard" (Slide 47 #1)
    tau: float = 0.005
    target_update_freq: int = 200
    grad_clip_value: float | None = 100.0  # Slide 48 Clipped DDQN (`None` disables clipping)
    device: str = "cpu"

    # Weights & Biases & output paths
    wandb_project: str = "cmps458-assignment3-dqn"
    wandb_group: str | None = None
    wandb_mode: str = "auto"  # "auto", "online", "offline", or "disabled"
    run_name: str | None = None
    tags: list[str] | None = None
    checkpoints_dir: str = "checkpoints"
    results_dir: str = "results"

    def with_overrides(self, **kwargs: Any) -> "ExperimentConfig":
        """Return a new ExperimentConfig with specified fields updated."""
        valid = {k: v for k, v in kwargs.items() if v is not None or k in ("grad_clip_value", "wandb_group", "run_name", "tags")}
        return replace(self, **valid)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_baseline_config(
    env_id: str,
    algo: str = "ddqn",
    baselines_path: str | Path = "configs/baselines.yaml",
    **overrides: Any,
) -> ExperimentConfig:
    """Load the tuned baseline config for `env_id` and apply algorithm/CLI overrides."""
    data = load_yaml(baselines_path)
    env_cfg = dict(data.get(env_id, {}))
    env_cfg["env_id"] = env_id
    env_cfg["algo"] = algo.lower()

    # Follow `06_Q_Learning.pdf` Slide 31 vs Slide 48-49 defaults unless explicitly overridden:
    if env_cfg["algo"] == "dqn" and "grad_clip_value" not in overrides and "grad_clip_value" not in env_cfg:
        env_cfg["grad_clip_value"] = None

    cfg = ExperimentConfig(**env_cfg)
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    return cfg


def load_ablation_grid(
    env_id: str,
    ablations_path: str | Path = "configs/ablations.yaml",
) -> dict[str, list[float | int]]:
    """Load the 5-hyperparameter OFAT sweep values for `env_id`."""
    data = load_yaml(ablations_path)
    if env_id not in data:
        raise KeyError(f"Environment '{env_id}' not found in {ablations_path}")
    return dict(data[env_id])
