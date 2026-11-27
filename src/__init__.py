"""CMPS458 Assignment 3 — Modular PyTorch DQN & DDQN Package."""

from src.agent import DQNAgent
from src.config import ExperimentConfig, load_ablation_grid, load_baseline_config
from src.env_utils import (
    CLASSIC_ENVIRONMENTS,
    get_env_specs,
    make_env,
    set_global_seeds,
)
from src.models import DQN
from src.plotting import (
    build_ablation_table,
    build_dqn_vs_ddqn_table,
    build_stability_table,
    plot_dqn_vs_ddqn,
    plot_env_preview_grid,
    plot_hyperparameter_ablations,
    plot_test_stability,
)
from src.replay_buffer import ReplayMemory, Transition
from src.trainer import (
    evaluate_agent,
    record_agent_video,
    resolve_wandb_mode,
    run_dqn_vs_ddqn,
    run_hyperparameter_ablations,
    train_agent,
)

__all__ = [
    "CLASSIC_ENVIRONMENTS",
    "DQN",
    "DQNAgent",
    "ExperimentConfig",
    "ReplayMemory",
    "Transition",
    "build_ablation_table",
    "build_dqn_vs_ddqn_table",
    "build_stability_table",
    "evaluate_agent",
    "get_env_specs",
    "load_ablation_grid",
    "load_baseline_config",
    "make_env",
    "plot_dqn_vs_ddqn",
    "plot_env_preview_grid",
    "plot_hyperparameter_ablations",
    "plot_test_stability",
    "record_agent_video",
    "resolve_wandb_mode",
    "run_dqn_vs_ddqn",
    "run_hyperparameter_ablations",
    "set_global_seeds",
    "train_agent",
]
