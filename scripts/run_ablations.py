"""CLI Runner: 5-Hyperparameter One-Factor-At-A-Time (OFAT) Ablation Study."""

from __future__ import annotations

import argparse

from src.env_utils import CLASSIC_ENVIRONMENTS
from src.plotting import build_ablation_table, plot_hyperparameter_ablations
from src.trainer import run_hyperparameter_ablations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run controlled 5-hyperparameter ablations on one or all environments."
    )
    parser.add_argument(
        "--env",
        type=str,
        default="CartPole-v1",
        choices=[*CLASSIC_ENVIRONMENTS, "all"],
        help="Target environment or 'all'.",
    )
    parser.add_argument("--algo", type=str, default="ddqn", choices=["dqn", "ddqn"])
    parser.add_argument("--episodes", type=int, default=None, help="Optional episode count override.")
    parser.add_argument("--wandb-project", type=str, default="cmps458-assignment3-dqn")
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default="auto",
        choices=["auto", "online", "offline", "disabled"],
    )
    args = parser.parse_args()

    target_envs = list(CLASSIC_ENVIRONMENTS) if args.env == "all" else [args.env]
    for env_id in target_envs:
        summary = run_hyperparameter_ablations(
            env_id=env_id,
            algo=args.algo,
            wandb_project=args.wandb_project,
            wandb_mode=args.wandb_mode,
            num_episodes_override=args.episodes,
        )
        plot_hyperparameter_ablations(summary, save_dir="charts")
        df = build_ablation_table(summary)
        print(f"\n=== Best Hyperparameters Found for {env_id} ({args.algo.upper()}) ===")
        print(summary["best_hyperparams"])
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
