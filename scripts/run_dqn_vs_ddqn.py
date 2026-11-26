"""CLI Runner: Head-to-Head DQN vs. DDQN Comparison Across Classical Environments."""

from __future__ import annotations

import argparse

from src.env_utils import CLASSIC_ENVIRONMENTS
from src.plotting import build_dqn_vs_ddqn_table, plot_dqn_vs_ddqn
from src.trainer import run_dqn_vs_ddqn


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare DQN vs. DDQN under identical settings."
    )
    parser.add_argument(
        "--env",
        type=str,
        default="CartPole-v1",
        choices=[*CLASSIC_ENVIRONMENTS, "all"],
        help="Target environment or 'all'.",
    )
    parser.add_argument("--episodes", type=int, default=None, help="Optional episode count override.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", type=str, default="cmps458-assignment3-dqn")
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default="auto",
        choices=["auto", "online", "offline", "disabled"],
    )
    args = parser.parse_args()

    overrides = {"num_episodes": args.episodes} if args.episodes is not None else None
    target_envs = list(CLASSIC_ENVIRONMENTS) if args.env == "all" else [args.env]

    comparisons = []
    for env_id in target_envs:
        comp = run_dqn_vs_ddqn(
            env_id=env_id,
            hyperparam_overrides=overrides,
            wandb_project=args.wandb_project,
            wandb_mode=args.wandb_mode,
            seed=args.seed,
        )
        plot_dqn_vs_ddqn(comp, save_dir="charts")
        comparisons.append(comp)

    df = build_dqn_vs_ddqn_table(comparisons)
    print("\n=== DQN vs. DDQN Head-to-Head Summary ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
