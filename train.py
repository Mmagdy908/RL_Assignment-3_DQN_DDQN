"""Main CLI Script: Train a DQN or DDQN Agent in a Classical Gymnasium Environment."""

from __future__ import annotations

import argparse

from src.config import load_baseline_config
from src.env_utils import CLASSIC_ENVIRONMENTS
from src.trainer import evaluate_agent, record_agent_video, train_agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DQN or DDQN on CartPole-v1, Acrobot-v1, or MountainCar-v0."
    )
    parser.add_argument(
        "--env",
        type=str,
        default="CartPole-v1",
        choices=list(CLASSIC_ENVIRONMENTS),
        help="Classical Gymnasium environment ID.",
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="ddqn",
        choices=["dqn", "ddqn"],
        help="Algorithm variant ('dqn' single-net or 'ddqn' double-net).",
    )
    parser.add_argument(
        "--episodes", type=int, default=None, help="Number of training episodes."
    )
    parser.add_argument("--gamma", type=float, default=None, help="Discount factor.")
    parser.add_argument(
        "--eps-decay", type=float, default=None, help="Epsilon decay rate (steps)."
    )
    parser.add_argument(
        "--lr", type=float, default=None, help="Neural network learning rate."
    )
    parser.add_argument(
        "--memory-size", type=int, default=None, help="Replay memory capacity."
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--target-update-mode",
        type=str,
        choices=["soft", "hard"],
        default=None,
        help="Target network sync strategy for DDQN.",
    )
    parser.add_argument(
        "--tau", type=float, default=None, help="Polyak soft-update coefficient."
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="cmps458-assignment3-dqn",
        help="Weights & Biases project name.",
    )
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default="auto",
        choices=["auto", "online", "offline", "disabled"],
        help="Weights & Biases logging mode.",
    )
    parser.add_argument(
        "--run-name", type=str, default=None, help="Custom run identifier."
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=0,
        help="Optional number of greedy test episodes to run immediately after training.",
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Record 1 evaluation episode video using RecordVideo after training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_baseline_config(
        env_id=args.env,
        algo=args.algo,
        num_episodes=args.episodes,
        gamma=args.gamma,
        eps_decay=args.eps_decay,
        lr=args.lr,
        memory_size=args.memory_size,
        batch_size=args.batch_size,
        seed=args.seed,
        target_update_mode=args.target_update_mode,
        tau=args.tau,
        wandb_project=args.wandb_project,
        wandb_mode=args.wandb_mode,
        run_name=args.run_name,
    )

    result = train_agent(cfg)
    print(
        f"\n[Train Complete] {result['env_id']} ({result['algo'].upper()}) | "
        f"Best 20-ep Return: {result['best_moving_avg_reward_20']:.2f} | "
        f"Time: {result['training_time_sec']:.2f}s | "
        f"Checkpoint: {result['best_checkpoint_path']}"
    )

    if args.eval_episodes > 0:
        eval_res = evaluate_agent(
            result["best_checkpoint_path"],
            env_id=args.env,
            num_episodes=args.eval_episodes,
            wandb_project=args.wandb_project,
            wandb_mode=args.wandb_mode,
        )
        print(
            f"[Eval {args.eval_episodes} Tests] Mean Duration: {eval_res['mean_duration']:.2f} "
            f"± {eval_res['std_duration']:.2f} steps | Success Rate: {eval_res['success_rate_pct']:.1f}%"
        )

    if args.record_video:
        vid_res = record_agent_video(result["best_checkpoint_path"], env_id=args.env)
        print(
            f"[RecordVideo] Saved {vid_res['video_paths']} ({vid_res['total_size_kb']:.1f} KB)"
        )


if __name__ == "__main__":
    main()
