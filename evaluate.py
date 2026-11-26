"""Main CLI Script: Run 100 Greedy Test Episodes & RecordVideo on a Trained Checkpoint."""

from __future__ import annotations

import argparse

from src.plotting import plot_test_stability
from src.trainer import evaluate_agent, record_agent_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved DQN/DDQN checkpoint over N test episodes and optionally record video."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to saved `.pt` checkpoint file.",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Optional Gymnasium environment override (auto-detected from checkpoint metadata).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of greedy test episodes (Assignment Summary #7 requires 100).",
    )
    parser.add_argument("--seed", type=int, default=1000, help="Base seed for evaluation episodes.")
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Also record a compact `.mp4` clip via `RecordVideo`.",
    )
    parser.add_argument(
        "--video-episodes",
        type=int,
        default=1,
        help="Number of episodes to record when `--record-video` is passed (keep small!).",
    )
    parser.add_argument(
        "--save-plot",
        action="store_true",
        help="Save a stability figure to `charts/`.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_agent(
        agent_or_checkpoint=args.checkpoint,
        env_id=args.env,
        num_episodes=args.episodes,
        seed=args.seed,
    )
    print(
        f"\n[Evaluation Summary] {summary['env_id']} ({summary['algo'].upper()}) over {summary['num_episodes']} tests:\n"
        f"  Mean Duration : {summary['mean_duration']:.2f} ± {summary['std_duration']:.2f} steps "
        f"(min={summary['min_duration']}, max={summary['max_duration']})\n"
        f"  Mean Reward   : {summary['mean_reward']:.2f} ± {summary['std_reward']:.2f}\n"
        f"  Success Rate  : {summary['success_rate_pct']:.1f}%\n"
        f"  CSV Saved     : {summary['csv_path']}"
    )

    if args.save_plot:
        plot_test_stability(summary, save_dir="charts")
        print("[Evaluation] Saved stability chart to `charts/`.")

    if args.record_video:
        vid = record_agent_video(
            agent_or_checkpoint=args.checkpoint,
            env_id=summary["env_id"],
            num_episodes=args.video_episodes,
        )
        print(
            f"[RecordVideo] Recorded {len(vid['video_paths'])} file(s): "
            f"{vid['video_paths']} ({vid['total_size_kb']:.1f} KB)"
        )


if __name__ == "__main__":
    main()
