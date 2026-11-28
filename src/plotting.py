"""Visualization & Summary Statistics Utilities for Assignment 3.

Generates publication-ready figures and Pandas summary tables for:
- Classical environment RGB previews
- Question 1: DQN vs. DDQN training performance, wall-clock time & Q-value maximization bias
- Question 2: 100-test-episode duration trajectories & stability distributions
- Question 3: 5-hyperparameter OFAT ablation learning curves & best-setup rankings
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.env_utils import CLASSIC_ENVIRONMENTS, get_env_specs
from src.trainer import HYPERPARAM_LABELS

sns.set_theme(style="whitegrid", context="notebook", palette="deep")


def _load_if_path(obj: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(obj, (str, Path)):
        with Path(obj).open("r", encoding="utf-8") as f:
            return json.load(f)
    return obj


def plot_env_preview_grid(
    env_ids: Sequence[str] = CLASSIC_ENVIRONMENTS,
    seed: int = 42,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Render initial RGB frames and state/action specs for all 3 classical environments."""
    fig, axes = plt.subplots(1, len(env_ids), figsize=(5.2 * len(env_ids), 4.2))
    if len(env_ids) == 1:
        axes = [axes]

    for ax, env_id in zip(axes, env_ids):
        specs = get_env_specs(env_id)
        env = gym.make(env_id, render_mode="rgb_array")
        try:
            env.reset(seed=seed)
            frame = env.render()
        finally:
            env.close()

        ax.imshow(frame)
        ax.axis("off")
        ax.set_title(
            f"{env_id}\n"
            f"obs_dim={specs['n_observations']} | n_actions={specs['n_actions']} | "
            f"max_steps={specs['max_episode_steps']}",
            fontsize=11,
            fontweight="bold",
        )

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160, bbox_inches="tight")
    return fig


def plot_dqn_vs_ddqn(
    comparison: dict[str, Any] | str | Path,
    save_dir: str | Path | None = "charts",
) -> plt.Figure:
    """Plot DQN vs. DDQN learning curves, Q-value overestimation, and training time (Q1)."""
    comp = _load_if_path(comparison)
    env_id = comp["env_id"]
    dqn = comp["dqn"]
    ddqn = comp["ddqn"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    colors = {"DQN": "#d95f02", "DDQN": "#1b9e77"}

    # Panel 1: Episode rewards & 20-ep moving average
    ax0 = axes[0]
    for label, run in (("DQN", dqn), ("DDQN", ddqn)):
        ep = run["history"]["episode"]
        raw_r = run["history"]["episode_reward"]
        avg_r = run["history"]["moving_avg_reward_20"]
        ax0.plot(ep, raw_r, color=colors[label], alpha=0.20, linewidth=1.0)
        ax0.plot(
            ep, avg_r, color=colors[label], linewidth=2.3, label=f"{label} (20-ep avg)"
        )
    ax0.set_title(f"{env_id}: Training Return (DQN vs. DDQN)", fontweight="bold")
    ax0.set_xlabel("Episode")
    ax0.set_ylabel("Episode Return")
    ax0.legend()

    # Panel 2: Mean predicted Q-values (Maximization Bias — 06_Q_Learning.pdf Slides 33-45)
    ax1 = axes[1]
    for label, run in (("DQN", dqn), ("DDQN", ddqn)):
        ep = run["history"]["episode"]
        mean_q = run["history"]["mean_q"]
        ax1.plot(
            ep, mean_q, color=colors[label], linewidth=2.1, label=f"{label} Mean Q(s,a)"
        )
    ax1.set_title(
        f"{env_id}: Predicted Q-Values (Maximization Bias)", fontweight="bold"
    )
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Mean Batch Q(s, a)")
    ax1.legend()

    # Panel 3: Wall-clock training time & throughput
    ax2 = axes[2]
    algos = ["DQN", "DDQN"]
    times = [dqn["training_time_sec"], ddqn["training_time_sec"]]
    bars = ax2.bar(algos, times, color=[colors["DQN"], colors["DDQN"]], width=0.5)
    for bar, run in zip(bars, (dqn, ddqn)):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h,
            f"{h:.1f}s\n({run['steps_per_sec']:.0f} st/s)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax2.set_title(f"{env_id}: Wall-Clock Training Time", fontweight="bold")
    ax2.set_ylabel("Seconds")
    ax2.set_ylim(0, max(times) * 1.25 + 1e-3)

    fig.suptitle(
        f"Question 1 — DQN vs. DDQN Comparison on {env_id}",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()

    if save_dir is not None:
        out_path = Path(save_dir) / f"{env_id}_dqn_vs_ddqn.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
    return fig


def plot_test_stability(
    eval_summaries: Sequence[dict[str, Any] | str | Path] | dict[str, Any] | str | Path,
    save_dir: str | Path | None = "charts",
) -> plt.Figure:
    """Plot 100-test-episode durations and stability distributions (Summary #7 & Q2)."""
    if isinstance(eval_summaries, (dict, str, Path)):
        items = [_load_if_path(eval_summaries)]
    else:
        items = [_load_if_path(x) for x in eval_summaries]

    if not items:
        raise ValueError(
            "`eval_summaries` must contain at least one evaluation result."
        )

    env_id = items[0]["env_id"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    palette = sns.color_palette("Set2", n_colors=max(2, len(items)))

    # Panel 1: Episode duration trajectory across 100 tests
    ax0 = axes[0]
    records: list[dict[str, Any]] = []
    for idx, summary in enumerate(items):
        algo_label = summary["algo"].upper()
        durs = np.asarray(summary["durations"], dtype=np.float64)
        episodes = np.arange(1, len(durs) + 1)
        mean_d = float(durs.mean())
        std_d = float(durs.std())
        color = palette[idx]

        ax0.plot(
            episodes,
            durs,
            color=color,
            alpha=0.75,
            linewidth=1.5,
            marker="o",
            markersize=3,
            label=f"{algo_label} (mean={mean_d:.1f} ± {std_d:.1f})",
        )
        ax0.axhline(mean_d, color=color, linestyle="--", linewidth=1.4)
        ax0.fill_between(
            episodes,
            mean_d - std_d,
            mean_d + std_d,
            color=color,
            alpha=0.15,
        )
        for ep_i, d_val in zip(episodes, durs):
            records.append(
                {
                    "Algorithm": algo_label,
                    "Episode": int(ep_i),
                    "Duration": float(d_val),
                }
            )

    ax0.set_title(
        f"{env_id}: Test Episode Duration Across {len(items[0]['durations'])} Episodes",
        fontweight="bold",
    )
    ax0.set_xlabel("Test Episode Index")
    ax0.set_ylabel("Episode Duration (Steps)")
    ax0.legend()

    # Panel 2: Boxplot + jittered strip distribution of durations
    ax1 = axes[1]
    df_plot = pd.DataFrame(records)
    sns.boxplot(
        data=df_plot,
        x="Algorithm",
        y="Duration",
        hue="Algorithm",
        ax=ax1,
        width=0.4,
        palette=list(palette[: len(items)]),
        legend=False,
    )
    sns.stripplot(
        data=df_plot,
        x="Algorithm",
        y="Duration",
        color="#222222",
        alpha=0.45,
        size=4,
        jitter=0.15,
        ax=ax1,
    )
    ax1.set_title(
        f"{env_id}: Test Episode Duration Spread & Stability", fontweight="bold"
    )
    ax1.set_xlabel("Trained Agent")
    ax1.set_ylabel("Episode Duration (Steps)")

    fig.suptitle(
        f"Question 2 — Agent Stability Over {len(items[0]['durations'])} Greedy Test Episodes ({env_id})",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()

    if save_dir is not None:
        suffix = "_".join(s["algo"] for s in items)
        out_path = Path(save_dir) / f"{env_id}_stability_{suffix}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
    return fig


def plot_hyperparameter_ablations(
    ablation_summary: dict[str, Any] | str | Path,
    save_dir: str | Path | None = "charts",
) -> plt.Figure:
    """Plot 5-hyperparameter OFAT learning curves and peak performance bars (Summary #8 & Q3)."""
    ablation = _load_if_path(ablation_summary)
    env_id = ablation["env_id"]
    algo = ablation["algo"].upper()
    sweeps = ablation["sweeps_by_param"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    flat_axes = axes.flatten()

    best_bars_labels: list[str] = []
    best_bars_scores: list[float] = []

    for idx, (param_name, runs) in enumerate(sweeps.items()):
        ax = flat_axes[idx]
        pretty_title = HYPERPARAM_LABELS.get(param_name, param_name)

        for run in runs:
            val = run["swept_value"]
            tag = f"{param_name}={val}" + (" (base)" if run.get("is_baseline") else "")
            ep = run["history"]["episode"]
            avg_r = run["history"]["moving_avg_reward_20"]
            lw = 2.5 if run.get("is_baseline") else 1.9
            ls = "-" if run.get("is_baseline") else "--"
            ax.plot(ep, avg_r, linewidth=lw, linestyle=ls, label=tag)

        best_run = max(
            runs,
            key=lambda r: (
                r["final_moving_avg_reward_20"],
                r["best_moving_avg_reward_20"],
            ),
        )
        best_bars_labels.append(f"{param_name}\n({best_run['swept_value']})")
        best_bars_scores.append(float(best_run["final_moving_avg_reward_20"]))

        ax.set_title(pretty_title, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.set_ylabel("20-Ep Moving Avg Return")
        ax.legend(fontsize=9)

    # 6th subplot: Summary of best value per hyperparameter
    ax_summary = flat_axes[5]
    bars = ax_summary.bar(
        best_bars_labels,
        best_bars_scores,
        color=sns.color_palette("viridis", n_colors=len(best_bars_labels)),
    )
    for bar in bars:
        h = bar.get_height()
        ax_summary.text(
            bar.get_x() + bar.get_width() / 2.0,
            h,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax_summary.set_title(
        "Best Value Sustained Return per Hyperparameter", fontweight="bold"
    )
    ax_summary.set_ylabel("Final 20-Ep Moving Avg Return")

    fig.suptitle(
        f"Question 3 — Hyperparameter Sensitivity Study on {env_id} ({algo})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    if save_dir is not None:
        out_path = Path(save_dir) / f"{env_id}_{ablation['algo']}_ablations.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
    return fig


def build_dqn_vs_ddqn_table(
    comparisons: Sequence[dict[str, Any] | str | Path],
) -> pd.DataFrame:
    """Create a clean comparison DataFrame across environments for Question 1."""
    rows: list[dict[str, Any]] = []
    for item in comparisons:
        comp = _load_if_path(item)
        for algo_key in ("dqn", "ddqn"):
            r = comp[algo_key]
            rows.append(
                {
                    "Environment": comp["env_id"],
                    "Algorithm": algo_key.upper(),
                    "Best 20-Ep Return": r["best_moving_avg_reward_20"],
                    "Final 20-Ep Return": r["final_moving_avg_reward_20"],
                    "Final 20-Ep Duration": r["final_moving_avg_duration_20"],
                    "Mean Predicted Q": r["overall_mean_q"],
                    "Training Time (s)": r["training_time_sec"],
                    "Throughput (steps/s)": r["steps_per_sec"],
                    "Total Env Steps": r["total_env_steps"],
                }
            )
    return pd.DataFrame(rows)


def build_stability_table(
    eval_summaries: Sequence[dict[str, Any] | str | Path],
) -> pd.DataFrame:
    """Create a 100-episode test duration & stability DataFrame for Question 2."""
    rows: list[dict[str, Any]] = []
    for item in eval_summaries:
        s = _load_if_path(item)
        rows.append(
            {
                "Environment": s["env_id"],
                "Algorithm": s["algo"].upper(),
                "Tests": s["num_episodes"],
                "Mean Duration": s["mean_duration"],
                "Std Duration": s["std_duration"],
                "Median Duration": s["median_duration"],
                "IQR Duration": s["iqr_duration"],
                "Min Duration": s["min_duration"],
                "Max Duration": s["max_duration"],
                "Mean Reward": s["mean_reward"],
                "Success Rate (%)": s["success_rate_pct"],
            }
        )
    return pd.DataFrame(rows)


def build_ablation_table(ablation_summary: dict[str, Any] | str | Path) -> pd.DataFrame:
    """Tabulate every swept hyperparameter value and its training metrics for Question 3."""
    ablation = _load_if_path(ablation_summary)
    rows: list[dict[str, Any]] = []
    for param_name, runs in ablation["sweeps_by_param"].items():
        for r in runs:
            rows.append(
                {
                    "Environment": ablation["env_id"],
                    "Hyperparameter": HYPERPARAM_LABELS.get(param_name, param_name),
                    "Value": r["swept_value"],
                    "Baseline?": bool(r.get("is_baseline", False)),
                    "Best 20-Ep Return": r["best_moving_avg_reward_20"],
                    "Final 20-Ep Return": r["final_moving_avg_reward_20"],
                    "Final 20-Ep Duration": r["final_moving_avg_duration_20"],
                    "Mean Q": r["overall_mean_q"],
                    "Training Time (s)": r["training_time_sec"],
                }
            )
    return pd.DataFrame(rows)
