"""Training, 100-Episode Evaluation, RecordVideo Capture & Experiment Suites.

Implements:
- `train_agent`: Trains DQN or DDQN with Weights & Biases + local JSON tracking.
- `evaluate_agent`: Runs 100 greedy test episodes and tracks episode durations.
- `record_agent_video`: Records compact `.mp4` clips via `RecordVideo`.
- `run_hyperparameter_ablations`: Controlled 5-hyperparameter OFAT study.
- `run_dqn_vs_ddqn`: Head-to-head DQN vs. DDQN benchmark.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import wandb
from scripts.wandb_quickstart import is_wandb_authenticated
from src.agent import DQNAgent
from src.config import ExperimentConfig, load_ablation_grid, load_baseline_config
from src.env_utils import get_env_specs, make_env, set_global_seeds

HYPERPARAM_LABELS: dict[str, str] = {
    "gamma": "Discount Factor (gamma)",
    "eps_decay": "Epsilon Decay Rate (steps)",
    "lr": "NN Learning Rate (lr)",
    "memory_size": "Replay Memory Size",
    "batch_size": "Learning Batch Size",
}


def resolve_wandb_mode(mode: str) -> str:
    """Resolve 'auto' to 'online' when authenticated or 'offline' otherwise."""
    m = mode.lower().strip()
    if m == "auto":
        return "online" if is_wandb_authenticated() else "offline"
    if m not in ("online", "offline", "disabled"):
        raise ValueError(f"Unsupported wandb_mode '{mode}'.")
    return m


def _build_run_slug(config: ExperimentConfig) -> str:
    if config.run_name:
        safe = "".join(
            ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_"
            for ch in config.run_name
        )
        return safe
    return f"{config.env_id}_{config.algo}_seed{config.seed}"


def _is_episode_success(
    env_id: str, terminated: bool, truncated: bool, duration: int
) -> bool:
    """Determine whether an episode solved the task under standard classic-control rules."""
    if env_id.startswith("CartPole"):
        # Surviving the full 500-step horizon (truncated without falling) is optimal
        return (not terminated and truncated) or duration >= 475
    # In Acrobot-v1 and MountainCar-v0, reaching the goal triggers terminated=True before cutoff
    return bool(terminated)


def train_agent(
    config: ExperimentConfig,
    progress_bar: bool = True,
) -> dict[str, Any]:
    """Train a DQN or DDQN agent and log metrics to Weights & Biases + local JSON."""
    set_global_seeds(config.seed)
    specs = get_env_specs(config.env_id)
    n_observations = int(specs["n_observations"])
    n_actions = int(specs["n_actions"])

    run_slug = _build_run_slug(config)
    checkpoints_dir = Path(config.checkpoints_dir)
    results_dir = Path(config.results_dir)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = checkpoints_dir / f"{run_slug}_best.pt"
    final_ckpt_path = checkpoints_dir / f"{run_slug}_final.pt"
    history_json_path = results_dir / f"{run_slug}_train.json"

    agent = DQNAgent(
        n_observations=n_observations,
        n_actions=n_actions,
        algo=config.algo,
        gamma=config.gamma,
        lr=config.lr,
        eps_start=config.eps_start,
        eps_end=config.eps_end,
        eps_decay=config.eps_decay,
        memory_size=config.memory_size,
        batch_size=config.batch_size,
        hidden_dim=config.hidden_dim,
        target_update_mode=config.target_update_mode,
        tau=config.tau,
        target_update_freq=config.target_update_freq,
        grad_clip_value=config.grad_clip_value,
        device=config.device,
        seed=config.seed,
    )

    wb_mode = resolve_wandb_mode(config.wandb_mode)
    wb_run = None
    if wb_mode != "disabled":
        wb_run = wandb.init(
            project=config.wandb_project,
            group=config.wandb_group,
            name=run_slug,
            tags=config.tags or [config.env_id, config.algo.upper()],
            config=config.to_dict(),
            mode=wb_mode,
            reinit=True,
        )

    env = make_env(config.env_id, seed=config.seed)

    episode_rewards: list[float] = []
    episode_durations: list[int] = []
    moving_avg_rewards: list[float] = []
    moving_avg_durations: list[float] = []
    episode_losses: list[float] = []
    episode_mean_qs: list[float] = []
    episode_max_qs: list[float] = []
    episode_epsilons: list[float] = []

    best_moving_avg_reward = -float("inf")
    start_time = time.perf_counter()

    iterator = range(1, config.num_episodes + 1)
    if progress_bar:
        iterator = tqdm(
            iterator,
            desc=f"Train {config.env_id} [{config.algo.upper()}]",
            leave=True,
        )

    try:
        for episode_idx in iterator:
            if episode_idx == 1:
                state, _ = env.reset(seed=config.seed)
            else:
                state, _ = env.reset()

            ep_reward = 0.0
            ep_steps = 0
            step_losses: list[float] = []
            step_mean_qs: list[float] = []
            step_max_qs: list[float] = []
            done = False

            while not done:
                action = agent.select_action(state, eval_mode=False)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)

                # Store transition: mask next_state ONLY on terminated=True (never truncated=True)
                agent.push_transition(
                    state=state,
                    action=action,
                    next_state=next_state,
                    reward=float(reward),
                    terminated=bool(terminated),
                )

                opt_stats = agent.optimize_model()
                if opt_stats is not None:
                    step_losses.append(opt_stats["loss"])
                    step_mean_qs.append(opt_stats["mean_q"])
                    step_max_qs.append(opt_stats["max_q"])

                state = next_state
                ep_reward += float(reward)
                ep_steps += 1

            episode_rewards.append(ep_reward)
            episode_durations.append(ep_steps)

            window = min(20, len(episode_rewards))
            avg_rew_20 = float(np.mean(episode_rewards[-window:]))
            avg_dur_20 = float(np.mean(episode_durations[-window:]))
            moving_avg_rewards.append(avg_rew_20)
            moving_avg_durations.append(avg_dur_20)

            mean_loss = float(np.mean(step_losses)) if step_losses else 0.0
            mean_q = float(np.mean(step_mean_qs)) if step_mean_qs else 0.0
            max_q = float(np.max(step_max_qs)) if step_max_qs else 0.0
            eps_now = float(agent.current_epsilon)

            episode_losses.append(mean_loss)
            episode_mean_qs.append(mean_q)
            episode_max_qs.append(max_q)
            episode_epsilons.append(eps_now)

            # Save best rolling-average model checkpoint (once warmup window is informative)
            min_ep_for_best = min(20, config.num_episodes)
            if episode_idx >= min_ep_for_best and avg_rew_20 >= best_moving_avg_reward:
                best_moving_avg_reward = avg_rew_20
                agent.save(
                    best_ckpt_path,
                    metadata={
                        "env_id": config.env_id,
                        "algo": config.algo,
                        "episode": episode_idx,
                        "moving_avg_reward_20": avg_rew_20,
                        "moving_avg_duration_20": avg_dur_20,
                        "config": config.to_dict(),
                    },
                )

            elapsed = time.perf_counter() - start_time
            if wb_run is not None:
                wandb.log(
                    {
                        "episode": episode_idx,
                        "train/episode_reward": ep_reward,
                        "train/episode_duration": ep_steps,
                        "train/moving_avg_reward_20": avg_rew_20,
                        "train/moving_avg_duration_20": avg_dur_20,
                        "train/loss": mean_loss,
                        "train/mean_q": mean_q,
                        "train/max_q": max_q,
                        "train/epsilon": eps_now,
                        "train/elapsed_sec": elapsed,
                    }
                )

            if progress_bar and hasattr(iterator, "set_postfix"):
                iterator.set_postfix(
                    rew20=f"{avg_rew_20:.1f}",
                    dur20=f"{avg_dur_20:.1f}",
                    eps=f"{eps_now:.2f}",
                )
    finally:
        env.close()

    training_time_sec = time.perf_counter() - start_time

    # Ensure best checkpoint always exists even for tiny episode counts
    if not best_ckpt_path.exists():
        best_moving_avg_reward = moving_avg_rewards[-1] if moving_avg_rewards else 0.0
        agent.save(
            best_ckpt_path,
            metadata={
                "env_id": config.env_id,
                "algo": config.algo,
                "episode": config.num_episodes,
                "moving_avg_reward_20": best_moving_avg_reward,
                "config": config.to_dict(),
            },
        )

    agent.save(
        final_ckpt_path,
        metadata={
            "env_id": config.env_id,
            "algo": config.algo,
            "episode": config.num_episodes,
            "moving_avg_reward_20": moving_avg_rewards[-1]
            if moving_avg_rewards
            else 0.0,
            "config": config.to_dict(),
        },
    )

    total_steps = int(sum(episode_durations))
    steps_per_sec = total_steps / max(training_time_sec, 1e-6)
    overall_mean_q = float(np.mean(episode_mean_qs)) if episode_mean_qs else 0.0

    wandb_url = getattr(wb_run, "url", None) if wb_run is not None else None
    if wb_run is not None:
        wb_run.summary["best_moving_avg_reward_20"] = best_moving_avg_reward
        wb_run.summary["final_moving_avg_reward_20"] = (
            moving_avg_rewards[-1] if moving_avg_rewards else 0.0
        )
        wb_run.summary["final_moving_avg_duration_20"] = (
            moving_avg_durations[-1] if moving_avg_durations else 0.0
        )
        wb_run.summary["training_time_sec"] = training_time_sec
        wb_run.summary["total_env_steps"] = total_steps
        wb_run.summary["steps_per_sec"] = steps_per_sec
        wb_run.summary["overall_mean_q"] = overall_mean_q
        wb_run.finish()

    result: dict[str, Any] = {
        "run_slug": run_slug,
        "env_id": config.env_id,
        "algo": config.algo,
        "config": config.to_dict(),
        "training_time_sec": round(training_time_sec, 4),
        "total_env_steps": total_steps,
        "steps_per_sec": round(steps_per_sec, 2),
        "best_moving_avg_reward_20": round(best_moving_avg_reward, 4),
        "final_moving_avg_reward_20": round(
            moving_avg_rewards[-1] if moving_avg_rewards else 0.0, 4
        ),
        "final_moving_avg_duration_20": round(
            moving_avg_durations[-1] if moving_avg_durations else 0.0, 4
        ),
        "overall_mean_q": round(overall_mean_q, 4),
        "best_checkpoint_path": str(best_ckpt_path),
        "final_checkpoint_path": str(final_ckpt_path),
        "history_json_path": str(history_json_path),
        "wandb_mode": wb_mode,
        "wandb_url": wandb_url,
        "history": {
            "episode": list(range(1, config.num_episodes + 1)),
            "episode_reward": episode_rewards,
            "episode_duration": episode_durations,
            "moving_avg_reward_20": moving_avg_rewards,
            "moving_avg_duration_20": moving_avg_durations,
            "loss": episode_losses,
            "mean_q": episode_mean_qs,
            "max_q": episode_max_qs,
            "epsilon": episode_epsilons,
        },
    }

    with history_json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def evaluate_agent(
    agent_or_checkpoint: DQNAgent | str | Path,
    env_id: str | None = None,
    num_episodes: int = 100,
    seed: int = 1000,
    results_dir: str | Path = "results",
    run_label: str | None = None,
    wandb_project: str | None = None,
    wandb_mode: str = "disabled",
    progress_bar: bool = True,
) -> dict[str, Any]:
    """Run `num_episodes` (default 100) greedy test episodes and record episode durations.

    Directly satisfies Assignment Summary Item #7 and Question #2.
    """
    if isinstance(agent_or_checkpoint, (str, Path)):
        agent, meta = DQNAgent.from_checkpoint(agent_or_checkpoint)
        resolved_env_id = env_id or meta.get("env_id")
        default_label = Path(agent_or_checkpoint).stem
    else:
        agent = agent_or_checkpoint
        resolved_env_id = env_id
        default_label = f"{resolved_env_id}_{agent.algo}"

    if not resolved_env_id:
        raise ValueError(
            "`env_id` must be provided when evaluating an in-memory DQNAgent."
        )

    label = run_label or default_label
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(resolved_env_id, seed=seed)
    durations: list[int] = []
    rewards: list[float] = []
    successes: list[bool] = []

    iterator = range(1, num_episodes + 1)
    if progress_bar:
        iterator = tqdm(
            iterator,
            desc=f"Eval {resolved_env_id} [{agent.algo.upper()}] ({num_episodes} tests)",
            leave=True,
        )

    try:
        for test_idx in iterator:
            state, _ = env.reset(seed=seed + test_idx)
            ep_reward = 0.0
            ep_duration = 0
            done = False
            terminated = False
            truncated = False

            while not done:
                action = agent.select_action(state, eval_mode=True)
                state, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                ep_reward += float(reward)
                ep_duration += 1

            durations.append(ep_duration)
            rewards.append(ep_reward)
            successes.append(
                _is_episode_success(
                    resolved_env_id, bool(terminated), bool(truncated), ep_duration
                )
            )
    finally:
        env.close()

    dur_arr = np.asarray(durations, dtype=np.float64)
    rew_arr = np.asarray(rewards, dtype=np.float64)
    iqr_dur = float(np.percentile(dur_arr, 75) - np.percentile(dur_arr, 25))

    df = pd.DataFrame(
        {
            "test_episode": list(range(1, num_episodes + 1)),
            "env_id": resolved_env_id,
            "algo": agent.algo,
            "duration": durations,
            "reward": rewards,
            "success": successes,
        }
    )
    csv_path = out_dir / f"{label}_test_{num_episodes}.csv"
    json_path = out_dir / f"{label}_test_{num_episodes}.json"
    df.to_csv(csv_path, index=False)

    summary: dict[str, Any] = {
        "label": label,
        "env_id": resolved_env_id,
        "algo": agent.algo,
        "num_episodes": num_episodes,
        "mean_duration": round(float(dur_arr.mean()), 3),
        "std_duration": round(float(dur_arr.std()), 3),
        "median_duration": round(float(np.median(dur_arr)), 3),
        "iqr_duration": round(iqr_dur, 3),
        "min_duration": int(dur_arr.min()),
        "max_duration": int(dur_arr.max()),
        "mean_reward": round(float(rew_arr.mean()), 3),
        "std_reward": round(float(rew_arr.std()), 3),
        "min_reward": round(float(rew_arr.min()), 3),
        "max_reward": round(float(rew_arr.max()), 3),
        "success_rate_pct": round(100.0 * float(np.mean(successes)), 2),
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "durations": durations,
        "rewards": rewards,
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    wb_mode = resolve_wandb_mode(wandb_mode)
    if wb_mode != "disabled" and wandb_project:
        wb_run = wandb.init(
            project=wandb_project,
            name=f"{label}-eval-{num_episodes}",
            tags=[resolved_env_id, agent.algo.upper(), "eval-100"],
            mode=wb_mode,
            config={
                "env_id": resolved_env_id,
                "algo": agent.algo,
                "num_episodes": num_episodes,
            },
            reinit=True,
        )
        for idx, (d, r) in enumerate(zip(durations, rewards), start=1):
            wandb.log(
                {
                    "test_episode": idx,
                    "eval/episode_duration": d,
                    "eval/episode_reward": r,
                }
            )
        wb_run.summary["eval/mean_duration"] = summary["mean_duration"]
        wb_run.summary["eval/std_duration"] = summary["std_duration"]
        wb_run.summary["eval/mean_reward"] = summary["mean_reward"]
        wb_run.summary["eval/success_rate_pct"] = summary["success_rate_pct"]
        wb_run.finish()

    return summary


def record_agent_video(
    agent_or_checkpoint: DQNAgent | str | Path,
    env_id: str | None = None,
    video_dir: str | Path = "videos",
    num_episodes: int = 1,
    seed: int = 2026,
    name_prefix: str | None = None,
) -> dict[str, Any]:
    """Record a trained RL agent in action using Gymnasium's `RecordVideo` wrapper.

    Records only `num_episodes` (default 1) clips per call to keep repository storage lean
    as instructed by Deliverable #2 ("don't overuse storage").
    """
    if isinstance(agent_or_checkpoint, (str, Path)):
        agent, meta = DQNAgent.from_checkpoint(agent_or_checkpoint)
        resolved_env_id = env_id or meta.get("env_id")
    else:
        agent = agent_or_checkpoint
        resolved_env_id = env_id

    if not resolved_env_id:
        raise ValueError(
            "`env_id` must be specified when recording an in-memory agent."
        )

    target_folder = Path(video_dir) / resolved_env_id / agent.algo
    target_folder.mkdir(parents=True, exist_ok=True)
    prefix = name_prefix or f"{resolved_env_id}_{agent.algo}"

    env = make_env(
        resolved_env_id,
        seed=seed,
        video_dir=target_folder,
        episode_trigger=lambda ep: ep < num_episodes,
        name_prefix=prefix,
    )

    recorded_rewards: list[float] = []
    recorded_durations: list[int] = []
    try:
        for ep in range(num_episodes):
            state, _ = env.reset(seed=seed + ep)
            done = False
            ep_rew = 0.0
            ep_dur = 0
            while not done:
                action = agent.select_action(state, eval_mode=True)
                state, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                ep_rew += float(reward)
                ep_dur += 1
            recorded_rewards.append(ep_rew)
            recorded_durations.append(ep_dur)
    finally:
        env.close()

    mp4_paths = sorted(target_folder.glob(f"{prefix}*.mp4"))
    total_kb = sum(p.stat().st_size for p in mp4_paths) / 1024.0

    return {
        "env_id": resolved_env_id,
        "algo": agent.algo,
        "video_paths": [str(p) for p in mp4_paths],
        "episode_rewards": recorded_rewards,
        "episode_durations": recorded_durations,
        "total_size_kb": round(total_kb, 2),
    }


def run_hyperparameter_ablations(
    env_id: str,
    algo: str = "ddqn",
    baselines_path: str | Path = "configs/baselines.yaml",
    ablations_path: str | Path = "configs/ablations.yaml",
    wandb_project: str = "cmps458-assignment3-dqn",
    wandb_mode: str = "auto",
    checkpoints_dir: str = "checkpoints",
    results_dir: str = "results",
    num_episodes_override: int | None = None,
    progress_bar: bool = True,
) -> dict[str, Any]:
    """Run controlled One-Factor-At-A-Time sweeps across all 5 required hyperparameters.

    Reuses the shared baseline run across all 5 hyperparameter groups so 3 values x 5 params
    requires only 11 runs instead of 15 while producing complete 3-curve comparisons per parameter.
    """
    base_Overrides: dict[str, Any] = {
        "wandb_project": wandb_project,
        "wandb_group": f"{env_id}-{algo}-ablations",
        "wandb_mode": wandb_mode,
        "checkpoints_dir": checkpoints_dir,
        "results_dir": results_dir,
    }
    if num_episodes_override is not None:
        base_Overrides["num_episodes"] = num_episodes_override

    baseline_cfg = load_baseline_config(
        env_id=env_id,
        algo=algo,
        baselines_path=baselines_path,
        run_name=f"{env_id}_{algo}_ablation_baseline",
        tags=[env_id, algo.upper(), "ablation", "baseline"],
        **base_Overrides,
    )
    grid = load_ablation_grid(env_id=env_id, ablations_path=ablations_path)

    # Execute baseline once
    baseline_result = train_agent(baseline_cfg, progress_bar=progress_bar)

    sweeps_by_param: dict[str, list[dict[str, Any]]] = {}
    best_hyperparams: dict[str, float | int] = {}

    for param_name, values in grid.items():
        param_runs: list[dict[str, Any]] = []
        baseline_val = getattr(baseline_cfg, param_name)

        for val in values:
            if float(val) == float(baseline_val):
                entry = dict(baseline_result)
                entry["swept_param"] = param_name
                entry["swept_value"] = val
                entry["is_baseline"] = True
                param_runs.append(entry)
            else:
                val_tag = str(val).replace(".", "p")
                variant_cfg = baseline_cfg.with_overrides(
                    **{
                        param_name: val,
                        "run_name": f"{env_id}_{algo}_ablation_{param_name}_{val_tag}",
                        "tags": [
                            env_id,
                            algo.upper(),
                            "ablation",
                            f"sweep:{param_name}",
                        ],
                    }
                )
                run_res = train_agent(variant_cfg, progress_bar=progress_bar)
                run_res["swept_param"] = param_name
                run_res["swept_value"] = val
                run_res["is_baseline"] = False
                param_runs.append(run_res)

        sweeps_by_param[param_name] = param_runs
        best_entry = max(param_runs, key=lambda r: r["best_moving_avg_reward_20"])
        best_hyperparams[param_name] = best_entry["swept_value"]

    summary_out: dict[str, Any] = {
        "env_id": env_id,
        "algo": algo,
        "baseline_config": baseline_cfg.to_dict(),
        "best_hyperparams": best_hyperparams,
        "sweeps_by_param": sweeps_by_param,
    }

    summary_path = Path(results_dir) / f"{env_id}_{algo}_ablations_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    summary_out["summary_path"] = str(summary_path)
    return summary_out


def run_dqn_vs_ddqn(
    env_id: str,
    baselines_path: str | Path = "configs/baselines.yaml",
    hyperparam_overrides: dict[str, Any] | None = None,
    wandb_project: str = "cmps458-assignment3-dqn",
    wandb_mode: str = "auto",
    checkpoints_dir: str = "checkpoints",
    results_dir: str = "results",
    seed: int = 42,
    progress_bar: bool = True,
) -> dict[str, Any]:
    """Train DQN and DDQN head-to-head under identical settings (Summary #6 & Question #1)."""
    shared_overrides: dict[str, Any] = dict(hyperparam_overrides or {})
    shared_overrides.update(
        {
            "seed": seed,
            "wandb_project": wandb_project,
            "wandb_group": f"{env_id}-dqn-vs-ddqn",
            "wandb_mode": wandb_mode,
            "checkpoints_dir": checkpoints_dir,
            "results_dir": results_dir,
        }
    )

    dqn_cfg = load_baseline_config(
        env_id=env_id,
        algo="dqn",
        baselines_path=baselines_path,
        run_name=f"{env_id}_dqn_comparison_seed{seed}",
        tags=[env_id, "DQN", "dqn-vs-ddqn"],
        **shared_overrides,
    )
    ddqn_cfg = load_baseline_config(
        env_id=env_id,
        algo="ddqn",
        baselines_path=baselines_path,
        run_name=f"{env_id}_ddqn_comparison_seed{seed}",
        tags=[env_id, "DDQN", "dqn-vs-ddqn"],
        **shared_overrides,
    )

    dqn_res = train_agent(dqn_cfg, progress_bar=progress_bar)
    ddqn_res = train_agent(ddqn_cfg, progress_bar=progress_bar)

    comparison = {
        "env_id": env_id,
        "seed": seed,
        "dqn": dqn_res,
        "ddqn": ddqn_res,
        "time_diff_sec": round(
            ddqn_res["training_time_sec"] - dqn_res["training_time_sec"], 4
        ),
        "reward_diff_best20": round(
            ddqn_res["best_moving_avg_reward_20"]
            - dqn_res["best_moving_avg_reward_20"],
            4,
        ),
    }

    out_path = Path(results_dir) / f"{env_id}_dqn_vs_ddqn_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    comparison["summary_path"] = str(out_path)
    return comparison
