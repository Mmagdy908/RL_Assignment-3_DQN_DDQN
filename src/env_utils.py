"""Gymnasium Environment Factory, Deterministic Seeding & Storage-Safe RecordVideo."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
import torch
from gymnasium.wrappers import RecordVideo

CLASSIC_ENVIRONMENTS: tuple[str, ...] = (
    "CartPole-v1",
    "Acrobot-v1",
    "MountainCar-v0",
)


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible RL experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_env(
    env_id: str,
    seed: int | None = None,
    render_mode: str | None = None,
    video_dir: str | Path | None = None,
    episode_trigger: Callable[[int], bool] | None = None,
    name_prefix: str | None = None,
) -> gym.Env:
    """Create a classical Gymnasium environment with optional `RecordVideo` wrapping.

    Rewards and dynamics are strictly unmodified. When `video_dir` is supplied,
    `render_mode` is automatically forced to `"rgb_array"` and `episode_trigger`
    defaults to recording ONLY the first episode (`ep == 0`) so storage is never overused.
    """
    effective_render_mode = "rgb_array" if video_dir is not None else render_mode
    env = gym.make(env_id, render_mode=effective_render_mode)

    if video_dir is not None:
        out_dir = Path(video_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        trigger = (
            episode_trigger if episode_trigger is not None else (lambda ep: ep == 0)
        )
        prefix = name_prefix or env_id
        env = RecordVideo(
            env,
            video_folder=str(out_dir),
            episode_trigger=trigger,
            name_prefix=prefix,
            disable_logger=True,
        )

    if seed is not None:
        env.action_space.seed(seed)

    return env


def get_env_specs(env_id: str) -> dict[str, int | float | str]:
    """Inspect observation dimension, action count, and episode step limit of `env_id`."""
    env = gym.make(env_id)
    try:
        obs_dim = int(np.prod(env.observation_space.shape))
        n_actions = int(env.action_space.n)
        max_episode_steps = int(env.spec.max_episode_steps or 0)
        reward_threshold = (
            float(env.spec.reward_threshold)
            if env.spec.reward_threshold is not None
            else float("nan")
        )
    finally:
        env.close()

    return {
        "env_id": env_id,
        "n_observations": obs_dim,
        "n_actions": n_actions,
        "max_episode_steps": max_episode_steps,
        "reward_threshold": reward_threshold,
    }
