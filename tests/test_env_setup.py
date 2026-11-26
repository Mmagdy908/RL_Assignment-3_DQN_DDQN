"""Phase 1 Verification Tests: Toolchain, Gymnasium Classic Control, RecordVideo & W&B."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import pytest
import torch

from scripts.wandb_quickstart import run_wandb_quickstart


CLASSIC_ENVS = [
    ("CartPole-v1", 4, 2),
    ("Acrobot-v1", 6, 3),
    ("MountainCar-v0", 2, 3),
]


def test_pytorch_autograd_works() -> None:
    x = torch.randn(8, 4, requires_grad=True)
    linear = torch.nn.Linear(4, 2)
    out = linear(x).sum()
    out.backward()
    assert x.grad is not None
    assert x.grad.shape == (8, 4)


@pytest.mark.parametrize("env_id,expected_obs_dim,expected_n_actions", CLASSIC_ENVS)
def test_classic_control_environments_step_and_render(
    env_id: str, expected_obs_dim: int, expected_n_actions: int
) -> None:
    env = gym.make(env_id, render_mode="rgb_array")
    try:
        obs, info = env.reset(seed=42)
        assert obs.shape == (expected_obs_dim,)
        assert env.action_space.n == expected_n_actions

        next_obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert next_obs.shape == (expected_obs_dim,)
        assert isinstance(float(reward), float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

        frame = env.render()
        assert frame is not None
        assert frame.ndim == 3 and frame.shape[2] == 3
    finally:
        env.close()


def test_record_video_wrapper_creates_mp4(tmp_path: Path) -> None:
    video_dir = tmp_path / "test_videos"
    base_env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(
        base_env,
        video_folder=str(video_dir),
        episode_trigger=lambda ep: ep == 0,
        name_prefix="smoke_cartpole",
        disable_logger=True,
    )
    try:
        obs, _ = env.reset(seed=0)
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            done = terminated or truncated
    finally:
        env.close()

    mp4_files = list(video_dir.glob("*.mp4"))
    assert len(mp4_files) == 1
    assert mp4_files[0].stat().st_size > 0


def test_wandb_quickstart_offline_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    summary = run_wandb_quickstart(mode="offline", epochs=4)
    assert summary["mode"] == "offline"
    assert summary["run_id"]
