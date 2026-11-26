"""Unit Tests for DQN Architecture (`src/models.py`) and ReplayMemory (`src/replay_buffer.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models import DQN
from src.replay_buffer import ReplayMemory


@pytest.mark.parametrize("obs_dim,n_actions", [(4, 2), (6, 3), (2, 3)])
def test_dqn_architecture_matches_slide_27(obs_dim: int, n_actions: int) -> None:
    model = DQN(n_observations=obs_dim, n_actions=n_actions, hidden_dim=128)
    assert model.layer1.in_features == obs_dim
    assert model.layer1.out_features == 128
    assert model.layer2.in_features == 128
    assert model.layer2.out_features == 128
    assert model.layer3.in_features == 128
    assert model.layer3.out_features == n_actions

    batch_states = torch.randn(16, obs_dim)
    q_values = model(batch_states)
    assert q_values.shape == (16, n_actions)


def test_replay_memory_fifo_capacity_and_shapes() -> None:
    mem = ReplayMemory(capacity=5)
    for idx in range(8):
        mem.push(
            state=np.array([float(idx), 0.0], dtype=np.float32),
            action=idx % 3,
            next_state=np.array([float(idx + 1), 0.0], dtype=np.float32),
            reward=-1.0,
        )

    assert len(mem) == 5
    # Oldest retained entry should be idx=3
    oldest_state = mem.memory[0].state
    assert torch.isclose(oldest_state[0, 0], torch.tensor(3.0))

    s, a, r, mask, ns = mem.sample_tensors(batch_size=4)
    assert s.shape == (4, 2)
    assert a.shape == (4, 1)
    assert r.shape == (4,)
    assert mask.shape == (4,)
    assert bool(mask.all())
    assert ns is not None and ns.shape == (4, 2)


def test_replay_memory_all_terminal_batch_does_not_crash() -> None:
    mem = ReplayMemory(capacity=10)
    for _ in range(4):
        mem.push(state=[0.1, 0.2, 0.3, 0.4], action=1, next_state=None, reward=1.0)

    s, a, r, mask, ns = mem.sample_tensors(batch_size=4)
    assert s.shape == (4, 4)
    assert not bool(mask.any())
    assert ns is None
