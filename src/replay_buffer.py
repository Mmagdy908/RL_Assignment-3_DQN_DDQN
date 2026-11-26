"""Experience Replay Memory.

Source of truth: `06_Q_Learning.pdf` (Slide 30) + PyTorch DQN Tutorial fixes:
- Properly concatenates sampled tensors into `(batch_size, ...)` batches.
- Stores `next_state = None` strictly when `terminated=True` (true goal/fail),
  preserving bootstrapping when `truncated=True` (episode time limit reached).
"""

from __future__ import annotations

from collections import deque, namedtuple
import random
from typing import Sequence

import numpy as np
import torch


Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))


class ReplayMemory:
    """Bounded FIFO experience replay buffer for off-policy TD learning."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"ReplayMemory capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self.memory: deque[Transition] = deque([], maxlen=self.capacity)

    def push(
        self,
        state: torch.Tensor | np.ndarray | Sequence[float],
        action: torch.Tensor | int,
        next_state: torch.Tensor | np.ndarray | Sequence[float] | None,
        reward: torch.Tensor | float,
    ) -> None:
        """Save a single `(state, action, next_state, reward)` transition.

        `next_state` must be `None` if and only if the environment returned
        `terminated=True` (NOT `truncated=True`).
        """
        s_t = self._to_state_tensor(state)
        a_t = self._to_action_tensor(action)
        ns_t = None if next_state is None else self._to_state_tensor(next_state)
        r_t = self._to_reward_tensor(reward)
        self.memory.append(Transition(s_t, a_t, ns_t, r_t))

    def sample(
        self, batch_size: int, rng: random.Random | None = None
    ) -> list[Transition]:
        """Uniformly sample `batch_size` transitions (Slide 30 API)."""
        sampler = rng.sample if rng is not None else random.sample
        return sampler(self.memory, batch_size)

    def sample_tensors(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        rng: random.Random | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Sample a batch and unpack directly into device tensors.

        Returns:
            state_batch: `(B, obs_dim)` float32 tensor
            action_batch: `(B, 1)` int64 tensor
            reward_batch: `(B,)` float32 tensor
            non_final_mask: `(B,)` bool tensor (`True` where `next_state is not None`)
            non_final_next_states: `(N_non_final, obs_dim)` float32 tensor, or `None` if all terminal
        """
        transitions = self.sample(batch_size, rng=rng)
        batch = Transition(*zip(*transitions))

        state_batch = torch.cat(batch.state, dim=0).to(device)
        action_batch = torch.cat(batch.action, dim=0).to(device)
        reward_batch = torch.cat(batch.reward, dim=0).to(device)

        non_final_mask = torch.tensor(
            tuple(s is not None for s in batch.next_state),
            device=device,
            dtype=torch.bool,
        )

        non_final_list = [s for s in batch.next_state if s is not None]
        if non_final_list:
            non_final_next_states = torch.cat(non_final_list, dim=0).to(device)
        else:
            non_final_next_states = None

        return state_batch, action_batch, reward_batch, non_final_mask, non_final_next_states

    def __len__(self) -> int:
        return len(self.memory)

    @staticmethod
    def _to_state_tensor(x: torch.Tensor | np.ndarray | Sequence[float]) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            t = x.detach().to(dtype=torch.float32, device="cpu")
        else:
            t = torch.as_tensor(x, dtype=torch.float32)
        return t.reshape(1, -1)

    @staticmethod
    def _to_action_tensor(a: torch.Tensor | int) -> torch.Tensor:
        if isinstance(a, torch.Tensor):
            t = a.detach().to(dtype=torch.long, device="cpu")
        else:
            t = torch.tensor([[int(a)]], dtype=torch.long)
        return t.reshape(1, 1)

    @staticmethod
    def _to_reward_tensor(r: torch.Tensor | float) -> torch.Tensor:
        if isinstance(r, torch.Tensor):
            t = r.detach().to(dtype=torch.float32, device="cpu")
        else:
            t = torch.tensor([float(r)], dtype=torch.float32)
        return t.reshape(1)
