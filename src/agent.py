"""DQN & Double DQN (DDQN) Agent Implementation.

Source of truth: `06_Q_Learning.pdf` (Slides 26-31 & 42-49), fixing lecture slide code bugs:
1. Slide 29: Uses instance `self.steps_done` in exponential epsilon decay instead of broken globals.
2. Slide 30-31: Concatenates batched tensors properly and masks `terminated=True` (`next_state=None`)
   while still bootstrapping `truncated=True` time-limit states.
3. Slide 31 & 47: Wraps target Q-value calculations in `with torch.no_grad():`.
4. Slide 47-48: Uses `.argmax(dim=1, keepdim=True)` + `.gather(1, next_actions).squeeze(1)` instead
   of `.argmax(1)[0]` (which indexed scalar batch item 0 and crashed `gather`).
"""

from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.models import DQN
from src.replay_buffer import ReplayMemory


class DQNAgent:
    """Unified PyTorch agent supporting both Lecture DQN and Double DQN (DDQN)."""

    def __init__(
        self,
        n_observations: int,
        n_actions: int,
        algo: str = "ddqn",
        gamma: float = 0.99,
        lr: float = 1e-3,
        eps_start: float = 1.0,
        eps_end: float = 0.02,
        eps_decay: float = 2500.0,
        memory_size: int = 20000,
        batch_size: int = 64,
        hidden_dim: int = 128,
        target_update_mode: str = "soft",
        tau: float = 0.005,
        target_update_freq: int = 200,
        grad_clip_value: float | None = 100.0,
        device: str | torch.device = "cpu",
        seed: int = 42,
    ) -> None:
        algo_clean = algo.lower().strip()
        if algo_clean not in ("dqn", "ddqn"):
            raise ValueError(f"Unsupported algo '{algo}'. Expected 'dqn' or 'ddqn'.")
        if target_update_mode not in ("soft", "hard"):
            raise ValueError(
                f"Unsupported target_update_mode '{target_update_mode}'. Expected 'soft' or 'hard'."
            )

        self.n_observations = int(n_observations)
        self.n_actions = int(n_actions)
        self.algo = algo_clean
        self.gamma = float(gamma)
        self.lr = float(lr)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay = float(eps_decay)
        self.memory_size = int(memory_size)
        self.batch_size = int(batch_size)
        self.hidden_dim = int(hidden_dim)
        self.target_update_mode = target_update_mode
        self.tau = float(tau)
        self.target_update_freq = int(target_update_freq)
        self.grad_clip_value = float(grad_clip_value) if grad_clip_value is not None else None
        self.device = torch.device(device)
        self.seed = int(seed)

        self.rng = random.Random(self.seed)

        # Slide 27: Policy Q-Network (theta_1)
        self.policy_net = DQN(self.n_observations, self.n_actions, self.hidden_dim).to(self.device)

        # Slides 43-49: Second Q-Network (Target Net, theta_2) used in DDQN
        if self.algo == "ddqn":
            self.target_net: DQN | None = DQN(
                self.n_observations, self.n_actions, self.hidden_dim
            ).to(self.device)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
        else:
            self.target_net = None

        self.optimizer = torch.optim.AdamW(
            self.policy_net.parameters(), lr=self.lr, amsgrad=True
        )
        # Slides 31, 47, 48: Huber Loss (SmoothL1Loss)
        self.criterion = nn.SmoothL1Loss()
        self.memory = ReplayMemory(self.memory_size)

        self.steps_done: int = 0
        self.optimization_steps: int = 0

    @property
    def current_epsilon(self) -> float:
        """Exponentially decayed exploration rate (Slide 28-29)."""
        if self.eps_decay <= 0:
            return self.eps_end
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(
            -1.0 * self.steps_done / self.eps_decay
        )

    def select_action(
        self, state: np.ndarray | torch.Tensor, eval_mode: bool = False
    ) -> int:
        """Select an action using greedy policy (`eval_mode=True`) or epsilon-greedy (`False`)."""
        if eval_mode:
            state_t = self._prepare_state(state)
            with torch.no_grad():
                return int(self.policy_net(state_t).argmax(dim=1).item())

        eps_threshold = self.current_epsilon
        self.steps_done += 1

        if self.rng.random() > eps_threshold:
            state_t = self._prepare_state(state)
            with torch.no_grad():
                return int(self.policy_net(state_t).argmax(dim=1).item())
        return int(self.rng.randrange(self.n_actions))

    def push_transition(
        self,
        state: np.ndarray | torch.Tensor,
        action: int,
        next_state: np.ndarray | torch.Tensor,
        reward: float,
        terminated: bool,
    ) -> None:
        """Store transition in ReplayMemory, masking `next_state` ONLY on `terminated=True`."""
        stored_next = None if terminated else next_state
        self.memory.push(state, action, stored_next, reward)

    def compute_td_targets(
        self,
        reward_batch: torch.Tensor,
        non_final_mask: torch.Tensor,
        non_final_next_states: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute Bellman TD targets for DQN (Slide 31) or DDQN (Slides 44-48)."""
        batch_len = reward_batch.shape[0]
        next_state_values = torch.zeros(batch_len, device=self.device, dtype=torch.float32)

        if non_final_next_states is not None and bool(non_final_mask.any()):
            with torch.no_grad():
                if self.algo == "dqn":
                    # Lecture DQN (Slide 31): single Q-network max over next actions
                    next_state_values[non_final_mask] = (
                        self.policy_net(non_final_next_states).max(dim=1).values
                    )
                else:
                    # Lecture DDQN (Slides 44-48):
                    # 1. Policy Net selects greedy next action a* = argmax_a' Q(s', a'; theta_1)
                    # 2. Target Net evaluates Q(s', a*; theta_2)
                    assert self.target_net is not None
                    next_actions = self.policy_net(non_final_next_states).argmax(
                        dim=1, keepdim=True
                    )
                    next_state_values[non_final_mask] = (
                        self.target_net(non_final_next_states)
                        .gather(1, next_actions)
                        .squeeze(1)
                    )

        return (next_state_values * self.gamma) + reward_batch

    def optimize_model(self) -> dict[str, float] | None:
        """Sample a mini-batch from ReplayMemory and perform one TD gradient step."""
        if len(self.memory) < self.batch_size:
            return None

        (
            state_batch,
            action_batch,
            reward_batch,
            non_final_mask,
            non_final_next_states,
        ) = self.memory.sample_tensors(self.batch_size, device=self.device, rng=self.rng)

        # Current Q(s, a) predicted by Policy Net
        q_current = self.policy_net(state_batch).gather(1, action_batch)

        # Target Q-value
        q_target = self.compute_td_targets(
            reward_batch=reward_batch,
            non_final_mask=non_final_mask,
            non_final_next_states=non_final_next_states,
        )

        # Huber Loss (Slides 31, 47, 48)
        loss = self.criterion(q_current, q_target.unsqueeze(1))

        self.optimizer.zero_grad()
        loss.backward()

        # In-place gradient value clipping (Slide 48: Clipped DDQN)
        if self.grad_clip_value is not None:
            torch.nn.utils.clip_grad_value_(
                self.policy_net.parameters(), self.grad_clip_value
            )

        self.optimizer.step()
        self.optimization_steps += 1

        # Update Target Net if DDQN (Slide 46-47)
        self.update_target_network()

        with torch.no_grad():
            mean_q = float(q_current.mean().item())
            max_q = float(q_current.max().item())

        return {
            "loss": float(loss.item()),
            "mean_q": mean_q,
            "max_q": max_q,
        }

    def update_target_network(self) -> None:
        """Synchronize `target_net` via Polyak soft averaging or periodic hard copy (Slide 47)."""
        if self.target_net is None:
            return

        if self.target_update_mode == "soft":
            with torch.no_grad():
                for policy_param, target_param in zip(
                    self.policy_net.parameters(), self.target_net.parameters()
                ):
                    target_param.data.mul_(1.0 - self.tau).add_(
                        policy_param.data, alpha=self.tau
                    )
        else:
            if self.optimization_steps % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save model weights, hyperparameters, and optional metadata to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "agent_kwargs": {
                "n_observations": self.n_observations,
                "n_actions": self.n_actions,
                "algo": self.algo,
                "gamma": self.gamma,
                "lr": self.lr,
                "eps_start": self.eps_start,
                "eps_end": self.eps_end,
                "eps_decay": self.eps_decay,
                "memory_size": self.memory_size,
                "batch_size": self.batch_size,
                "hidden_dim": self.hidden_dim,
                "target_update_mode": self.target_update_mode,
                "tau": self.tau,
                "target_update_freq": self.target_update_freq,
                "grad_clip_value": self.grad_clip_value,
                "seed": self.seed,
            },
            "policy_state_dict": self.policy_net.state_dict(),
            "target_state_dict": (
                self.target_net.state_dict() if self.target_net is not None else None
            ),
            "steps_done": self.steps_done,
            "optimization_steps": self.optimization_steps,
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> tuple["DQNAgent", dict[str, Any]]:
        """Reconstruct a trained `DQNAgent` and its metadata dictionary from a `.pt` file."""
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        agent = cls(**payload["agent_kwargs"], device=device)
        agent.policy_net.load_state_dict(payload["policy_state_dict"])
        if agent.target_net is not None and payload.get("target_state_dict") is not None:
            agent.target_net.load_state_dict(payload["target_state_dict"])
            agent.target_net.eval()
        agent.steps_done = int(payload.get("steps_done", 0))
        agent.optimization_steps = int(payload.get("optimization_steps", 0))
        return agent, dict(payload.get("metadata", {}))

    def _prepare_state(self, state: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(state, torch.Tensor):
            return state.to(device=self.device, dtype=torch.float32).reshape(1, -1)
        return torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(1, -1)
