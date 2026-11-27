"""DQN Neural Network Architecture."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DQN(nn.Module):
    """Feed-forward Q-Network mapping state observations to action Q-values."""

    def __init__(
        self, n_observations: int, n_actions: int, hidden_dim: int = 128
    ) -> None:
        super().__init__()
        self.n_observations = n_observations
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Linear(n_observations, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)
