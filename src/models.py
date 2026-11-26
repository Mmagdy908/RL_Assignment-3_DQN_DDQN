"""DQN Neural Network Architecture.

Source of truth: `06_Q_Learning.pdf` (Slide 27).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DQN(nn.Module):
    """Feed-forward Q-Network mapping state observations to action Q-values.

    Matches Slide 27 of `06_Q_Learning.pdf`:
        obs_dim -> Linear(128) -> ReLU -> Linear(128) -> ReLU -> Linear(n_actions)
    """

    def __init__(self, n_observations: int, n_actions: int, hidden_dim: int = 128) -> None:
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
