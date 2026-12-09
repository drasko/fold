"""JEPA predictor head (plan section 6.1).

Reads a core state and a horizon, and predicts the target representation of a later block.
With `noise_dim > 0` it is stochastic and draws several samples (variant V2).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Predictor(nn.Module):
    def __init__(self, d: int, max_horizon: int = 4, noise_dim: int = 0, hidden_mult: int = 2):
        super().__init__()
        self.noise_dim = noise_dim
        self.horizon = nn.Embedding(max_horizon + 1, d)
        self.net = nn.Sequential(
            nn.Linear(d + noise_dim, hidden_mult * d),
            nn.SiLU(),
            nn.Linear(hidden_mult * d, hidden_mult * d),
            nn.SiLU(),
            nn.Linear(hidden_mult * d, d),
        )

    def forward(self, h: torch.Tensor, horizon: int, n_samples: int = 1) -> torch.Tensor:
        """h: [..., d] -> predictions [..., n_samples, d]."""
        x = h + self.horizon.weight[horizon]
        x = x.unsqueeze(-2).expand(*x.shape[:-1], n_samples, x.shape[-1])
        if self.noise_dim:
            eps = torch.randn(*x.shape[:-1], self.noise_dim, device=x.device, dtype=x.dtype)
            x = torch.cat([x, eps], dim=-1)
        elif n_samples > 1:
            raise ValueError("a deterministic predictor cannot draw several samples")
        return self.net(x)
