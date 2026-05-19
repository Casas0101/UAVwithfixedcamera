"""M9 — Shared neural-network building blocks.

Provides reusable MLP, GaussianPolicy, QNetwork, and ValueNetwork modules
used by both SAC and PPO trainers.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


def mlp(
    input_dim: int,
    hidden_sizes: list[int],
    output_dim: int,
    activation: str = "relu",
) -> nn.Sequential:
    """Build a multi-layer perceptron."""
    layers: list[nn.Module] = []
    in_dim = input_dim
    act_cls = nn.ReLU if activation == "relu" else nn.Tanh
    for h in hidden_sizes:
        layers.append(nn.Linear(in_dim, h))
        layers.append(act_cls())
        in_dim = h
    layers.append(nn.Linear(in_dim, output_dim))
    return nn.Sequential(*layers)


class GaussianPolicy(nn.Module):
    """Gaussian policy network outputting mean and log_std.

    Args:
        obs_dim: Observation dimension (18 for Level 0/1).
        action_dim: Action dimension (4).
        hidden_sizes: Hidden layer sizes, e.g. [256, 256].
        activation: Activation function name, "relu" or "tanh".
        log_std_min: Lower bound on log_std.
        log_std_max: Upper bound on log_std.
    """

    def __init__(
        self,
        obs_dim: int = 18,
        action_dim: int = 4,
        hidden_sizes: list[int] | None = None,
        activation: str = "relu",
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [256, 256]
        self.net = mlp(obs_dim, hidden_sizes, action_dim, activation)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.net(obs)
        log_std = self.log_std.clamp(self.log_std_min, self.log_std_max)
        log_std = log_std.expand_as(mean)
        return mean, log_std

    def sample(
        self, obs: torch.Tensor, deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw (unsquashed) Gaussian sample — returns z, log π(z|s)."""
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        if deterministic:
            return mean, mean
        dist = Normal(mean, std)
        z = dist.rsample()
        log_prob = dist.log_prob(z).sum(dim=-1, keepdim=True)
        return z, log_prob

    def _dist(self, obs: torch.Tensor) -> Normal:
        mean, log_std = self.forward(obs)
        return Normal(mean, log_std.exp())

    def sample_squashed(
        self, obs: torch.Tensor, deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Squashed Gaussian sample: a = tanh(z), log π(a|s) with correction."""
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        if deterministic:
            return torch.tanh(mean), torch.zeros(mean.size(0), 1, device=mean.device)
        dist = Normal(mean, std)
        z = dist.rsample()
        a = torch.tanh(z)
        log_prob = dist.log_prob(z).sum(dim=-1, keepdim=True)
        log_prob = log_prob - torch.log(1.0 - a.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
        return a, log_prob

    def log_prob_squashed(
        self, obs: torch.Tensor, action: torch.Tensor,
    ) -> torch.Tensor:
        """Log π(a|s) for a squashed action, with tanh correction."""
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        dist = Normal(mean, std)
        z = torch.atanh(action.clamp(-0.999, 0.999))
        log_prob = dist.log_prob(z).sum(dim=-1, keepdim=True)
        log_prob = log_prob - torch.log(1.0 - action.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
        return log_prob


class SACPolicy(GaussianPolicy):
    """SAC policy — delegates to base squashed sampling."""

    def sample(
        self, obs: torch.Tensor, deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sample_squashed(obs, deterministic)

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.log_prob_squashed(obs, action)


class QNetwork(nn.Module):
    """Q-value network: Q(s, a) → scalar."""

    def __init__(
        self,
        obs_dim: int = 18,
        action_dim: int = 4,
        hidden_sizes: list[int] | None = None,
        activation: str = "relu",
    ):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [256, 256]
        self.net = mlp(obs_dim + action_dim, hidden_sizes, 1, activation)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)


class ValueNetwork(nn.Module):
    """State-value network V(s) → scalar (used by PPO)."""

    def __init__(
        self,
        obs_dim: int = 18,
        hidden_sizes: list[int] | None = None,
        activation: str = "relu",
    ):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [256, 256]
        self.net = mlp(obs_dim, hidden_sizes, 1, activation)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
