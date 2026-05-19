"""M10 — Replay buffer for off-policy RL (SAC)."""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    """Fixed-size circular replay buffer.

    Stores (obs, action, reward, next_obs, done) transitions.
    """

    def __init__(self, capacity: int, obs_dim: int = 18, action_dim: int = 4):
        self._capacity = int(capacity)
        self._obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._action = np.zeros((capacity, action_dim), dtype=np.float32)
        self._reward = np.zeros((capacity, 1), dtype=np.float32)
        self._done = np.zeros((capacity, 1), dtype=np.float32)

        self._ptr: int = 0
        self._size: int = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        idx = self._ptr
        self._obs[idx] = obs.astype(np.float32)
        self._action[idx] = action.astype(np.float32)
        self._reward[idx, 0] = float(reward)
        self._next_obs[idx] = next_obs.astype(np.float32)
        self._done[idx, 0] = float(done)

        self._ptr = (self._ptr + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        if self._size < batch_size:
            raise ValueError(
                f"ReplayBuffer has {self._size} samples, need at least {batch_size}"
            )
        indices = np.random.randint(0, self._size, size=batch_size)
        return {
            "obs": torch.as_tensor(self._obs[indices], dtype=torch.float32),
            "action": torch.as_tensor(self._action[indices], dtype=torch.float32),
            "reward": torch.as_tensor(self._reward[indices], dtype=torch.float32),
            "next_obs": torch.as_tensor(self._next_obs[indices], dtype=torch.float32),
            "done": torch.as_tensor(self._done[indices], dtype=torch.float32),
        }

    def ready(self, batch_size: int) -> bool:
        return self._size >= batch_size

    def __len__(self) -> int:
        return self._size
