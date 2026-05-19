"""M10 — SAC Trainer for Method D (reward-only RL).

Trains a Gaussian SAC policy with auto-entropy tuning, twin Q-networks,
and soft target updates.

Usage::

    trainer = SACTrainer(config, env)
    trainer.train()
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from rl.networks.actor_critic import SACPolicy, QNetwork
from rl.replay_buffer import ReplayBuffer


class SACTrainer:
    """Soft Actor-Critic trainer for Method D.

    Reference: Haarnoja et al. (2018), "Soft Actor-Critic: Off-Policy
    Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor".
    """

    def __init__(self, config: Any, env):
        self._cfg = config
        rl_cfg = config.rl
        self._env = env

        self._obs_dim = int(env.observation_space.shape[0])
        self._action_dim = int(env.action_space.shape[0])

        hidden = list(rl_cfg.hidden_sizes) if hasattr(rl_cfg, "hidden_sizes") and rl_cfg.hidden_sizes else [256, 256]
        act_fn = str(rl_cfg.activation) if hasattr(rl_cfg, "activation") else "relu"

        # Networks
        self._actor = SACPolicy(self._obs_dim, self._action_dim, hidden, act_fn)
        self._q1 = QNetwork(self._obs_dim, self._action_dim, hidden, act_fn)
        self._q2 = QNetwork(self._obs_dim, self._action_dim, hidden, act_fn)
        self._q1_target = copy.deepcopy(self._q1)
        self._q2_target = copy.deepcopy(self._q2)

        # Optimisers
        lr = float(getattr(rl_cfg, "learning_rate", 3e-4))
        self._actor_opt = optim.Adam(self._actor.parameters(), lr=lr)
        self._q1_opt = optim.Adam(self._q1.parameters(), lr=lr)
        self._q2_opt = optim.Adam(self._q2.parameters(), lr=lr)

        # Entropy auto-tuning
        alpha = getattr(rl_cfg, "alpha", "auto")
        if alpha == "auto":
            self._target_entropy = -float(self._action_dim)
            self._log_alpha = nn.Parameter(torch.zeros(1))
            self._alpha_opt = optim.Adam([self._log_alpha], lr=lr)
            self._alpha = self._log_alpha.exp().item()
        else:
            self._target_entropy = None
            self._log_alpha = None
            self._alpha_opt = None
            self._alpha = float(alpha)

        # Hyperparameters
        self._gamma = float(getattr(rl_cfg, "gamma", 0.99))
        self._tau = float(getattr(rl_cfg, "tau", 0.005))
        self._batch_size = int(getattr(rl_cfg, "batch_size", 256))
        self._total_steps = int(getattr(rl_cfg, "total_steps", 1_000_000))
        self._start_steps = int(getattr(rl_cfg, "start_steps", 10_000))
        self._eval_freq = int(getattr(rl_cfg, "eval_frequency", 10_000))
        self._n_eval_ep = int(getattr(rl_cfg, "n_eval_episodes", 10))
        self._warmup_scale = float(getattr(rl_cfg, "warmup_action_scale", 0.3))

        # Replay buffer
        buf_size = int(getattr(rl_cfg, "buffer_size", 1_000_000))
        self._buffer = ReplayBuffer(buf_size, self._obs_dim, self._action_dim)

        # Logging
        self._logger = None

    # ---- public API ---------------------------------------------------------

    def set_logger(self, logger) -> None:
        self._logger = logger

    def train(self) -> dict[str, list]:
        env = self._env
        total_step = 0
        episode = 0
        history: dict[str, list[float]] = {
            "step": [], "actor_loss": [], "critic_loss": [], "alpha": [], "eval_return": [],
            "loss_step": [],
        }

        while total_step < self._total_steps:
            obs, info = env.reset()
            episode_reward = 0.0
            done = False

            while not done:
                # Select action
                if total_step < self._start_steps:
                    action = env.action_space.sample().astype(np.float32) * self._warmup_scale
                else:
                    with torch.no_grad():
                        a, _ = self._actor.sample(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                        action = a.squeeze(0).cpu().numpy()

                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                self._buffer.add(obs, action, reward, next_obs, terminated)

                obs = next_obs
                episode_reward += reward
                total_step += 1

                # Training step
                if total_step >= self._start_steps and self._buffer.ready(self._batch_size):
                    loss_info = self._update()
                    history["loss_step"].append(total_step)
                    history["actor_loss"].append(loss_info["actor_loss"])
                    history["critic_loss"].append(loss_info["critic_loss"])
                    history["alpha"].append(loss_info["alpha"])
                    if self._logger and total_step % 1000 == 0:
                        self._logger.log_scalars("train", loss_info, total_step)

                # Periodic evaluation
                if total_step % self._eval_freq == 0:
                    eval_return = self._evaluate()
                    history["step"].append(total_step)
                    history["eval_return"].append(eval_return)
                    if self._logger:
                        self._logger.log_scalar("eval/episode_return", eval_return, total_step)
                        self._logger.log_scalar("train/alpha", self._alpha, total_step)
                        self._logger.log_scalars("train/loss", loss_info if "loss_info" in dir() else {}, total_step)

                if total_step >= self._total_steps:
                    break

            episode += 1

        return history

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        with torch.no_grad():
            a, _ = self._actor.sample(
                torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
                deterministic=deterministic,
            )
        return a.squeeze(0).cpu().numpy()

    # ---- internal -----------------------------------------------------------

    def _update(self) -> dict[str, float]:
        batch = self._buffer.sample(self._batch_size)
        obs = batch["obs"]
        action = batch["action"]
        reward = batch["reward"]
        next_obs = batch["next_obs"]
        done = batch["done"]

        # ---- critic update ----
        with torch.no_grad():
            next_action, next_log_prob = self._actor.sample(next_obs)
            q1_next = self._q1_target(next_obs, next_action)
            q2_next = self._q2_target(next_obs, next_action)
            q_next = torch.min(q1_next, q2_next) - self._alpha * next_log_prob
            q_target = reward + self._gamma * (1.0 - done) * q_next

        q1_val = self._q1(obs, action)
        q2_val = self._q2(obs, action)
        q1_loss = F.mse_loss(q1_val, q_target)
        q2_loss = F.mse_loss(q2_val, q_target)

        self._q1_opt.zero_grad()
        q1_loss.backward()
        self._q1_opt.step()

        self._q2_opt.zero_grad()
        q2_loss.backward()
        self._q2_opt.step()

        # ---- actor update ----
        new_action, log_prob = self._actor.sample(obs)
        q1_new = self._q1(obs, new_action)
        q2_new = self._q2(obs, new_action)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self._alpha * log_prob - q_new).mean()

        self._actor_opt.zero_grad()
        actor_loss.backward()
        self._actor_opt.step()

        # ---- alpha update ----
        if self._log_alpha is not None:
            alpha_loss = -(self._log_alpha * (log_prob.detach() + self._target_entropy)).mean()
            self._alpha_opt.zero_grad()
            alpha_loss.backward()
            self._alpha_opt.step()
            self._alpha = self._log_alpha.exp().item()

        # ---- soft-update targets ----
        self._soft_update(self._q1, self._q1_target, self._tau)
        self._soft_update(self._q2, self._q2_target, self._tau)

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float((q1_loss + q2_loss).item() / 2.0),
            "alpha": self._alpha,
        }

    def _evaluate(self) -> float:
        env = self._env
        total_return = 0.0
        for _ in range(self._n_eval_ep):
            obs, info = env.reset()
            done = False
            ep_return = 0.0
            while not done:
                action = self.select_action(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                ep_return += reward
            total_return += ep_return
        return total_return / self._n_eval_ep

    @staticmethod
    def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
        for src_p, tgt_p in zip(source.parameters(), target.parameters()):
            tgt_p.data.copy_(tau * src_p.data + (1.0 - tau) * tgt_p.data)
