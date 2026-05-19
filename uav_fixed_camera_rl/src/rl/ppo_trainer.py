"""M10 — PPO Trainer for Method D (reward-only RL, on-policy).

A lightweight PPO implementation using GAE and clipped surrogate objective.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from rl.networks.actor_critic import GaussianPolicy, ValueNetwork


class PPOTrainer:
    """Proximal Policy Optimisation trainer.

    On-policy: collects rollouts, computes GAE, performs K epochs of updates.
    """

    def __init__(
        self,
        config: Any,
        env,
        rollout_steps: int = 2048,
        ppo_epochs: int = 10,
        clip_eps: float = 0.2,
        gae_lambda: float = 0.95,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
    ):
        self._cfg = config
        rl_cfg = config.rl
        self._env = env

        self._obs_dim = int(env.observation_space.shape[0])
        self._action_dim = int(env.action_space.shape[0])

        hidden = list(getattr(rl_cfg, "hidden_sizes", [256, 256]))
        act_fn = str(getattr(rl_cfg, "activation", "relu"))

        self._actor = GaussianPolicy(self._obs_dim, self._action_dim, hidden, act_fn)
        self._critic = ValueNetwork(self._obs_dim, hidden, act_fn)

        lr = float(getattr(rl_cfg, "learning_rate", 3e-4))
        self._opt = optim.Adam(
            list(self._actor.parameters()) + list(self._critic.parameters()), lr=lr,
        )

        self._gamma = float(getattr(rl_cfg, "gamma", 0.99))
        self._rollout_steps = rollout_steps
        self._ppo_epochs = ppo_epochs
        self._clip_eps = clip_eps
        self._gae_lambda = gae_lambda
        self._entropy_coef = entropy_coef
        self._value_coef = value_coef
        self._max_grad_norm = max_grad_norm

        self._total_steps = int(getattr(rl_cfg, "total_steps", 1_000_000))
        self._eval_freq = int(getattr(rl_cfg, "eval_frequency", 10_000))
        self._n_eval_ep = int(getattr(rl_cfg, "n_eval_episodes", 10))

        self._logger = None

    def set_logger(self, logger) -> None:
        self._logger = logger

    def train(self) -> dict[str, list]:
        env = self._env
        total_step = 0
        history: dict[str, list[float]] = {
            "step": [], "actor_loss": [], "critic_loss": [],
            "eval_return": [], "loss_step": [],
        }

        while total_step < self._total_steps:
            rollout = self._collect_rollout()
            total_step += len(rollout["obs"])

            for _ in range(self._ppo_epochs):
                loss_info = self._update(rollout)
                history["loss_step"].append(total_step)
                history["actor_loss"].append(loss_info["actor_loss"])
                history["critic_loss"].append(loss_info["critic_loss"])

            if total_step % self._eval_freq < self._rollout_steps:
                eval_return = self._evaluate()
                history["step"].append(total_step)
                history["eval_return"].append(eval_return)
                if self._logger:
                    self._logger.log_scalar("eval/episode_return", eval_return, total_step)

        return history

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        with torch.no_grad():
            mean, _ = self._actor.forward(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        action = torch.tanh(mean) if not deterministic else torch.tanh(mean)  # clamp to [-1,1] implicitly
        return torch.clamp(action.squeeze(0), -1.0, 1.0).cpu().numpy()

    # ---- internal -----------------------------------------------------------

    def _collect_rollout(self) -> dict[str, torch.Tensor]:
        env = self._env
        obs_list, action_list, reward_list, done_list = [], [], [], []
        log_prob_list, value_list = [], []

        obs, info = env.reset()
        for _ in range(self._rollout_steps):
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                mean, log_std = self._actor.forward(obs_t)
                std = log_std.exp()
                dist = torch.distributions.Normal(mean, std)
                z = dist.rsample()
                a = torch.tanh(z)
                log_p_z = dist.log_prob(z).sum(dim=-1, keepdim=True)
                log_p = log_p_z - torch.log(1.0 - a.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
                value = self._critic(obs_t)

            action = a.squeeze(0).cpu().numpy()
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            obs_list.append(obs)
            action_list.append(action)
            reward_list.append(reward)
            done_list.append(float(done))
            log_prob_list.append(log_p.item())
            value_list.append(value.item())

            if done:
                obs, info = env.reset()
            else:
                obs = next_obs

        # Final value for GAE
        with torch.no_grad():
            final_val = self._critic(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).item()

        # Compute GAE
        returns, advantages = self._compute_gae(
            reward_list, value_list, done_list, final_val,
        )

        return {
            "obs": torch.as_tensor(np.array(obs_list), dtype=torch.float32),
            "action": torch.as_tensor(np.array(action_list), dtype=torch.float32),
            "log_prob_old": torch.as_tensor(log_prob_list, dtype=torch.float32).unsqueeze(-1),
            "returns": torch.as_tensor(returns, dtype=torch.float32).unsqueeze(-1),
            "advantages": torch.as_tensor(advantages, dtype=torch.float32).unsqueeze(-1),
        }

    def _update(self, rollout: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = rollout["obs"]
        action = rollout["action"]
        log_prob_old = rollout["log_prob_old"]
        returns = rollout["returns"]
        advantages = rollout["advantages"]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Compute log_prob for stored action with tanh correction
        mean, log_std = self._actor.forward(obs)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        z = torch.atanh(action.clamp(-0.999, 0.999))
        log_prob = dist.log_prob(z).sum(dim=-1, keepdim=True)
        log_prob = log_prob - torch.log(1.0 - action.pow(2) + 1e-6).sum(dim=-1, keepdim=True)

        ratio = (log_prob - log_prob_old).exp()
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self._clip_eps, 1.0 + self._clip_eps) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()

        # Entropy bonus
        entropy = dist.entropy().sum(dim=-1, keepdim=True).mean()

        # Critic loss
        values = self._critic(obs)
        critic_loss = F.mse_loss(values, returns)

        loss = actor_loss + self._value_coef * critic_loss - self._entropy_coef * entropy

        self._opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(self._actor.parameters()) + list(self._critic.parameters()), self._max_grad_norm)
        self._opt.step()

        return {"actor_loss": float(actor_loss.item()), "critic_loss": float(critic_loss.item())}

    def _compute_gae(
        self,
        rewards: list[float],
        values: list[float],
        dones: list[float],
        final_value: float,
    ) -> tuple[list[float], list[float]]:
        T = len(rewards)
        returns = [0.0] * T
        advantages = [0.0] * T
        gae = 0.0
        next_value = final_value
        for t in reversed(range(T)):
            delta = rewards[t] + self._gamma * next_value * (1.0 - dones[t]) - values[t]
            gae = delta + self._gamma * self._gae_lambda * (1.0 - dones[t]) * gae
            returns[t] = gae + values[t]
            advantages[t] = gae
            next_value = values[t]
        return returns, advantages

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
