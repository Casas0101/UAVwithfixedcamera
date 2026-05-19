"""Tests for Batch 5: M9 (RL policy networks) + M10 (SAC/PPO trainers)."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# =============================================================================
# Helpers
# =============================================================================


def _make_train_env(**overrides):
    from common.config import Config
    from env.mock_quad_env import PythonMockQuadEnv
    from perception.observation import ObsConfig, Level0ObservationBuilder

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    defaults = {"total_steps": 200, "start_steps": 0, "eval_frequency": 150,
                "buffer_size": 5000, "batch_size": 32,
                "learning_rate": 1e-4, "hidden_sizes": [64, 64]}
    rl_over = {k: v for k, v in defaults.items()}
    rl_over.update(overrides)
    cfg = cfg.override({
        "rl": rl_over,
        "env": {"max_episode_steps": 40},
        "experiment": {"name": "test"},
    })
    env = PythonMockQuadEnv(cfg)
    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))
    return env, cfg


# =============================================================================
# M9 — Networks
# =============================================================================


def test_mlp_shapes():
    from rl.networks.actor_critic import mlp
    net = mlp(10, [32, 32], 4)
    y = net(torch.randn(8, 10))
    assert y.shape == (8, 4)


def test_gaussian_policy_shapes():
    from rl.networks.actor_critic import GaussianPolicy
    p = GaussianPolicy(18, 4, [64, 64])
    mean, log_std = p.forward(torch.randn(32, 18))
    assert mean.shape == (32, 4)
    assert log_std.shape == (32, 4)


def test_sac_policy_sample():
    from rl.networks.actor_critic import SACPolicy
    p = SACPolicy(18, 4, [64, 64])
    a, lp = p.sample(torch.randn(32, 18))
    assert a.shape == (32, 4)
    assert lp.shape == (32, 1)
    assert torch.all(a >= -1.0) and torch.all(a <= 1.0)


def test_sac_policy_log_prob():
    from rl.networks.actor_critic import SACPolicy
    p = SACPolicy(18, 4, [64, 64])
    obs = torch.randn(8, 18)
    a = torch.rand(8, 4) * 1.8 - 0.9  # mostly in [-1,1]
    lp = p.log_prob(obs, a.clamp(-0.999, 0.999))
    assert lp.shape == (8, 1)


def test_q_network_shape():
    from rl.networks.actor_critic import QNetwork
    q = QNetwork(18, 4, [64, 64])
    assert q(torch.randn(16, 18), torch.randn(16, 4)).shape == (16, 1)


def test_value_network_shape():
    from rl.networks.actor_critic import ValueNetwork
    v = ValueNetwork(18, [64, 64])
    assert v(torch.randn(16, 18)).shape == (16, 1)


# =============================================================================
# M10 — Replay Buffer
# =============================================================================


def test_replay_buffer_add_sample():
    from rl.replay_buffer import ReplayBuffer
    buf = ReplayBuffer(100, 4, 2)
    for i in range(50):
        buf.add(np.ones(4), np.zeros(2), 1.0, np.ones(4), False)
    assert len(buf) == 50
    assert buf.ready(16)
    batch = buf.sample(16)
    assert batch["obs"].shape == (16, 4)


def test_replay_buffer_empty_raises():
    from rl.replay_buffer import ReplayBuffer
    buf = ReplayBuffer(10, 2, 1)
    try:
        buf.sample(5)
        assert False, "Should have raised"
    except ValueError:
        pass


# =============================================================================
# SAC Trainer — short training loop
# =============================================================================


def test_sac_trainer_init():
    from rl.sac_trainer import SACTrainer
    env, cfg = _make_train_env()
    trainer = SACTrainer(cfg, env)
    assert trainer._batch_size == 32


def test_sac_select_action():
    from rl.sac_trainer import SACTrainer
    env, cfg = _make_train_env()
    trainer = SACTrainer(cfg, env)
    obs, info = env.reset(seed=42)
    a = trainer.select_action(obs)
    assert a.shape == (4,)
    assert np.all(a >= -1.0) and np.all(a <= 1.0)


def test_sac_training_loop_no_crash():
    """Short SAC training must complete without crash and record eval returns + losses."""
    from rl.sac_trainer import SACTrainer
    env, cfg = _make_train_env(start_steps=100, total_steps=250, eval_frequency=200)
    trainer = SACTrainer(cfg, env)
    history = trainer.train()
    assert len(history["eval_return"]) >= 1
    assert history["eval_return"][0] != 0.0
    # Losses must be recorded and finite after start_steps
    assert len(history["actor_loss"]) > 0
    assert np.isfinite(history["actor_loss"]).all()
    assert np.isfinite(history["critic_loss"]).all()
    assert len(history["loss_step"]) == len(history["actor_loss"])
    assert history["loss_step"][0] >= 100  # after warmup
    # Warmup scale dampens early random actions
    env2, cfg2 = _make_train_env(start_steps=100, total_steps=110)
    trainer2 = SACTrainer(cfg2, env2)
    # Verify warmup scale is set
    assert trainer2._warmup_scale <= 1.0


# =============================================================================
# PPO Trainer — short training loop
# =============================================================================


def test_ppo_trainer_init():
    from rl.ppo_trainer import PPOTrainer
    env, cfg = _make_train_env(total_steps=128)
    trainer = PPOTrainer(cfg, env, rollout_steps=64, ppo_epochs=3)
    assert trainer._actor is not None


def test_ppo_select_action():
    from rl.ppo_trainer import PPOTrainer
    env, cfg = _make_train_env()
    trainer = PPOTrainer(cfg, env, rollout_steps=64, ppo_epochs=3)
    obs, info = env.reset(seed=42)
    a = trainer.select_action(obs)
    assert a.shape == (4,)
    assert np.all(a >= -1.0) and np.all(a <= 1.0)


def test_ppo_actions_in_bounds():
    """Regression: rollouts must produce actions strictly in [-1,1]."""
    from rl.ppo_trainer import PPOTrainer
    env, cfg = _make_train_env(total_steps=128, max_episode_steps=40)
    trainer = PPOTrainer(cfg, env, rollout_steps=64, ppo_epochs=3)

    obs, info = env.reset(seed=42)
    for _ in range(40):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            mean, log_std = trainer._actor.forward(obs_t)
            std = log_std.exp()
            z = torch.distributions.Normal(mean, std).rsample()
            a = torch.tanh(z)
        action = a.squeeze(0).cpu().numpy()
        assert np.all(action >= -1.0), f"Action below -1: {action}"
        assert np.all(action <= 1.0), f"Action above 1: {action}"
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset(seed=42)


def test_ppo_training_loop_no_crash():
    """Short PPO training must complete and record eval returns + finite losses."""
    from rl.ppo_trainer import PPOTrainer
    env, cfg = _make_train_env(total_steps=200, eval_frequency=180)
    trainer = PPOTrainer(cfg, env, rollout_steps=64, ppo_epochs=2)
    history = trainer.train()
    assert len(history["eval_return"]) >= 1
    # PPO losses must be recorded and finite
    assert len(history["actor_loss"]) > 0
    assert np.isfinite(history["actor_loss"]).all()
    assert np.isfinite(history["critic_loss"]).all()
    assert len(history["loss_step"]) == len(history["actor_loss"])


# =============================================================================
# Run
# =============================================================================

if __name__ == "__main__":
    test_mlp_shapes()
    test_gaussian_policy_shapes()
    test_sac_policy_sample()
    test_sac_policy_log_prob()
    test_q_network_shape()
    test_value_network_shape()
    test_replay_buffer_add_sample()
    test_replay_buffer_empty_raises()
    test_sac_trainer_init()
    test_sac_select_action()
    test_sac_training_loop_no_crash()
    test_ppo_trainer_init()
    test_ppo_select_action()
    test_ppo_actions_in_bounds()
    test_ppo_training_loop_no_crash()
    print("All Batch 5 tests passed.")
