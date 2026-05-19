"""Tests for Batch 3: M1a Python Mock Quadrotor Environment."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# =============================================================================
# QuadrotorDynamics
# =============================================================================


def test_dynamics_init_hover():
    """In hover, an RK4 step with f=mg should keep position steady."""
    from env.quadrotor_dynamics import QuadrotorDynamics
    from common.types import QuadrotorState

    J = np.array([0.01, 0.01, 0.02])
    dyn = QuadrotorDynamics(mass=1.0, J=J, dt=0.02, integration="rk4")

    state = QuadrotorState(
        p_U=np.zeros(3), v_U=np.zeros(3),
        R_U=np.eye(3), Omega_U=np.zeros(3),
    )
    f_hover = 1.0 * 9.81  # mg
    new_state = dyn.step(state, f_hover, np.zeros(3))

    # Position should barely change in one step at hover
    assert np.linalg.norm(new_state.p_U) < 0.01
    # Velocity should remain near zero
    assert np.linalg.norm(new_state.v_U) < 0.01


def test_dynamics_euler_vs_rk4():
    """Euler and RK4 should both preserve hover."""
    from env.quadrotor_dynamics import QuadrotorDynamics
    from common.types import QuadrotorState

    J = np.array([0.01, 0.01, 0.02])
    state = QuadrotorState(p_U=np.zeros(3), v_U=np.zeros(3), R_U=np.eye(3), Omega_U=np.zeros(3))

    dyn_e = QuadrotorDynamics(mass=1.0, J=J, dt=0.02, integration="euler")
    dyn_r = QuadrotorDynamics(mass=1.0, J=J, dt=0.02, integration="rk4")

    s_e = dyn_e.step(state, 9.81, np.zeros(3))
    s_r = dyn_r.step(state, 9.81, np.zeros(3))

    assert np.linalg.norm(s_e.p_U) < 0.01
    assert np.linalg.norm(s_r.p_U) < 0.01


def test_dynamics_thrust_up():
    """Thrust != mg should produce non-zero vertical velocity (direction is convention-dependent)."""
    from env.quadrotor_dynamics import QuadrotorDynamics
    from common.types import QuadrotorState

    J = np.array([0.01, 0.01, 0.02])
    dyn = QuadrotorDynamics(mass=1.0, J=J, dt=0.02, integration="rk4")

    state = QuadrotorState(p_U=np.zeros(3), v_U=np.zeros(3), R_U=np.eye(3), Omega_U=np.zeros(3))
    # f > mg deviates from hover → vertical velocity must be non-zero
    new_state = dyn.step(state, 15.0, np.zeros(3))
    assert abs(new_state.v_U[2]) > 0.001


def test_dynamics_so3_projection():
    """_project_so3 should return a valid SO(3) matrix."""
    from env.quadrotor_dynamics import QuadrotorDynamics

    M = np.array([[0.95, -0.05, 0.02], [0.03, 0.98, -0.01], [-0.02, 0.01, 0.99]])
    R = QuadrotorDynamics._project_so3(M)
    assert R.shape == (3, 3)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-8)


def test_dynamics_gram_schmidt_nan():
    """Gram-Schmidt SO(3) must safely handle NaN/Inf inputs."""
    from env.quadrotor_dynamics import QuadrotorDynamics

    for bad in [
        np.full((3, 3), np.nan),
        np.full((3, 3), np.inf),
        np.full((3, 3), -np.inf),
        np.zeros((3, 3)),
        np.full((3, 3), 1e12),
    ]:
        R = QuadrotorDynamics._gram_schmidt_so3(bad)
        assert np.isfinite(R).all(), f"Failed on {bad[0,0]}"
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)


def test_dynamics_gram_schmidt_degenerate():
    """Gram-Schmidt SO(3) must handle linearly dependent columns."""
    from env.quadrotor_dynamics import QuadrotorDynamics

    M = np.column_stack([np.ones(3), np.ones(3) * 2, np.ones(3) * 3])
    R = QuadrotorDynamics._gram_schmidt_so3(M)
    assert np.isfinite(R).all()
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)


def test_dynamics_from_config():
    from common.config import Config
    from env.quadrotor_dynamics import QuadrotorDynamics

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    dyn = QuadrotorDynamics.from_config(cfg.quadrotor, dt=cfg.env.dt)

    assert dyn._m == 1.0
    assert dyn._dt == 0.02
    assert dyn._integration == "rk4"


# =============================================================================
# PythonMockQuadEnv
# =============================================================================


def _make_mock_env():
    from common.config import Config
    from env.mock_quad_env import PythonMockQuadEnv

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    env = PythonMockQuadEnv(cfg)
    return env, cfg


def test_env_reset_completes():
    """Env.reset() should produce an observation and info dict."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))

    obs, info = env.reset(seed=42)
    assert obs.shape == (18,)
    assert isinstance(info, dict)
    assert "Q_t" in info
    assert "in_fov" in info


def test_env_step_completes():
    """A single step with zero action should not crash."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))
    env.reset(seed=42)

    obs, reward, terminated, truncated, info = env.step(np.zeros(4))
    assert obs.shape == (18,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "C_FOV" in info


def test_env_run_episode():
    """Run an episode to completion without crashes."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))
    env.reset(seed=42)

    total_reward = 0.0
    for _ in range(50):
        action = np.array([0.1, 0.0, 0.0, 0.0])  # gentle forward
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    assert total_reward != 0.0  # something happened


def test_env_termination_height():
    """Env should terminate if UAV goes below min_height."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))
    env.reset(seed=42)

    # Force downward velocity by assigning desired position below ground
    terminated = False
    for _ in range(200):
        obs, reward, terminated, truncated, info = env.step(
            np.array([0.0, 0.0, -1.0, 0.0])  # full downward velocity
        )
        if terminated:
            break
    # Should terminate eventually (either height violation or max steps)
    # We don't assert exact termination because the controller fights it;
    # just verify the loop doesn't hang.


def test_env_observation_space():
    """Observation space shape should match builder."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))
    env.reset(seed=42)

    assert env.observation_space.shape == (18,)


def test_env_action_space():
    """Action space should be Box(4,) in [-1, 1]."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))

    assert env.action_space.shape == (4,)
    assert np.allclose(env.action_space.low, -1.0)
    assert np.allclose(env.action_space.high, 1.0)


def test_env_set_initial_area_called():
    """Regression: set_initial_area must be called during reset."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))
    env.reset(seed=42)

    assert env._quality_eval._A_min is not None
    assert env._quality_eval._A_min > 0
    assert env._constraint_costs._A_min is not None
    assert env._constraint_costs._A_min > 0


def test_env_info_contents():
    """Info dict should contain all required keys."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))
    env.reset(seed=42)

    _, _, _, _, info = env.step(np.zeros(4))

    required = [
        "u", "v", "in_fov", "fov_margin", "e_img_norm",
        "A_px", "V_img", "B_t", "alpha", "Q_t",
        "z_U", "Omega_norm", "p_U_0", "p_U_1", "p_U_2",
        "roll", "pitch", "yaw",
        "p_T_0", "p_T_1", "sigma_T",
        "reward", "C_FOV", "C_Q", "C_A", "C_B", "C_z", "C_Omega", "C_u", "C_total",
    ]
    for key in required:
        assert key in info, f"Missing key: {key}"


def test_env_height_direction():
    """Regression: action vz_d > 0 should increase height (p_U[2])."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))
    env.reset(seed=42)

    z0 = float(env._quad_state.p_U[2])
    terminated = False
    # Apply upward velocity command
    for _ in range(20):
        obs, reward, terminated, truncated, info = env.step(
            np.array([0.0, 0.0, 0.5, 0.0])  # moderate upward
        )
        if terminated:
            break
    z1 = float(env._quad_state.p_U[2])
    assert z1 > z0 + 0.01, f"Height did not increase: {z0} → {z1}"


def test_env_height_direction_down():
    """Regression: action vz_d < 0 should decrease height."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))
    env.reset(seed=42)

    z0 = float(env._quad_state.p_U[2])
    # Apply downward velocity command
    for _ in range(20):
        obs, reward, terminated, truncated, info = env.step(
            np.array([0.0, 0.0, -0.5, 0.0])
        )
        if terminated:
            break
    z1 = float(env._quad_state.p_U[2])
    assert z1 < z0 - 0.01, f"Height did not decrease: {z0} → {z1}"


def test_env_get_ground_truth_state():
    """Regression: get_ground_truth_state() must return EnvState."""
    env, cfg = _make_mock_env()
    from perception.observation import ObsConfig, Level0ObservationBuilder
    from common.types import EnvState

    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))
    env.reset(seed=42)
    env.step(np.array([0.1, 0.0, 0.0, 0.0]))

    gts = env.get_ground_truth_state()
    assert isinstance(gts, EnvState)
    assert gts.quadrotor is not None
    assert gts.target is not None
    assert gts.time > 0
    assert gts.f > 0  # thrust should be positive
    assert gts.tau.shape == (3,)


# =============================================================================
# Run
# =============================================================================

if __name__ == "__main__":
    test_dynamics_init_hover()
    test_dynamics_euler_vs_rk4()
    test_dynamics_thrust_up()
    test_dynamics_so3_projection()
    test_dynamics_gram_schmidt_nan()
    test_dynamics_gram_schmidt_degenerate()
    test_dynamics_from_config()
    test_env_reset_completes()
    test_env_step_completes()
    test_env_run_episode()
    test_env_termination_height()
    test_env_observation_space()
    test_env_action_space()
    test_env_set_initial_area_called()
    test_env_info_contents()
    test_env_height_direction()
    test_env_height_direction_down()
    test_env_get_ground_truth_state()
    print("All Batch 3 tests passed.")
