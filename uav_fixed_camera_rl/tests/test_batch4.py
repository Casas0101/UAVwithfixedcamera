"""Tests for Batch 4: M7 Baseline Controllers A, B, C."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _make_info(u=360.0, v=240.0, fov_margin=100.0, A_px=500.0, B_t=1.0, alpha=0.1, Z_C=20.0):
    return {
        "u": u, "v": v,
        "fov_margin": fov_margin,
        "A_px": A_px,
        "B_t": B_t,
        "alpha": alpha,
        "Z_C": Z_C,
        "in_fov": True,
        "Q_t": 0.9,
    }


def _make_obs(p_rel_x=20.0):
    """Return a minimal 18-D obs for baselines that need it."""
    obs = np.zeros(18, dtype=np.float32)
    # obs[0:2] = e_img, obs[15:18] = p_rel / d_max
    obs[15] = p_rel_x / 50.0  # target ahead
    return obs


# =============================================================================
# Baseline A — Position Tracking
# =============================================================================


def test_baseline_a_ahead():
    from control.baselines import BaselineA
    bl = BaselineA()
    obs = _make_obs(p_rel_x=20.0)  # target 20m ahead
    action = bl.compute_action(obs)
    assert action.shape == (4,)
    assert -1.0 <= action[0] <= 1.0
    # Target ahead (x>0) → forward velocity
    assert action[0] > 0


def test_baseline_a_behind():
    from control.baselines import BaselineA
    bl = BaselineA()
    obs = _make_obs(p_rel_x=-20.0)  # target 20m behind
    action = bl.compute_action(obs)
    assert action[0] < 0


def test_baseline_a_zero_error():
    from control.baselines import BaselineA
    bl = BaselineA()
    obs = np.zeros(18, dtype=np.float32)
    action = bl.compute_action(obs)
    assert np.allclose(action, 0.0)


def test_baseline_a_clamped():
    from control.baselines import BaselineA
    bl = BaselineA(K_p_xy=10.0)
    # Large error should clamp to ±1
    obs = np.zeros(18, dtype=np.float32)
    obs[15] = 1000.0 / 50.0  # very far ahead
    action = bl.compute_action(obs)
    assert np.all(action >= -1.0)
    assert np.all(action <= 1.0)


# =============================================================================
# Baseline B — Image Servoing
# =============================================================================


def test_baseline_b_center():
    from control.baselines import BaselineB
    bl = BaselineB(cx=360, cy=240, W=720, H=480)
    info = _make_info(u=360, v=240)  # centered
    action = bl.compute_action(np.zeros(18), info)
    assert action[0] == 0.0
    assert action[1] == 0.0


def test_baseline_b_right_target():
    from control.baselines import BaselineB
    bl = BaselineB(cx=360, cy=240, W=720, H=480)
    info = _make_info(u=540, v=240)  # right of centre
    action = bl.compute_action(np.zeros(18), info)
    # u > cx → need negative vx to bring target back left
    assert action[0] < 0


def test_baseline_b_from_config():
    from common.config import Config
    from control.baselines import BaselineB

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    bl = BaselineB.from_config(cfg.camera, cfg.quadrotor)

    assert bl._cx == 360.0
    assert bl._cy == 240.0


# =============================================================================
# Baseline C — Quality-aware Rule
# =============================================================================


def test_baseline_c_default_centering():
    from control.baselines import BaselineC
    bl = BaselineC()
    info = _make_info(u=540, v=240)
    action = bl.compute_action(np.zeros(18), info)
    assert action[0] < 0  # servo left


def test_baseline_c_fov_emergency():
    from control.baselines import BaselineC
    bl = BaselineC(fov_margin_threshold=50.0)
    # Target near FOV border → aggressive centring
    info_near = _make_info(u=540, v=240, fov_margin=20.0)
    info_safe = _make_info(u=540, v=240, fov_margin=100.0)

    act_near = bl.compute_action(np.zeros(18), info_near)
    act_safe = bl.compute_action(np.zeros(18), info_safe)

    # FOV emergency should give larger correction magnitude
    assert abs(act_near[0]) > abs(act_safe[0])


def test_baseline_c_area_rule():
    from control.baselines import BaselineC
    bl = BaselineC(A_min=200.0, descend_rate=0.5)
    # Small pixel area → descend
    info_small = _make_info(A_px=50.0)   # below threshold
    info_large = _make_info(A_px=500.0)  # above threshold

    act_small = bl.compute_action(np.zeros(18), info_small)
    act_large = bl.compute_action(np.zeros(18), info_large)

    assert act_small[2] < 0.0  # negative vz = descend
    assert act_large[2] == 0.0


def test_baseline_c_blur_rule():
    from control.baselines import BaselineC
    bl = BaselineC(B_max=5.0, blur_reduction=0.5, K_servo=2.0)
    # High blur → reduced velocities
    info_blur = _make_info(u=540, v=240, B_t=10.0)  # above max
    info_clean = _make_info(u=540, v=240, B_t=1.0)

    act_blur = bl.compute_action(np.zeros(18), info_blur)
    act_clean = bl.compute_action(np.zeros(18), info_clean)

    assert abs(act_blur[0]) < abs(act_clean[0])


def test_baseline_c_view_angle_rule():
    from control.baselines import BaselineC
    bl = BaselineC(alpha_max_deg=30.0, K_yaw=1.0)
    # Large view angle → yaw toward target
    info_wide = _make_info(u=540, v=240, alpha=np.radians(40.0))
    info_narrow = _make_info(u=540, v=240, alpha=np.radians(10.0))

    act_wide = bl.compute_action(np.zeros(18), info_wide)
    act_narrow = bl.compute_action(np.zeros(18), info_narrow)

    assert abs(act_wide[3]) > abs(act_narrow[3])


def test_baseline_c_no_info():
    from control.baselines import BaselineC
    bl = BaselineC()
    action = bl.compute_action(np.zeros(18), None)
    assert np.allclose(action, 0.0)


# =============================================================================
# Integration: baselines run in env
# =============================================================================


def _integration_env_and_baseline(baseline_cls, **kwargs):
    from common.config import Config
    from env.mock_quad_env import PythonMockQuadEnv
    from perception.observation import ObsConfig, Level0ObservationBuilder

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    env = PythonMockQuadEnv(cfg)
    obs_cfg = ObsConfig.from_config(cfg)
    env.set_obs_builder(Level0ObservationBuilder(obs_cfg))

    bl = baseline_cls(**kwargs)
    return env, bl


def test_baseline_a_in_env():
    from control.baselines import BaselineA
    env, bl = _integration_env_and_baseline(BaselineA)
    obs, info = env.reset(seed=42)
    for _ in range(20):
        action = bl.compute_action(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        assert action.shape == (4,)
        if terminated:
            break


def test_baseline_b_in_env():
    from control.baselines import BaselineB
    env, bl = _integration_env_and_baseline(BaselineB, cx=360, cy=240, W=720, H=480)
    obs, info = env.reset(seed=42)
    for _ in range(20):
        action = bl.compute_action(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            break


def test_baseline_c_in_env():
    from control.baselines import BaselineC
    env, bl = _integration_env_and_baseline(BaselineC)
    obs, info = env.reset(seed=42)
    for _ in range(20):
        action = bl.compute_action(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            break


# =============================================================================
# Run
# =============================================================================

if __name__ == "__main__":
    test_baseline_a_ahead()
    test_baseline_a_behind()
    test_baseline_a_zero_error()
    test_baseline_a_clamped()
    test_baseline_b_center()
    test_baseline_b_right_target()
    test_baseline_b_from_config()
    test_baseline_c_default_centering()
    test_baseline_c_fov_emergency()
    test_baseline_c_area_rule()
    test_baseline_c_blur_rule()
    test_baseline_c_view_angle_rule()
    test_baseline_c_no_info()
    test_baseline_a_in_env()
    test_baseline_b_in_env()
    test_baseline_c_in_env()
    print("All Batch 4 tests passed.")
