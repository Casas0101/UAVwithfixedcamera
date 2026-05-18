"""Tests for Batch 2: M4 (quality), M5 (observation), M8 (reward/cost), M13 (logging)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# =============================================================================
# M4 — Imaging Quality Evaluator
# =============================================================================


def _make_quality_evaluator():
    from common.types import CameraIntrinsics, CameraExtrinsics
    from perception.imaging_quality import ImagingQualityEvaluator

    ci = CameraIntrinsics(fx=500.0, fy=500.0, cx=360.0, cy=240.0, width=720, height=480)
    R_CB = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    ce = CameraExtrinsics(R_CB=R_CB, p_CB=np.zeros(3))
    ev = ImagingQualityEvaluator(
        intrinsics=ci, extrinsics=ce,
        A_T=0.5, A_min_ratio=0.3, B_max=5.0, alpha_max_rad=np.radians(30), t_exp=0.01,
    )
    ev.set_initial_area(500.0)  # A_min = 0.3 * 500 = 150
    return ev


def test_m4_pixel_area():
    ev = _make_quality_evaluator()
    A = ev._compute_pixel_area(Z_C=10.0)
    # A = 500*500*0.5 / 100 = 1250
    assert 1200 < A < 1300
    assert ev._compute_pixel_area(Z_C=0) == 0.0


def test_m4_center_error():
    ev = _make_quality_evaluator()
    e = ev._compute_center_error(360.0, 240.0)
    assert np.allclose(e, [0, 0])
    e = ev._compute_center_error(720, 480)
    assert np.allclose(np.abs(e), [1.0, 1.0])


def test_m4_view_angle():
    from common.types import CameraIntrinsics, CameraExtrinsics
    from perception.imaging_quality import ImagingQualityEvaluator

    ci = CameraIntrinsics(fx=500, fy=500, cx=360, cy=240, width=720, height=480)
    R_CB = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    ce = CameraExtrinsics(R_CB=R_CB, p_CB=np.zeros(3))
    ev = ImagingQualityEvaluator(
        intrinsics=ci, extrinsics=ce,
        A_T=0.5, A_min_ratio=0.3, B_max=5, alpha_max_rad=np.radians(30), t_exp=0.01,
    )
    ev.set_initial_area(500.0)

    # UAV at (0,0,10), camera looks down, target directly below at (0,0,0)
    p_U = np.array([0, 0, 10.0])
    R_U = np.eye(3)
    p_T = np.array([0, 0, 0.0])
    alpha = ev._compute_view_angle(p_U, R_U, p_T)
    assert alpha < 0.01  # nearly 0 — looking straight at it


def test_m4_image_velocity():
    ev = _make_quality_evaluator()
    V = ev._compute_image_velocity(360, 240, 360, 240, dt=0.02)
    assert V == 0.0
    V = ev._compute_image_velocity(370, 240, 360, 240, dt=0.02)
    assert V == 500.0  # 10 px / 0.02 s


def test_m4_full_evaluate():
    from common.types import ImageProjection

    ev = _make_quality_evaluator()
    proj = ImageProjection(u=360.0, v=240.0, Z_C=10.0, in_fov=True)

    quality = ev.evaluate(
        p_U=np.array([0, 0, 10.0]),
        R_U=np.eye(3),
        p_T=np.array([0, 0, 0.0]),
        proj=proj,
        u_prev=360.0,
        v_prev=240.0,
        dt=0.02,
    )

    assert 0 <= quality.Q_t <= 1.0
    assert quality.A_px > 0
    assert quality.V_img == 0.0
    assert quality.B_t == 0.0
    assert 0 <= quality.Q_res <= 1.0
    assert 0 <= quality.Q_center <= 1.0


def test_m4_quality_blur_penalty():
    from common.types import ImageProjection

    ev = _make_quality_evaluator()
    proj = ImageProjection(u=360.0, v=240.0, Z_C=10.0, in_fov=True)

    # fast movement → high V_img → high B_t
    quality = ev.evaluate(
        p_U=np.array([0, 0, 10.0]),
        R_U=np.eye(3),
        p_T=np.array([0, 0, 0.0]),
        proj=proj,
        u_prev=260.0, v_prev=240.0,  # 100 px shift
        dt=0.02,
    )
    # V_img = 100/0.02 = 5000, B_t = 0.01*5000 = 50 > B_max=5 → Q_blur < 1
    assert quality.Q_blur < 1.0
    assert quality.V_img > 1000


def test_m4_from_config():
    from common.config import Config
    from perception.imaging_quality import ImagingQualityEvaluator

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    ev = ImagingQualityEvaluator.from_config(cfg.camera, cfg.target, cfg.constraints)

    assert ev._A_T == 0.5
    assert ev._B_max == 5.0
    assert ev._t_exp == 0.01
    assert ev._A_min_ratio == 0.3
    # A_min is None until set_initial_area() is called
    assert ev._A_min is None
    ev.set_initial_area(1000.0)
    assert ev._A_min == 300.0  # 0.3 * 1000


# =============================================================================
# M5 — Observation Builder
# =============================================================================


def test_m5_level0_obs_shape():
    from common.config import Config
    from common.types import QuadrotorState, TargetState, ImageProjection, ImagingQuality
    from perception.observation import ObsConfig, Level0ObservationBuilder

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    obs_cfg = ObsConfig.from_config(cfg)
    builder = Level0ObservationBuilder(obs_cfg)

    qs = QuadrotorState(
        p_U=np.array([0.0, 0.0, 10.0]),
        v_U=np.array([1.0, 0.0, 0.0]),
        R_U=np.eye(3),
        Omega_U=np.array([0.1, 0.0, 0.0]),
    )
    ts = TargetState(
        p_T=np.array([20.0, 0.0, 0.0]),
        v_T=np.array([0.0, 0.0, 0.0]),
        a_T=np.zeros(3),
        sigma_T="accelerating",
    )
    proj = ImageProjection(u=360, v=240, Z_C=10.0, in_fov=True)
    quality = ImagingQuality(
        Q_t=0.9, A_px=500, B_t=1.0, V_img=50.0,
        e_img=np.array([0.0, 0.0]), alpha=0.1,
        Q_res=0.9, Q_center=1.0, Q_blur=0.95, Q_view=0.95,
    )

    obs = builder.build(qs, ts, proj, quality)
    assert obs.shape == (18,)
    assert obs.dtype == np.float32
    # e_img at center should be near 0
    assert abs(obs[0]) < 0.1
    assert abs(obs[1]) < 0.1


def test_m5_level1_reset():
    from common.config import Config
    from perception.observation import ObsConfig, Level1ObservationBuilder

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    obs_cfg = ObsConfig.from_config(cfg)
    builder = Level1ObservationBuilder(obs_cfg, cfg.observation, cfg.camera)

    builder.reset(seed=42)
    assert len(builder._buffer) == 0


def test_m5_level1_noise_applied():
    """Regression: Level 1 obs[0:2] must differ from clean e_img when noise > 0."""
    from common.config import Config
    from common.types import QuadrotorState, TargetState, ImageProjection, ImagingQuality
    from perception.observation import ObsConfig, Level0ObservationBuilder, Level1ObservationBuilder

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    obs_cfg = ObsConfig.from_config(cfg)

    # Override observation section for aggressive noise
    from unittest.mock import MagicMock
    noisy_obs_cfg = MagicMock()
    noisy_obs_cfg.pixel_noise_std = 100.0
    noisy_obs_cfg.detection_delay_steps = 0
    noisy_obs_cfg.drop_probability = 0.0

    builder = Level1ObservationBuilder(obs_cfg, noisy_obs_cfg, cfg.camera)
    builder.reset(seed=42)

    qs = QuadrotorState(
        p_U=np.zeros(3), v_U=np.zeros(3), R_U=np.eye(3), Omega_U=np.zeros(3),
    )
    ts = TargetState(
        p_T=np.array([20.0, 0.0, 0.0]),
        v_T=np.zeros(3), a_T=np.zeros(3), sigma_T="accelerating",
    )
    proj = ImageProjection(u=360, v=240, Z_C=10.0, in_fov=True)
    quality = ImagingQuality(
        Q_t=0.9, A_px=500, B_t=1.0, V_img=50.0,
        e_img=np.array([0.0, 0.0]), alpha=0.1,
        Q_res=0.9, Q_center=1.0, Q_blur=0.95, Q_view=0.95,
    )

    # Level 0 baseline
    builder0 = Level0ObservationBuilder(obs_cfg)
    obs0 = builder0.build(qs, ts, proj, quality)

    # Level 1 with noise=100 should differ
    obs1 = builder.build(qs, ts, proj, quality)

    # e_img components should differ significantly
    diff = np.linalg.norm(obs1[0:2] - obs0[0:2])
    assert diff > 0.05, f"Level 1 obs[0:2] not perturbed, diff={diff}"


def test_m5_level1_dropout():
    """Regression: dropout should set obs[0:2] to extreme values."""
    from common.config import Config
    from common.types import QuadrotorState, TargetState, ImageProjection, ImagingQuality
    from perception.observation import ObsConfig, Level1ObservationBuilder

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    obs_cfg = ObsConfig.from_config(cfg)

    from unittest.mock import MagicMock
    drop_obs_cfg = MagicMock()
    drop_obs_cfg.pixel_noise_std = 0.0
    drop_obs_cfg.detection_delay_steps = 0
    drop_obs_cfg.drop_probability = 1.0

    builder = Level1ObservationBuilder(obs_cfg, drop_obs_cfg, cfg.camera)
    builder.reset(seed=42)

    qs = QuadrotorState(
        p_U=np.zeros(3), v_U=np.zeros(3), R_U=np.eye(3), Omega_U=np.zeros(3),
    )
    ts = TargetState(
        p_T=np.array([20.0, 0.0, 0.0]),
        v_T=np.zeros(3), a_T=np.zeros(3), sigma_T="accelerating",
    )
    proj = ImageProjection(u=360, v=240, Z_C=10.0, in_fov=True)
    quality = ImagingQuality(
        Q_t=0.9, A_px=500, B_t=1.0, V_img=50.0,
        e_img=np.zeros(2), alpha=0.1,
        Q_res=0.9, Q_center=1.0, Q_blur=0.95, Q_view=0.95,
    )

    obs1 = builder.build(qs, ts, proj, quality)
    # With dropout, (u,v)=(0,0), so e_img = [(0-360)/360, (0-240)/240] = [-1, -1]
    assert np.isclose(obs1[0], -1.0, atol=0.01)
    assert np.isclose(obs1[1], -1.0, atol=0.01)


# =============================================================================
# M8 — Reward Function & Constraint Costs
# =============================================================================


def test_m8_reward_center():
    from common.config import Config
    from rl.reward import RewardFunction

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    rf = RewardFunction(cfg)

    e_img = np.array([0.5, 0.0])
    r = rf._r_center(e_img)
    # weight_center = 5, W_e = diag(1,1), so r = -5 * (0.25) = -1.25
    assert -1.3 < r < -1.2

    e_img_zero = np.array([0.0, 0.0])
    r_zero = rf._r_center(e_img_zero)
    assert r_zero == 0.0


def test_m8_reward_quality():
    from common.config import Config
    from rl.reward import RewardFunction

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    rf = RewardFunction(cfg)

    # Q_t >= Q_min → 0 penalty
    assert rf._r_quality(0.8) == 0.0
    # Q_t < Q_min → negative
    r = rf._r_quality(0.3)
    assert r < -0.05


def test_m8_reward_full():
    from common.config import Config
    from rl.reward import RewardFunction

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    rf = RewardFunction(cfg)

    r = rf.compute(
        e_img=np.zeros(2),
        Q_t=0.9,
        V_img=0.0,
        Omega_U=np.zeros(3),
        R_U=np.eye(3),
        R_U_ref=np.eye(3),
        action=np.zeros(4),
    )
    # Perfect hover → reward near 0 (no penalty, small effort=0)
    assert -0.1 < r < 0.1


def test_m8_cost_fov():
    from common.config import Config
    from rl.reward import ConstraintCosts

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    cc = ConstraintCosts(cfg)

    costs = cc.compute_all(
        fov_margin=50, Q_t=0.9, A_px=500, B_t=2.0,
        z_U=10.0, Omega_norm=1.0, f=10.0, tau_norm=0.5,
    )
    assert costs["C_FOV"] == 0.0  # margin positive → no cost
    assert costs["C_Q"] == 0.0
    assert costs["C_z"] == 0.0


def test_m8_cost_violations():
    from common.config import Config
    from rl.reward import ConstraintCosts

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    cc = ConstraintCosts(cfg)

    costs = cc.compute_all(
        fov_margin=-10.0,  # violated
        Q_t=0.2,           # below min
        A_px=0.0,          # too small
        B_t=20.0,          # above max
        z_U=1.0,           # below min
        Omega_norm=5.0,    # above max
        f=25.0,            # above max
        tau_norm=2.0,      # above max
    )
    for key in ["C_FOV", "C_Q", "C_B", "C_z", "C_Omega", "C_u"]:
        assert costs[key] > 0, f"{key} should be positive"


def test_m8_cost_total():
    from common.config import Config
    from rl.reward import ConstraintCosts

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    cc = ConstraintCosts(cfg)

    costs = cc.compute_all(
        fov_margin=50, Q_t=1.0, A_px=999, B_t=0.0,
        z_U=10, Omega_norm=0, f=10, tau_norm=0,
    )
    assert costs["C_total"] == 0.0


def test_m8_geodesic_distance():
    from rl.reward import RewardFunction
    from scipy.spatial.transform import Rotation

    R = np.eye(3)
    d = RewardFunction._geodesic_distance(R, R)
    assert d < 1e-10

    R2 = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    d = RewardFunction._geodesic_distance(R, R2)
    assert np.isclose(d, np.radians(30), atol=0.01)


def test_m8_area_constraint_requires_init():
    """Regression: C_A must be 0 before set_initial_area, non-zero after."""
    from common.config import Config
    from rl.reward import ConstraintCosts

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    cc = ConstraintCosts(cfg)

    # Before init: A_min = None → C_A = 0 even for A_px = 0
    costs_no_init = cc.compute_all(
        fov_margin=50, Q_t=1.0, A_px=0.0, B_t=0.0,
        z_U=10, Omega_norm=0, f=10, tau_norm=0,
    )
    assert costs_no_init["C_A"] == 0.0

    # After init: A_px=0 < A_min → violation
    cc.set_initial_area(1000.0)  # A_min = 0.3 * 1000 = 300
    costs_init = cc.compute_all(
        fov_margin=50, Q_t=1.0, A_px=50.0, B_t=0.0,
        z_U=10, Omega_norm=0, f=10, tau_norm=0,
    )
    assert costs_init["C_A"] > 0.0


# =============================================================================
# M13 — Logging & Metrics
# =============================================================================


def test_m13_episode_logger():
    from utils.logger import EpisodeLogger
    import tempfile, shutil

    ep = EpisodeLogger(gamma=0.99)
    ep.reset()

    for i in range(10):
        info = {
            "reward": 0.1,
            "Q_t": 0.9,
            "in_fov": True,
            "C_FOV": 0.0,
            "C_Q": 0.0,
            "C_A": 0.0,
            "C_B": 0.0,
            "C_z": 0.0,
            "C_Omega": 0.0,
            "C_u": 0.0,
            "C_total": 0.0,
            "fov_margin": 50.0,
            "V_img": 100.0,
            "e_img_norm": 0.1,
        }
        ep.log_step(info)

    summary = ep.flush()
    assert summary["episode_length"] == 10
    assert summary["episode_return"] > 0
    assert summary["fov_violation"] == 0.0
    assert summary["Q_t_min"] == 0.9


def test_m13_episode_logger_violations():
    from utils.logger import EpisodeLogger

    ep = EpisodeLogger(gamma=0.99)
    ep.reset()

    ep.log_step({"reward": 0.0, "in_fov": True, "Q_t": 0.9, "B_t": 1.0, "A_px": 100.0})
    ep.log_step({"reward": 0.0, "in_fov": False, "Q_t": 0.3, "B_t": 10.0, "A_px": 10.0})

    summary = ep.flush()
    assert summary["fov_violation"] == 1.0
    assert summary["Q_t_min"] == 0.3
    assert summary["B_t_max"] == 10.0


def test_m13_training_logger():
    from utils.logger import TrainingLogger
    import tempfile, shutil
    import os

    tmp = Path(tempfile.mkdtemp())
    try:
        logger = TrainingLogger(
            log_dir=str(tmp),
            experiment_name="test",
            tensorboard=False,
        )
        logger.log_scalar("train/reward", 0.5, step=0)
        logger.log_scalars("train/cost", {"C_FOV": 0.1, "C_Q": 0.0}, step=1)
        logger.close()

        csv_path = tmp / "test"
        csv_files = list(csv_path.rglob("*.csv"))
        assert len(csv_files) > 0

        # Read CSV and check content
        content = csv_files[0].read_text()
        assert "train/reward" in content
        assert "0.5" in content
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# =============================================================================
# Run
# =============================================================================

if __name__ == "__main__":
    # M4
    test_m4_pixel_area()
    test_m4_center_error()
    test_m4_view_angle()
    test_m4_image_velocity()
    test_m4_full_evaluate()
    test_m4_quality_blur_penalty()
    test_m4_from_config()
    # M5
    test_m5_level0_obs_shape()
    test_m5_level1_reset()
    test_m5_level1_noise_applied()
    test_m5_level1_dropout()
    # M8
    test_m8_reward_center()
    test_m8_reward_quality()
    test_m8_reward_full()
    test_m8_cost_fov()
    test_m8_cost_violations()
    test_m8_cost_total()
    test_m8_geodesic_distance()
    test_m8_area_constraint_requires_init()
    # M13
    test_m13_episode_logger()
    test_m13_episode_logger_violations()
    test_m13_training_logger()
    print("All Batch 2 tests passed.")
