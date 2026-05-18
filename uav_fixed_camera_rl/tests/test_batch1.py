"""Tests for Batch 1: M2 (target motion), M3 (camera projection), M6 (SO(3) controller)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# =============================================================================
# M2 — Target Motion Generator
# =============================================================================


def test_m2_motion_profile_from_config():
    from common.config import Config
    from env.target_motion import MotionProfile

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    mp = MotionProfile.from_config(cfg.target)

    assert mp.a_0 == 1.0
    assert mp.a_d == 1.2
    assert mp.T_acc == 3.0
    assert mp.T_const == 10.0
    assert mp.T_dec == 2.5
    assert mp.v_max <= 3.0
    assert mp.direction.shape == (3,)
    assert np.isclose(np.linalg.norm(mp.direction), 1.0)


def test_m2_phases():
    from env.target_motion import MotionProfile, TargetMotionGenerator
    import numpy as np

    profile = MotionProfile(
        direction=np.array([1.0, 0.0, 0.0]),
        a_0=2.0,
        a_d=2.0,
        v_max=4.0,
        T_acc=2.0,
        T_const=3.0,
        T_dec=2.0,
        episode_length=7.0,
    )
    gen = TargetMotionGenerator(profile, initial_position=np.zeros(3))

    # t=0 → accelerating (episode starts, target immediately moves)
    gen.reset(t=0.0)
    s = gen.get_state()
    assert s.sigma_T == "accelerating"
    assert np.allclose(s.p_T, [0, 0, 0])
    assert np.allclose(s.v_T, [0, 0, 0])

    # initial_static is only for t < 0 (before episode)
    gen.reset(t=-0.5)
    s = gen.get_state()
    assert s.sigma_T == "initial_static"

    # accelerating at t=1.0
    gen.reset(t=0.0)
    s = gen.step(1.0)
    assert s.sigma_T == "accelerating"
    assert np.allclose(s.v_T, [2.0, 0.0, 0.0])  # a0 * t = 2 * 1

    # constant_velocity (t = 2.5 → 0.5s into cruise)
    s = gen.step(1.5)
    assert s.sigma_T == "constant_velocity"
    assert np.allclose(s.v_T, [4.0, 0.0, 0.0])  # a0 * T_acc = 2 * 2

    # decelerating (t = 6.0 → 1.0s into decel)
    gen.reset()
    s = gen.step(6.0)
    assert s.sigma_T == "decelerating"
    # v = 4 - 2*1 = 2
    assert np.allclose(s.v_T, [2.0, 0.0, 0.0])

    # final_static
    s = gen.step(2.0)
    assert s.sigma_T == "final_static"
    assert np.allclose(s.v_T, [0, 0, 0])


def test_m2_position_consistency():
    from env.target_motion import MotionProfile, TargetMotionGenerator
    import numpy as np

    profile = MotionProfile(
        direction=np.array([1.0, 0.0, 0.0]),
        a_0=1.0,
        a_d=1.0,
        v_max=2.0,
        T_acc=2.0,
        T_const=0.0,
        T_dec=2.0,
        episode_length=4.0,
    )
    gen = TargetMotionGenerator(profile, initial_position=np.array([10.0, 0.0, 0.0]))

    # Step through entire profile
    gen.reset()
    dt = 0.1
    while gen.t < 5.0:
        gen.step(dt)

    # Final position: initial + accel_dist + decel_dist
    # a=1, T_acc=2: dist_acc = 0.5*1*4 = 2.0
    # v_max=2, T_dec=2: dist_dec = 2*2 - 0.5*1*4 = 2.0
    # total = 2+2 = 4 → final x = 14
    s = gen.get_state()
    assert np.isclose(s.p_T[0], 14.0, atol=0.15)


# =============================================================================
# M3 — Fixed Camera Projection
# =============================================================================


def test_m3_projection_center():
    from common.types import CameraIntrinsics, CameraExtrinsics
    from perception.camera_projection import FixedCameraProjection

    ci = CameraIntrinsics(fx=500.0, fy=500.0, cx=360.0, cy=240.0, width=720, height=480)
    # Camera looks downward: rotate body-z (up) → camera-z (down)
    R_CB = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    ce = CameraExtrinsics(R_CB=R_CB, p_CB=np.zeros(3))
    proj = FixedCameraProjection(ci, ce, safe_margin_ratio=0.0)

    p_U = np.array([0.0, 0.0, 10.0])
    R_U = np.eye(3)
    p_T = np.array([0.0, 0.0, 0.0])  # directly below, Z_C = 10

    result = proj.project(p_U, R_U, p_T)
    assert result.Z_C > 0
    assert np.isclose(result.u, 360.0, atol=0.01)
    assert np.isclose(result.v, 240.0, atol=0.01)


def test_m3_projection_fov_margin():
    from common.types import CameraIntrinsics, CameraExtrinsics
    from perception.camera_projection import FixedCameraProjection

    ci = CameraIntrinsics(fx=500.0, fy=500.0, cx=360.0, cy=240.0, width=720, height=480)
    ce = CameraExtrinsics(R_CB=np.eye(3), p_CB=np.zeros(3))
    proj = FixedCameraProjection(ci, ce, safe_margin_ratio=0.15)

    # safe FOV bounds: u ∈ [108, 612], v ∈ [72, 408]
    # center should be inside
    assert proj._check_fov(360, 240)
    # far left corner should be out
    assert not proj._check_fov(50, 240)
    assert not proj._check_fov(360, 50)

    m = proj.fov_margin(360, 240)
    assert m > 0
    m_bad = proj.fov_margin(0, 240)
    assert m_bad < 0


def test_m3_projection_camera_transform():
    from common.types import CameraIntrinsics, CameraExtrinsics
    from perception.camera_projection import FixedCameraProjection

    ci = CameraIntrinsics(fx=500.0, fy=500.0, cx=360.0, cy=240.0, width=720, height=480)
    # Camera looks downward
    R_CB = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    ce = CameraExtrinsics(R_CB=R_CB, p_CB=np.array([0.0, 0.0, -0.1]))
    proj = FixedCameraProjection(ci, ce)

    p_U = np.array([0.0, 0.0, 10.0])
    R_U = np.eye(3)
    p_T = np.array([0.0, 0.0, 0.0])

    # p_T^C = R_CB^T @ [0,0,-10] + [0,0,-0.1] = [0,0,10] + [0,0,-0.1] = [0,0,9.9]
    result = proj.project(p_U, R_U, p_T)
    assert np.isclose(result.Z_C, 9.9, atol=0.01)


def test_m3_projection_from_config():
    """End-to-end: build intrinsics/extrinsics from base.yaml and project."""
    from common.config import Config
    from common.types import CameraIntrinsics, CameraExtrinsics
    from perception.camera_projection import FixedCameraProjection

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)

    ci = CameraIntrinsics.from_config(cfg.camera)
    ce = CameraExtrinsics.from_config(cfg.camera)

    proj = FixedCameraProjection(ci, ce, safe_margin_ratio=cfg.camera.safe_margin_ratio)

    # Place target ahead of UAV at same altitude
    p_U = np.array([0.0, 0.0, 10.0])
    R_U = np.eye(3)
    p_T = np.array([20.0, 0.0, 10.0])

    result = proj.project(p_U, R_U, p_T)
    assert isinstance(result.in_fov, (bool, np.bool_))
    assert isinstance(result.u, float)
    assert isinstance(result.v, float)


def test_m3_extrinsics_from_config():
    """Verify CameraExtrinsics.from_config() parses rotation and position."""
    from common.config import Config
    from common.types import CameraExtrinsics

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    ce = CameraExtrinsics.from_config(cfg.camera)

    assert ce.p_CB.shape == (3,)
    assert ce.p_CB[2] == -0.1
    assert ce.R_CB.shape == (3, 3)
    # Rotation matrix should be orthonormal
    assert np.allclose(ce.R_CB @ ce.R_CB.T, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(ce.R_CB), 1.0)


def test_m2_v_max_enforced():
    """M2 fix: v_max caps the cruising speed even when a_0 * T_acc > v_max."""
    from env.target_motion import MotionProfile, TargetMotionGenerator

    profile = MotionProfile(
        direction=np.array([1.0, 0.0, 0.0]),
        a_0=3.0,
        a_d=3.0,
        v_max=2.0,  # lower than a_0 * T_acc = 3.0 * 3.0 = 9.0
        T_acc=3.0,
        T_const=5.0,
        T_dec=3.0,
        episode_length=11.0,
    )
    gen = TargetMotionGenerator(profile, initial_position=np.zeros(3))

    gen.reset()
    # Step into constant-velocity phase
    while gen.t < 5.0:
        gen.step(0.1)

    s = gen.get_state()
    # Speed must not exceed v_max=2.0
    speed = np.linalg.norm(s.v_T)
    assert speed <= 2.01
    assert speed > 1.9  # should be cruising at ~v_max


# =============================================================================
# M6 — SO(3) Geometric Inner Controller
# =============================================================================


def test_m6_hat_vee():
    from control.so3_controller import hat, vee

    v = np.array([1.0, 2.0, 3.0])
    S = hat(v)

    assert S.shape == (3, 3)
    assert np.allclose(S + S.T, np.zeros((3, 3)))  # skew-symmetric

    v2 = vee(S)
    assert np.allclose(v, v2)


def test_m6_hover_command():
    from control.so3_controller import SO3ControllerGains, SO3GeometricController

    gains = SO3ControllerGains(kp=10.0, kv=5.0, kR=8.0, kOmega=2.0)
    J = np.array([0.01, 0.01, 0.02])
    ctrl = SO3GeometricController(gains, mass=1.0, J=J)

    p_U = np.array([0.0, 0.0, 5.0])
    v_U = np.zeros(3)
    R_U = np.eye(3)
    Omega_U = np.zeros(3)

    # Hover at same position
    p_d = np.array([0.0, 0.0, 5.0])
    v_d = np.zeros(3)
    a_d = np.zeros(3)

    out = ctrl.compute_control(p_U, v_U, R_U, Omega_U, p_d, v_d, a_d, psi_d=0.0)

    # Hover thrust should be close to mg = 9.81
    assert 8.0 < out.f < 12.0
    assert np.linalg.norm(out.tau) < 1.0


def test_m6_position_error_correction():
    from control.so3_controller import SO3ControllerGains, SO3GeometricController

    gains = SO3ControllerGains(kp=10.0, kv=5.0, kR=8.0, kOmega=2.0)
    J = np.array([0.01, 0.01, 0.02])
    ctrl = SO3GeometricController(gains, mass=1.0, J=J)

    p_U = np.array([0.0, 0.0, 5.0])
    v_U = np.zeros(3)
    R_U = np.eye(3)
    Omega_U = np.zeros(3)

    # Desired position is higher
    p_d = np.array([0.0, 0.0, 10.0])
    v_d = np.zeros(3)
    a_d = np.zeros(3)

    out_hover = ctrl.compute_control(p_U, v_U, R_U, Omega_U, p_U, v_d, a_d, psi_d=0.0)
    out_up = ctrl.compute_control(p_U, v_U, R_U, Omega_U, p_d, v_d, a_d, psi_d=0.0)

    # Thrust should increase to move upward
    assert out_up.f > out_hover.f


def test_m6_clamp_limits():
    from control.so3_controller import SO3ControllerGains, SO3GeometricController

    gains = SO3ControllerGains(kp=1000.0, kv=500.0, kR=800.0, kOmega=200.0)
    J = np.array([0.01, 0.01, 0.02])
    ctrl = SO3GeometricController(gains, mass=1.0, J=J, f_min=0.0, f_max=20.0, tau_max=1.0)

    p_U = np.array([0.0, 0.0, 5.0])
    v_U = np.zeros(3)
    R_U = np.eye(3)
    Omega_U = np.zeros(3)
    p_d = np.array([100.0, 0.0, 5.0])
    v_d = np.zeros(3)
    a_d = np.zeros(3)

    out = ctrl.compute_control(p_U, v_U, R_U, Omega_U, p_d, v_d, a_d, psi_d=0.0)

    assert 0.0 <= out.f <= 20.0
    assert np.linalg.norm(out.tau) <= 1.0


def test_m6_attitude_error_zero():
    from control.so3_controller import SO3GeometricController

    R = np.eye(3)
    e_R = SO3GeometricController._attitude_error(R, R)
    assert np.allclose(e_R, np.zeros(3))


def test_m6_gains_from_config():
    from common.config import Config
    from control.so3_controller import SO3ControllerGains

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    gains = SO3ControllerGains.from_config(cfg.inner_controller)

    assert gains.kp == 10.0
    assert gains.kv == 5.0
    assert gains.kR == 8.0
    assert gains.kOmega == 2.0


def test_m6_full_controller_from_config():
    from common.config import Config
    from control.so3_controller import SO3ControllerGains, SO3GeometricController

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)

    gains = SO3ControllerGains.from_config(cfg.inner_controller)
    J = np.array(cfg.quadrotor.J)
    mass = float(cfg.quadrotor.mass)
    ctrl = SO3GeometricController(
        gains, mass=mass, J=J,
        f_min=float(cfg.quadrotor.min_thrust),
        f_max=float(cfg.quadrotor.max_thrust),
        tau_max=float(cfg.quadrotor.max_torque),
    )

    out = ctrl.compute_control(
        np.zeros(3), np.zeros(3), np.eye(3), np.zeros(3),
        np.zeros(3), np.zeros(3), np.zeros(3), psi_d=0.0,
    )
    assert out.f > 0


def test_m6_get_errors():
    from control.so3_controller import SO3ControllerGains, SO3GeometricController

    gains = SO3ControllerGains(kp=10.0, kv=5.0, kR=8.0, kOmega=2.0)
    J = np.array([0.01, 0.01, 0.02])
    ctrl = SO3GeometricController(gains, mass=1.0, J=J)

    e_p, e_v, e_R, e_Omega = ctrl.get_errors(
        np.array([1.0, 0.0, 5.0]), np.array([0.2, 0.0, 0.0]),
        np.eye(3), np.zeros(3),
        np.zeros(3), np.zeros(3), np.zeros(3), psi_d=0.0,
    )

    assert np.linalg.norm(e_p) > 0
    assert np.linalg.norm(e_v) > 0
    assert np.linalg.norm(e_R) < 0.01
    assert np.linalg.norm(e_Omega) < 0.01


# =============================================================================
# Run
# =============================================================================

if __name__ == "__main__":
    # M2
    test_m2_motion_profile_from_config()
    test_m2_phases()
    test_m2_position_consistency()
    test_m2_v_max_enforced()
    # M3
    test_m3_projection_center()
    test_m3_projection_fov_margin()
    test_m3_projection_camera_transform()
    test_m3_projection_from_config()
    test_m3_extrinsics_from_config()
    # M6
    test_m6_hat_vee()
    test_m6_hover_command()
    test_m6_position_error_correction()
    test_m6_clamp_limits()
    test_m6_attitude_error_zero()
    test_m6_gains_from_config()
    test_m6_full_controller_from_config()
    test_m6_get_errors()
    print("All Batch 1 tests passed.")
