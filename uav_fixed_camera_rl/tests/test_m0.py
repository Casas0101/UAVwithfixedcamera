"""Tests for M0: project structure & configuration."""

import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_config_loads():
    """Verify base.yaml loads without error."""
    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert "project" in data
    assert "quadrotor" in data
    assert "camera" in data
    assert "target" in data
    assert "constraints" in data
    assert "reward" in data
    assert "rl" in data
    assert "inner_controller" in data


def test_config_attr_access():
    """Verify Config object attribute access."""
    from common.config import Config

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)

    assert cfg.project.name == "fixed_camera_quadrotor_rl"
    assert cfg.quadrotor.mass == 1.0
    assert len(cfg.quadrotor.J) == 3
    assert cfg.camera.width == 720
    assert cfg.env.dt == 0.02
    assert cfg.rl.algorithm == "sac"
    assert cfg.inner_controller.kp == 10.0
    assert cfg.constraints.min_quality == 0.5
    assert cfg.reward.gamma == 0.99


def test_config_override():
    """Verify Config.override() creates a new config with merged values."""
    from common.config import Config

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    cfg2 = cfg.override({"env": {"dt": 0.01}, "experiment": {"name": "test"}})

    assert cfg2.env.dt == 0.01
    assert cfg2.experiment.name == "test"
    assert cfg2.quadrotor.mass == 1.0


def test_config_override_deep():
    """Verify Config.override() recursively merges nested dicts."""
    from common.config import Config

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    cfg2 = cfg.override({"camera": {"intrinsics": {"cx": 400.0}}})

    # New value overridden at depth
    assert cfg2.camera.intrinsics.cx == 400.0
    # Sibling at same depth preserved
    assert cfg2.camera.intrinsics.cy == 240.0
    # Unrelated section untouched
    assert cfg2.camera.fov_horizontal == 80.0
    # Original unchanged
    assert cfg.camera.intrinsics.cx == 360.0


def test_config_deep_copies():
    """Verify to_dict and override do not share mutable state."""
    from common.config import Config

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    d = cfg.to_dict()
    d["quadrotor"]["mass"] = 999.0
    assert cfg.quadrotor.mass == 1.0


def test_config_to_dict():
    """Verify round-trip dict conversion."""
    from common.config import Config

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    d = cfg.to_dict()
    assert d["quadrotor"]["mass"] == 1.0


def test_types_instantiate():
    """Verify core dataclass types can be instantiated."""
    from common.types import (
        QuadrotorState,
        TargetState,
        EnvState,
        CameraIntrinsics,
        CameraExtrinsics,
        ImageProjection,
        ImagingQuality,
    )

    qs = QuadrotorState(
        p_U=np.zeros(3), v_U=np.zeros(3),
        R_U=np.eye(3), Omega_U=np.zeros(3),
    )
    ts = TargetState(
        p_T=np.ones(3), v_T=np.zeros(3),
        a_T=np.zeros(3), sigma_T="accelerating",
    )
    env = EnvState(
        quadrotor=qs, target=ts, time=0.0, f=9.81, tau=np.zeros(3),
    )
    ci = CameraIntrinsics(fx=500.0, fy=500.0, cx=360.0, cy=240.0, width=720, height=480)
    ce = CameraExtrinsics(R_CB=np.eye(3), p_CB=np.array([0.0, 0.0, -0.1]))
    ip = ImageProjection(u=360.0, v=240.0, Z_C=10.0, in_fov=True)
    iq = ImagingQuality(
        Q_t=0.8, A_px=500.0, B_t=1.0, V_img=100.0,
        e_img=np.zeros(2), alpha=0.1,
    )

    assert qs.p_U.shape == (3,)
    assert ts.sigma_T == "accelerating"
    assert env.time == 0.0
    assert ci.K.shape == (3, 3)
    assert ip.in_fov
    assert iq.Q_t == 0.8


def test_intrinsics_matrix():
    """Verify CameraIntrinsics.K returns correct projection matrix."""
    from common.types import CameraIntrinsics
    ci = CameraIntrinsics(fx=600.0, fy=550.0, cx=320.0, cy=240.0, width=640, height=480)
    K = ci.K
    assert K[0, 0] == 600.0
    assert K[1, 1] == 550.0
    assert K[0, 2] == 320.0
    assert K[1, 2] == 240.0
    assert K[2, 2] == 1.0


def test_camera_intrinsics_from_config():
    """Verify CameraIntrinsics.from_config() computes fx/fy from FOV."""
    from common.config import Config
    from common.types import CameraIntrinsics

    config_path = Path(__file__).resolve().parents[1] / "config" / "base.yaml"
    cfg = Config(config_path)
    ci = CameraIntrinsics.from_config(cfg.camera)

    assert ci.width == 720
    assert ci.height == 480
    assert ci.cx == 360.0
    assert ci.cy == 240.0
    assert ci.fx == ci.fy  # square pixels
    assert ci.fx > 0
    # fx ~ (width/2) / tan(40°) = 360 / 0.8391 ≈ 429
    assert 420.0 < ci.fx < 450.0
    assert ci.K.shape == (3, 3)


def test_state_copy():
    """Verify state dataclass copy() creates independent copies."""
    from common.types import QuadrotorState, TargetState
    qs = QuadrotorState(
        p_U=np.zeros(3), v_U=np.zeros(3),
        R_U=np.eye(3), Omega_U=np.zeros(3),
    )
    qs2 = qs.copy()
    qs2.p_U[0] = 999.0
    assert qs.p_U[0] == 0.0
    assert qs2.p_U[0] == 999.0


if __name__ == "__main__":
    test_config_loads()
    test_config_attr_access()
    test_config_override()
    test_config_override_deep()
    test_config_deep_copies()
    test_config_to_dict()
    test_types_instantiate()
    test_intrinsics_matrix()
    test_camera_intrinsics_from_config()
    test_state_copy()
    print("All M0 tests passed.")
