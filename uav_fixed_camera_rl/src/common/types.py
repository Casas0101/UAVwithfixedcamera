"""Core type definitions shared across all modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import tan, radians
from typing import Any, Dict, Optional
import numpy as np


@dataclass
class QuadrotorState:
    """Quadrotor state.

    Attributes:
        p_U: World-frame position (3,).
        v_U: World-frame velocity (3,).
        R_U: Attitude rotation matrix in SO(3) (3,3).
        Omega_U: Body-frame angular velocity (3,).
    """
    p_U: np.ndarray
    v_U: np.ndarray
    R_U: np.ndarray
    Omega_U: np.ndarray

    def copy(self) -> "QuadrotorState":
        return QuadrotorState(
            p_U=self.p_U.copy(),
            v_U=self.v_U.copy(),
            R_U=self.R_U.copy(),
            Omega_U=self.Omega_U.copy(),
        )


@dataclass
class TargetState:
    """Target state.

    Attributes:
        p_T: World-frame position (3,).
        v_T: World-frame velocity (3,).
        a_T: World-frame acceleration (3,).
        sigma_T: Motion phase string.
    """
    p_T: np.ndarray
    v_T: np.ndarray
    a_T: np.ndarray
    sigma_T: str

    def copy(self) -> "TargetState":
        return TargetState(
            p_T=self.p_T.copy(),
            v_T=self.v_T.copy(),
            a_T=self.a_T.copy(),
            sigma_T=self.sigma_T,
        )


@dataclass
class EnvState:
    """Full environment state.

    Attributes:
        quadrotor: Quadrotor state.
        target: Target state.
        time: Current simulation time [s].
        f: Last thrust command [N].
        tau: Last torque command (3,).
    """
    quadrotor: QuadrotorState
    target: TargetState
    time: float
    f: float
    tau: np.ndarray


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters.

    Attributes:
        fx: Focal length x [px].
        fy: Focal length y [px].
        cx: Principal point x [px].
        cy: Principal point y [px].
        width: Image width [px].
        height: Image height [px].
    """
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_config(cls, camera_cfg: Any) -> "CameraIntrinsics":
        """Build CameraIntrinsics from a camera ConfigDict section.

        Computes fx, fy from ``fov_horizontal`` and image dimensions.
        YAML keys used:
            fov_horizontal [deg], width [px], height [px],
            intrinsics.cx [px], intrinsics.cy [px].
        """
        fov_h = camera_cfg.fov_horizontal
        width = camera_cfg.width
        height = camera_cfg.height
        fx = (width / 2.0) / tan(radians(fov_h / 2.0))
        fy = fx  # square pixels assumed
        cx = camera_cfg.intrinsics.cx
        cy = camera_cfg.intrinsics.cy
        return cls(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)

    @property
    def K(self) -> np.ndarray:
        """Intrinsic matrix (3,3)."""
        return np.array([
            [self.fx, 0.0,    self.cx],
            [0.0,    self.fy, self.cy],
            [0.0,    0.0,    1.0   ],
        ])


@dataclass
class CameraExtrinsics:
    """Camera extrinsic parameters (camera in body frame).

    Attributes:
        R_CB: Rotation matrix from body to camera frame (3,3).
        p_CB: Position of camera in body frame (3,).
    """
    R_CB: np.ndarray
    p_CB: np.ndarray

    @classmethod
    def from_config(cls, camera_cfg: Any) -> "CameraExtrinsics":
        """Build CameraExtrinsics from a camera ConfigDict section.

        YAML keys used:
            extrinsics.position [x, y, z] → p_CB [m]
            extrinsics.rotation [roll, pitch, yaw] → R_CB via Z-Y-X Euler.
        """
        ext = camera_cfg.extrinsics
        rx, ry, rz = (float(v) for v in ext.rotation)
        cos, sin = np.cos, np.sin
        # Z-Y-X (yaw-pitch-roll) extrinsic = Rz(yaw) @ Ry(pitch) @ Rx(roll)
        Rx = np.array([[1, 0, 0], [0, cos(rx), -sin(rx)], [0, sin(rx), cos(rx)]])
        Ry = np.array([[cos(ry), 0, sin(ry)], [0, 1, 0], [-sin(ry), 0, cos(ry)]])
        Rz = np.array([[cos(rz), -sin(rz), 0], [sin(rz), cos(rz), 0], [0, 0, 1]])
        R_CB = Rz @ Ry @ Rx
        p_CB = np.array(ext.position, dtype=np.float64)
        return cls(R_CB=R_CB, p_CB=p_CB)


@dataclass
class ImageProjection:
    """Result of projecting a target point onto the image plane.

    Attributes:
        u: Pixel x coordinate.
        v: Pixel y coordinate.
        Z_C: Depth in camera frame [m].
        in_fov: Whether target is inside safe FOV.
    """
    u: float
    v: float
    Z_C: float
    in_fov: bool = True


@dataclass
class ImagingQuality:
    """Imaging quality evaluation result.

    Attributes:
        Q_t: Overall quality score [0, 1].
        A_px: Target pixel area.
        B_t: Motion blur [px].
        V_img: Image velocity [px/s].
        e_img: Normalized image center error (2,).
        alpha: View angle [rad].
        Q_res: Resolution quality component.
        Q_center: Centering quality component.
        Q_blur: Blur quality component.
        Q_view: Viewing angle quality component.
    """
    Q_t: float
    A_px: float
    B_t: float
    V_img: float
    e_img: np.ndarray
    alpha: float
    Q_res: float = 0.0
    Q_center: float = 0.0
    Q_blur: float = 0.0
    Q_view: float = 0.0
