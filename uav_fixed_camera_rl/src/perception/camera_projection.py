"""M3 – Fixed Camera Geometric Projection.

Pinhole projection of a world point onto the image plane of a body-fixed camera,
including safe-FOV checking and margin computation.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from common.types import CameraIntrinsics, CameraExtrinsics, ImageProjection


class FixedCameraProjection:
    """Projects a 3-D target point through a body-fixed pinhole camera.

    Coordinate frames::

        World (W)  →  Body (B)  →  Camera (C)

        p_T^C = R_CB^T · R_U^T · (p_T − p_U) + p_CB
        (u, v) = (f_x·X_C/Z_C + c_x,  f_y·Y_C/Z_C + c_y)

    Usage::

        proj = FixedCameraProjection(intrinsics, extrinsics, safe_margin_ratio=0.15)
        result = proj.project(p_U, R_U, p_T)
        print(result.u, result.v, result.in_fov)
    """

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        extrinsics: CameraExtrinsics,
        safe_margin_ratio: float = 0.15,
    ):
        self._K = intrinsics.K
        self._fx = float(intrinsics.fx)
        self._fy = float(intrinsics.fy)
        self._cx = float(intrinsics.cx)
        self._cy = float(intrinsics.cy)
        self._width = int(intrinsics.width)
        self._height = int(intrinsics.height)

        self._R_CB = np.asarray(extrinsics.R_CB, dtype=np.float64)
        self._p_CB = np.asarray(extrinsics.p_CB, dtype=np.float64)

        rho = max(0.0, min(safe_margin_ratio, 0.49))
        self.u_min: float = rho * self._width
        self.u_max: float = (1.0 - rho) * self._width
        self.v_min: float = rho * self._height
        self.v_max: float = (1.0 - rho) * self._height

    # ---- public API ---------------------------------------------------------

    def project(
        self,
        p_U: np.ndarray,
        R_U: np.ndarray,
        p_T: np.ndarray,
    ) -> ImageProjection:
        """Project target point *p_T* onto the image plane.

        Args:
            p_U: UAV world position (3,).
            R_U: UAV attitude rotation matrix in SO(3) (3,3).
            p_T: Target world position (3,).

        Returns:
            ImageProjection with (u, v, Z_C, in_fov).
        """
        X_C, Y_C, Z_C = self._world_to_camera(p_U, R_U, p_T)
        if Z_C <= 0:
            return ImageProjection(u=0.0, v=0.0, Z_C=Z_C, in_fov=False)

        u = self._fx * X_C / Z_C + self._cx
        v = self._fy * Y_C / Z_C + self._cy

        in_fov = self._check_fov(u, v)
        return ImageProjection(u=float(u), v=float(v), Z_C=float(Z_C), in_fov=in_fov)

    def project_batch(
        self,
        p_U: np.ndarray,
        R_U: np.ndarray,
        p_T: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Batch version: project N points simultaneously.

        Args:
            p_U: (3,) or (N,3) UAV positions.
            R_U: (N,3,3) UAV rotation matrices.
            p_T: (N,3) target positions.

        Returns:
            u, v (N,), Z_C (N,), in_fov (N,) boolean.
        """
        p_T_C = self._world_to_camera_batch(p_U, R_U, p_T)
        X_C = p_T_C[..., 0]
        Y_C = p_T_C[..., 1]
        Z_C = p_T_C[..., 2]

        valid = Z_C > 0
        u = np.where(valid, self._fx * X_C / Z_C + self._cx, 0.0)
        v = np.where(valid, self._fy * Y_C / Z_C + self._cy, 0.0)

        in_fov = valid & (u >= self.u_min) & (u <= self.u_max) & (v >= self.v_min) & (v <= self.v_max)
        return u, v, Z_C, in_fov

    def fov_margin(self, u: float, v: float) -> float:
        """Shortest signed distance from (u,v) to the safe-FOV boundary.

        Positive = inside safe FOV; negative = outside.
        """
        return float(min(
            u - self.u_min,
            self.u_max - u,
            v - self.v_min,
            self.v_max - v,
        ))

    # ---- helper methods -----------------------------------------------------

    def _world_to_camera(self, p_U: np.ndarray, R_U: np.ndarray, p_T: np.ndarray) -> np.ndarray:
        return self._R_CB.T @ R_U.T @ (p_T - p_U) + self._p_CB

    def _world_to_camera_batch(
        self, p_U: np.ndarray, R_U: np.ndarray, p_T: np.ndarray
    ) -> np.ndarray:
        if p_U.ndim == 1:
            p_U = p_U[None, :]
        if p_T.ndim == 1:
            p_T = p_T[None, :]
        if R_U.ndim == 2:
            R_U = R_U[None, :, :]

        N = p_U.shape[0]
        p_C = np.empty((N, 3), dtype=np.float64)
        for i in range(N):
            p_C[i] = self._R_CB.T @ R_U[i].T @ (p_T[i] - p_U[i]) + self._p_CB
        return p_C

    def _check_fov(self, u: float, v: float) -> bool:
        return bool(self.u_min <= u <= self.u_max and self.v_min <= v <= self.v_max)

    # ---- properties ---------------------------------------------------------

    @property
    def safe_fov_bounds(self) -> Tuple[float, float, float, float]:
        return self.u_min, self.u_max, self.v_min, self.v_max

    @property
    def intrinsics_matrix(self) -> np.ndarray:
        return self._K.copy()
