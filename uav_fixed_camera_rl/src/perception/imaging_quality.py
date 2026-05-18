"""M4 – Imaging Quality Evaluator.

Computes the four quality components (resolution, centering, blur, viewing angle)
and aggregates them into an overall quality score Q_t ∈ [0, 1].

References:
  - Theory doc §8, §20.2–§20.4
  - base.yaml constraints section
"""

from __future__ import annotations

from typing import Any

import numpy as np

from common.types import CameraIntrinsics, CameraExtrinsics, ImageProjection, ImagingQuality


class ImagingQualityEvaluator:
    """Evaluates imaging quality from camera projection and UAV/target states.

    Quality components:
        Q_res    – resolution (depends on A_px vs A_min)
        Q_center – centering  (depends on ||e_img||)
        Q_blur   – blur       (depends on B_t vs B_max)
        Q_view   – view angle (depends on alpha vs alpha_max)

    Overall:  Q_t = w_res·Q_res + w_center·Q_center + w_blur·Q_blur + w_view·Q_view

    Usage::

        ev = ImagingQualityEvaluator.from_config(cfg.camera, cfg.constraints)
        quality = ev.evaluate(p_U, R_U, p_T, proj, u_prev, v_prev, dt)
    """

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        extrinsics: CameraExtrinsics,
        A_T: float,
        A_min_ratio: float,
        B_max: float,
        alpha_max_rad: float,
        t_exp: float,
        w_res: float = 0.25,
        w_center: float = 0.25,
        w_blur: float = 0.25,
        w_view: float = 0.25,
    ):
        self._fx = float(intrinsics.fx)
        self._fy = float(intrinsics.fy)
        self._cx = float(intrinsics.cx)
        self._cy = float(intrinsics.cy)
        self._W = int(intrinsics.width)
        self._H = int(intrinsics.height)

        self._R_CB = np.asarray(extrinsics.R_CB, dtype=np.float64)
        self._e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        self._A_T = float(A_T)
        self._A_min_ratio = float(A_min_ratio)
        self._A_min: float | None = None
        self._B_max = float(B_max)
        self._alpha_max = float(alpha_max_rad)
        self._t_exp = float(t_exp)

        total = w_res + w_center + w_blur + w_view
        if total <= 0:
            total = 1.0
        self._w_res = w_res / total
        self._w_center = w_center / total
        self._w_blur = w_blur / total
        self._w_view = w_view / total

    @classmethod
    def from_config(cls, camera_cfg: Any, target_cfg: Any, constraints_cfg: Any) -> "ImagingQualityEvaluator":
        from common.types import CameraIntrinsics, CameraExtrinsics

        ci = CameraIntrinsics.from_config(camera_cfg)
        ce = CameraExtrinsics.from_config(camera_cfg)
        A_T = float(target_cfg.target_size)
        A_min_ratio = float(constraints_cfg.min_pixel_area_ratio)
        B_max = float(constraints_cfg.max_blur)
        alpha_max = np.radians(float(constraints_cfg.max_view_angle))
        t_exp = float(camera_cfg.exposure_time)

        return cls(
            intrinsics=ci,
            extrinsics=ce,
            A_T=A_T,
            A_min_ratio=A_min_ratio,
            B_max=B_max,
            alpha_max_rad=alpha_max,
            t_exp=t_exp,
        )

    # ---- public API ---------------------------------------------------------

    def set_initial_area(self, A_px_initial: float) -> None:
        """Compute absolute A_min threshold from initial pixel area and ratio.

        Falls back to an estimate at 20 m reference distance if A_px_initial ≤ 0.
        """
        if A_px_initial is not None and A_px_initial > 0:
            self._A_min = float(A_px_initial * self._A_min_ratio)
        else:
            ref_A_px = self._fx * self._fy * self._A_T / (20.0 * 20.0)
            self._A_min = float(ref_A_px * self._A_min_ratio)

    def evaluate(
        self,
        p_U: np.ndarray,
        R_U: np.ndarray,
        p_T: np.ndarray,
        proj: ImageProjection,
        u_prev: float,
        v_prev: float,
        dt: float,
    ) -> ImagingQuality:
        """Compute full imaging quality from current and previous projection.

        Args:
            p_U: UAV world position (3,).
            R_U: UAV attitude SO(3) (3,3).
            p_T: Target world position (3,).
            proj: Current ImageProjection (u, v, Z_C, in_fov).
            u_prev: Previous pixel-u coordinate.
            v_prev: Previous pixel-v coordinate.
            dt: Time since previous evaluation [s].

        Returns:
            ImagingQuality with all components populated.
        """
        u, v, Z_C = float(proj.u), float(proj.v), float(proj.Z_C)

        # ---- intermediate quantities ----
        A_px = self._compute_pixel_area(Z_C)
        e_img = self._compute_center_error(u, v)
        V_img = self._compute_image_velocity(u, v, u_prev, v_prev, dt)
        B_t = self._t_exp * V_img
        alpha = self._compute_view_angle(p_U, R_U, p_T)

        # ---- quality components ----
        Q_res = self._Q_res(A_px)
        Q_center = self._Q_center(e_img)
        Q_blur = self._Q_blur(B_t)
        Q_view = self._Q_view(alpha)

        Q_t = (
            self._w_res * Q_res
            + self._w_center * Q_center
            + self._w_blur * Q_blur
            + self._w_view * Q_view
        )

        return ImagingQuality(
            Q_t=float(np.clip(Q_t, 0.0, 1.0)),
            A_px=float(A_px),
            B_t=float(B_t),
            V_img=float(V_img),
            e_img=e_img,
            alpha=float(alpha),
            Q_res=float(Q_res),
            Q_center=float(Q_center),
            Q_blur=float(Q_blur),
            Q_view=float(Q_view),
        )

    # ---- intermediate computations ------------------------------------------

    def _compute_pixel_area(self, Z_C: float) -> float:
        if Z_C <= 0:
            return 0.0
        return self._fx * self._fy * self._A_T / (Z_C * Z_C)

    def _compute_center_error(self, u: float, v: float) -> np.ndarray:
        return np.array([
            (u - self._cx) / (self._W / 2.0),
            (v - self._cy) / (self._H / 2.0),
        ], dtype=np.float64)

    def _compute_image_velocity(
        self, u: float, v: float, u_prev: float, v_prev: float, dt: float
    ) -> float:
        if dt <= 1e-12:
            return 0.0
        du = u - u_prev
        dv = v - v_prev
        return float(np.sqrt(du * du + dv * dv) / dt)

    def _compute_view_angle(
        self, p_U: np.ndarray, R_U: np.ndarray, p_T: np.ndarray
    ) -> float:
        # Camera optical axis in world: b_C = R_U @ R_CB @ e_z
        b_C = R_U @ self._R_CB @ self._e_z
        b_C = b_C / np.linalg.norm(b_C)

        delta = p_T - p_U
        delta_norm = np.linalg.norm(delta)
        if delta_norm < 1e-12:
            return 0.0

        cos_alpha = np.dot(b_C, delta) / delta_norm
        cos_alpha = np.clip(cos_alpha, -1.0, 1.0)
        return float(np.arccos(cos_alpha))

    # ---- quality component functions ----------------------------------------

    def _Q_res(self, A_px: float) -> float:
        if self._A_min is None or self._A_min <= 0:
            return 1.0
        return float(np.clip(A_px / self._A_min, 0.0, 1.0))

    def _Q_center(self, e_img: np.ndarray) -> float:
        r2 = float(np.dot(e_img, e_img))
        return float(np.exp(-r2))

    def _Q_blur(self, B_t: float) -> float:
        if B_t <= self._B_max:
            return 1.0
        return float(max(0.0, 1.0 - (B_t - self._B_max) / self._B_max))

    def _Q_view(self, alpha: float) -> float:
        if alpha <= self._alpha_max:
            return 1.0
        return float(max(0.0, 1.0 - (alpha - self._alpha_max) / self._alpha_max))
