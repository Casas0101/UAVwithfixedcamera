"""M7 – Baseline Controllers A, B, C.

Three non-learning heuristic controllers for fixed-camera visual keeping.
All produce the same 4-D action [vx_d, vy_d, vz_d, psi_dot_d] ∈ [-1, 1],
which is decoded inside the environment into velocity/yaw-rate commands.

Baseline A – Position Tracking: proportional controller on 3-D world error.
Baseline B – Image Servoing:    proportional controller on 2-D pixel error.
Baseline C – Quality-aware Rule: priority-ordered rules checking FOV, area,
                                  blur, view angle, with centring fallback.

References:
  - Theory doc §29 (Baseline descriptions)
  - code_module_generation_plan_v2.md §Batch 4
"""

from __future__ import annotations

import numpy as np


class BaselineController:
    """Abstract base for heuristic controllers."""

    name: str = "abstract"

    def compute_action(self, obs: np.ndarray, info: dict | None = None) -> np.ndarray:
        raise NotImplementedError

    def reset(self) -> None:
        pass


class BaselineA(BaselineController):
    """Position Tracking — 3-D proportional control on p_T − p_U.

    Action:  vx_d = K_p_xy * (p_T_x − p_U_x) / v_max_xy
             vy_d = K_p_xy * (p_T_y − p_U_y) / v_max_xy
             vz_d = K_p_z  * (p_T_z − p_U_z) / v_max_z
             psi_dot_d = 0
    """

    name = "A"

    def __init__(
        self,
        K_p_xy: float = 1.5,
        K_p_z: float = 1.0,
        v_max_xy: float = 5.0,
        v_max_z: float = 2.0,
        yaw_rate_max: float = 3.0,
    ):
        self.K_p_xy = K_p_xy
        self.K_p_z = K_p_z
        self._inv_v_max_xy = 1.0 / v_max_xy
        self._inv_v_max_z = 1.0 / v_max_z

    def compute_action(self, obs: np.ndarray, info: dict | None = None) -> np.ndarray:
        # Relative position: obs[15:18] = (p_T − p_U) / d_max
        # Recover: p_T − p_U = obs[15:18] * d_max
        # d_max default = 50.0 in ObsConfig
        p_rel = obs[15:18].astype(np.float64) * 50.0

        vx = self.K_p_xy * p_rel[0] * self._inv_v_max_xy
        vy = self.K_p_xy * p_rel[1] * self._inv_v_max_xy
        vz = self.K_p_z * p_rel[2] * self._inv_v_max_z

        return np.clip(np.array([vx, vy, vz, 0.0], dtype=np.float32), -1.0, 1.0)


class BaselineB(BaselineController):
    """Image Servoing — proportional control on pixel (u, v) error.

    Action:  vx_d = −K_img * (u − c_x) / (W/2)
             vy_d = −K_img * (v − c_y) / (H/2)
             vz_d = K_depth * (Z_C_ref − Z_C) / v_max_z
             psi_dot_d = −K_yaw * (u − c_x) / (W/2)
    """

    name = "B"

    def __init__(
        self,
        cx: float = 360.0,
        cy: float = 240.0,
        W: int = 720,
        H: int = 480,
        K_img: float = 2.0,
        K_depth: float = 0.5,
        K_yaw: float = 1.0,
        Z_C_ref: float = 20.0,
        v_max_xy: float = 5.0,
        v_max_z: float = 2.0,
        yaw_rate_max: float = 3.0,
    ):
        self._cx = cx
        self._cy = cy
        self._inv_half_W = 1.0 / (W / 2.0)
        self._inv_half_H = 1.0 / (H / 2.0)
        self.K_img = K_img
        self.K_depth = K_depth
        self.K_yaw = K_yaw
        self._Z_C_ref = Z_C_ref
        self._inv_v_max_xy = 1.0 / v_max_xy
        self._inv_v_max_z = 1.0 / v_max_z
        self._inv_yaw_max = 1.0 / yaw_rate_max

    @classmethod
    def from_config(cls, camera_cfg, quad_cfg) -> "BaselineB":
        return cls(
            cx=float(camera_cfg.intrinsics.cx),
            cy=float(camera_cfg.intrinsics.cy),
            W=int(camera_cfg.width),
            H=int(camera_cfg.height),
            v_max_xy=float(quad_cfg.max_velocity),
            v_max_z=float(quad_cfg.max_vertical_velocity),
            yaw_rate_max=float(quad_cfg.max_angular_velocity),
        )

    def compute_action(self, obs: np.ndarray, info: dict | None = None) -> np.ndarray:
        if info is not None:
            u = float(info.get("u", self._cx))
            v = float(info.get("v", self._cy))
        else:
            # Fallback: use e_img from obs[0:2]
            e_img = obs[0:2].astype(np.float64)
            e_u_norm = e_img[0]
            e_v_norm = e_img[1]
            vx = -self.K_img * e_u_norm * self._inv_v_max_xy
            vy = -self.K_img * e_v_norm * self._inv_v_max_xy
            vz = 0.0
            psi_dot = -self.K_yaw * e_u_norm * self._inv_yaw_max
            return np.clip(np.array([vx, vy, vz, psi_dot], dtype=np.float32), -1.0, 1.0)

        e_u = (u - self._cx) * self._inv_half_W
        e_v = (v - self._cy) * self._inv_half_H

        vx = -self.K_img * e_u * self._inv_v_max_xy
        vy = -self.K_img * e_v * self._inv_v_max_xy

        # Depth control
        Z_C = float(info.get("Z_C", self._Z_C_ref)) if "Z_C" in info else self._Z_C_ref
        if "Z_C" not in info and obs[3] is not None:
            # obs[3] = Z_C / z_max, recover approximate Z_C
            Z_C = float(obs[3]) * 30.0  # z_max default
        vz = self.K_depth * (self._Z_C_ref - Z_C) * self._inv_v_max_z

        # Yaw rate from horizontal error
        psi_dot = -self.K_yaw * e_u * self._inv_yaw_max

        return np.clip(np.array([vx, vy, vz, psi_dot], dtype=np.float32), -1.0, 1.0)


class BaselineC(BaselineController):
    """Quality-aware Rule — priority-ordered heuristic with M4 metrics.

    Priority order (high → low):
      1. FOV safety:   if near border → push toward centre
      2. Area:          if A_px < A_min → descend
      3. Blur:          if B_t > B_max → reduce all velocities
      4. View angle:    if alpha > alpha_max → yaw toward target
      5. Default:       image servoing toward centre (identical to B logic)
    """

    name = "C"

    def __init__(
        self,
        cx: float = 360.0,
        cy: float = 240.0,
        W: int = 720,
        H: int = 480,
        K_servo: float = 2.0,
        K_yaw: float = 1.0,
        A_min: float = 150.0,
        B_max: float = 5.0,
        alpha_max_deg: float = 30.0,
        fov_margin_threshold: float = 50.0,
        descend_rate: float = 0.5,
        blur_reduction: float = 0.5,
        v_max_xy: float = 5.0,
        v_max_z: float = 2.0,
        yaw_rate_max: float = 3.0,
    ):
        self._cx = cx; self._cy = cy
        self._inv_half_W = 1.0 / (W / 2.0)
        self._inv_half_H = 1.0 / (H / 2.0)
        self.K_servo = K_servo
        self.K_yaw = K_yaw
        self._A_min = A_min
        self._B_max = B_max
        self._alpha_max_rad = np.radians(alpha_max_deg)
        self._fov_margin_threshold = fov_margin_threshold
        self._descend_rate = descend_rate
        self._blur_reduction = blur_reduction
        self._inv_v_max_xy = 1.0 / v_max_xy
        self._inv_v_max_z = 1.0 / v_max_z
        self._inv_yaw_max = 1.0 / yaw_rate_max

    def compute_action(self, obs: np.ndarray, info: dict | None = None) -> np.ndarray:
        if info is None:
            return np.zeros(4, dtype=np.float32)

        u = float(info.get("u", self._cx))
        v = float(info.get("v", self._cy))
        A_px = float(info.get("A_px", 999))
        B_t = float(info.get("B_t", 0.0))
        alpha = float(info.get("alpha", 0.0))
        fov_margin = float(info.get("fov_margin", 999))

        e_u = (u - self._cx) * self._inv_half_W
        e_v = (v - self._cy) * self._inv_half_H

        # Default (rule 5): servo toward centre
        vx = -self.K_servo * e_u * self._inv_v_max_xy
        vy = -self.K_servo * e_v * self._inv_v_max_xy
        vz = 0.0
        psi_dot = 0.0

        # Rule 1: FOV safety — push toward centre
        if fov_margin < self._fov_margin_threshold:
            vx = -self.K_servo * 3.0 * e_u * self._inv_v_max_xy
            vy = -self.K_servo * 3.0 * e_v * self._inv_v_max_xy

        # Rule 2: area too small → descend (increase pixel area)
        if A_px < self._A_min:
            vz = -self._descend_rate * self._inv_v_max_z  # negative vz = descend

        # Rule 3: blur too high → reduce all velocities
        if B_t > self._B_max:
            vx *= self._blur_reduction
            vy *= self._blur_reduction
            vz *= self._blur_reduction

        # Rule 4: view angle too large → yaw toward target
        if alpha > self._alpha_max_rad:
            psi_dot = -self.K_yaw * e_u * self._inv_yaw_max

        return np.clip(np.array([vx, vy, vz, psi_dot], dtype=np.float32), -1.0, 1.0)
