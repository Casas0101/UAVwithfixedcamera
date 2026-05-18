"""M8 – Reward Function and Constraint Costs.

Computes the scalar reward r_t from imaging quality, motion and attitude
quantities, and the action vector. Also evaluates per-step constraint costs
for Lagrangian RL.

References:
  - Theory doc §13, §14, §20
  - base.yaml reward + constraints sections
"""

from __future__ import annotations

from typing import Any

import numpy as np


# ---- reward function --------------------------------------------------------


class RewardFunction:
    """Composite reward: r = r_center + r_quality + r_motion + r_attitude + r_effort.

    Components:
        r_center   = -w_c · e_imgᵀ · W_e · e_img
        r_quality  = -w_q · [Q_min − Q_t]₊²
        r_motion   = -w_m · V_img²
        r_attitude = -w_a · (Ωᵀ·W_Ω·Ω + d_R²)
        r_effort   = -w_u · aᵀ·W_u·a
    """

    def __init__(self, config: Any):
        self._w_c = float(config.reward.weight_center)
        self._w_q = float(config.reward.weight_quality)
        self._w_m = float(config.reward.weight_motion)
        self._w_a = float(config.reward.weight_attitude)
        self._w_u = float(config.reward.weight_effort)

        cd = np.asarray(config.reward.center_weight_diag, dtype=np.float64)
        if len(cd) >= 2:
            self._W_e = np.diag(cd[:2])
        else:
            self._W_e = np.eye(2)

        ad = np.asarray(config.reward.attitude_weight_diag, dtype=np.float64)
        if len(ad) >= 3:
            self._W_Omega = np.diag(ad[:3])
        else:
            self._W_Omega = np.eye(3)

        ed = np.asarray(config.reward.effort_weight_diag, dtype=np.float64)
        if len(ed) >= 4:
            self._W_u = np.diag(ed[:4])
        else:
            self._W_u = np.eye(4)

        self._Q_min = float(config.constraints.min_quality)

    def compute(
        self,
        e_img: np.ndarray,
        Q_t: float,
        V_img: float,
        Omega_U: np.ndarray,
        R_U: np.ndarray,
        R_U_ref: np.ndarray,
        action: np.ndarray,
    ) -> float:
        r_center = self._r_center(e_img)
        r_quality = self._r_quality(Q_t)
        r_motion = self._r_motion(V_img)
        r_attitude = self._r_attitude(Omega_U, R_U, R_U_ref)
        r_effort = self._r_effort(action)

        return float(r_center + r_quality + r_motion + r_attitude + r_effort)

    def compute_components(
        self,
        e_img: np.ndarray,
        Q_t: float,
        V_img: float,
        Omega_U: np.ndarray,
        R_U: np.ndarray,
        R_U_ref: np.ndarray,
        action: np.ndarray,
    ) -> dict[str, float]:
        return {
            "r_center": float(self._r_center(e_img)),
            "r_quality": float(self._r_quality(Q_t)),
            "r_motion": float(self._r_motion(V_img)),
            "r_attitude": float(self._r_attitude(Omega_U, R_U, R_U_ref)),
            "r_effort": float(self._r_effort(action)),
        }

    # ---- component functions ------------------------------------------------

    def _r_center(self, e_img: np.ndarray) -> float:
        return float(-self._w_c * e_img @ self._W_e @ e_img)

    def _r_quality(self, Q_t: float) -> float:
        deficit = max(0.0, self._Q_min - Q_t)
        return float(-self._w_q * deficit * deficit)

    def _r_motion(self, V_img: float) -> float:
        return float(-self._w_m * V_img * V_img)

    def _r_attitude(self, Omega_U: np.ndarray, R_U: np.ndarray, R_U_ref: np.ndarray) -> float:
        omega_term = float(Omega_U @ self._W_Omega @ Omega_U)
        d_R = self._geodesic_distance(R_U, R_U_ref)
        return float(-self._w_a * (omega_term + d_R * d_R))

    def _r_effort(self, action: np.ndarray) -> float:
        return float(-self._w_u * action @ self._W_u @ action)

    @staticmethod
    def _geodesic_distance(R_a: np.ndarray, R_b: np.ndarray) -> float:
        """Geodesic distance on SO(3): d_R = arccos(0.5*(tr(R_b^T R_a) - 1))."""
        trace = float(np.trace(R_b.T @ R_a))
        cos_arg = np.clip(0.5 * (trace - 1.0), -1.0, 1.0)
        return float(np.arccos(cos_arg))


# ---- constraint costs ------------------------------------------------------


class ConstraintCosts:
    """Per-step constraint costs for Lagrangian RL.

    Seven cost types:
        C_FOV    = [m_safe − m_FOV]₊²
        C_Q      = [Q_min − Q_t]₊²
        C_A      = [A_min − A_px]₊²
        C_B      = [B_t − B_max]₊²
        C_z      = [z_min − z_U]₊² + [z_U − z_max]₊²
        C_Omega  = [‖Ω‖ − Ω_max]₊²
        C_u      = [f − f_max]₊² + [f_min − f]₊² + [‖τ‖ − τ_max]₊²

    Total:  C_total = Σ λ_i · C_i
    """

    def __init__(self, config: Any):
        c = config.constraints
        q = config.quadrotor

        self._m_safe = float(c.safe_fov_margin_px)
        self._Q_min = float(c.min_quality)
        self._A_min_ratio = float(c.min_pixel_area_ratio)

        self._B_max = float(c.max_blur)
        self._V_img_max = float(c.max_image_velocity)
        self._alpha_max = np.radians(float(c.max_view_angle))

        self._z_min = float(c.min_height)
        self._z_max = float(c.max_height)
        self._Omega_max = float(c.max_angular_velocity)

        self._f_min = float(q.min_thrust)
        self._f_max = float(q.max_thrust)
        self._tau_max = float(q.max_torque)

        # Lagrangian weights
        self._lambda_fov = float(c.lambda_fov)
        self._lambda_q = float(c.lambda_quality)
        self._lambda_a = float(c.lambda_area)
        self._lambda_b = float(c.lambda_blur)
        self._lambda_z = float(c.lambda_height)
        self._lambda_omega = float(c.lambda_angular_vel)
        self._lambda_u = float(c.lambda_control)

        # Episode cost limits
        self._cost_limit_fov = float(c.cost_limit_fov)
        self._cost_limit_quality = float(c.cost_limit_quality)
        self._cost_limit_area = float(c.cost_limit_area)
        self._cost_limit_blur = float(c.cost_limit_blur)
        self._cost_limit_height = float(c.cost_limit_height)

        self._A_min: float | None = None  # set by set_initial_area()

    def set_initial_area(self, A_px_initial: float) -> None:
        """Set A_min from initial pixel area and configured ratio."""
        self._A_min = float(A_px_initial * self._A_min_ratio)

    def compute_all(
        self,
        fov_margin: float,
        Q_t: float,
        A_px: float,
        B_t: float,
        z_U: float,
        Omega_norm: float,
        f: float,
        tau_norm: float,
    ) -> dict[str, float]:
        C_FOV = self._hinge_sq(self._m_safe - fov_margin)
        C_Q = self._hinge_sq(self._Q_min - Q_t)
        A_min = self._A_min if self._A_min is not None else 0.0
        C_A = self._hinge_sq(A_min - A_px)
        C_B = self._hinge_sq(B_t - self._B_max)
        C_z = self._hinge_sq(self._z_min - z_U) + self._hinge_sq(z_U - self._z_max)
        C_Omega = self._hinge_sq(Omega_norm - self._Omega_max)
        C_u = (
            self._hinge_sq(self._f_min - f)
            + self._hinge_sq(f - self._f_max)
            + self._hinge_sq(tau_norm - self._tau_max)
        )

        costs = {
            "C_FOV": float(C_FOV),
            "C_Q": float(C_Q),
            "C_A": float(C_A),
            "C_B": float(C_B),
            "C_z": float(C_z),
            "C_Omega": float(C_Omega),
            "C_u": float(C_u),
        }
        costs["C_total"] = self._weighted_sum(costs)
        return costs

    def _weighted_sum(self, costs: dict[str, float]) -> float:
        return float(
            self._lambda_fov * costs["C_FOV"]
            + self._lambda_q * costs["C_Q"]
            + self._lambda_a * costs["C_A"]
            + self._lambda_b * costs["C_B"]
            + self._lambda_z * costs["C_z"]
            + self._lambda_omega * costs["C_Omega"]
            + self._lambda_u * costs["C_u"]
        )

    @property
    def cost_limits(self) -> dict[str, float]:
        return {
            "fov": self._cost_limit_fov,
            "quality": self._cost_limit_quality,
            "area": self._cost_limit_area,
            "blur": self._cost_limit_blur,
            "height": self._cost_limit_height,
        }

    @staticmethod
    def _hinge_sq(x: float) -> float:
        if x <= 0:
            return 0.0
        return float(x * x)
