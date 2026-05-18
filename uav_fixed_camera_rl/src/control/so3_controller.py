"""M6 – SO(3) Geometric Inner Controller.

Implements the geometric tracking controller on SO(3) for a quadrotor,
converting a desired trajectory (position, velocity, acceleration, yaw, yaw rate)
into thrust and torque commands.

References:
  - Lee, Leok, McClamroch (2010), "Geometric Tracking Control of a Quadrotor
    UAV on SE(3)"
  - Theory doc §10.2
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np


# ---- SO(3) utilities --------------------------------------------------------


def hat(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix (hat map) from R^3 to so(3)."""
    return np.array([
        [0.0,      -v[2],  v[1]],
        [v[2],      0.0,  -v[0]],
        [-v[1],     v[0],  0.0],
    ], dtype=np.float64)


def vee(S: np.ndarray) -> np.ndarray:
    """Inverse hat map (vee) from so(3) to R^3."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]], dtype=np.float64)


def rotation_from_two_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return a rotation matrix that aligns unit vector *a* to unit vector *b*.

    Implements Rodrigues' formula for the shortest-arc rotation.
    """
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = np.dot(a, b)

    if s < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3)

    V = hat(v)
    return np.eye(3) + V + V @ V * ((1.0 - c) / (s * s))


def rot2zxy(R: np.ndarray) -> Tuple[float, float, float]:
    """Decompose rotation matrix *R* to Z-X-Y Euler angles (yaw, roll, pitch)."""
    yaw = np.arctan2(R[1, 0], R[0, 0])
    roll = np.arcsin(-R[1, 2])
    pitch = np.arctan2(R[0, 2], R[2, 2])
    return yaw, roll, pitch


# ---- controller -------------------------------------------------------------


@dataclass
class SO3ControllerGains:
    kp: float
    kv: float
    kR: float
    kOmega: float

    @classmethod
    def from_config(cls, cfg: Any) -> "SO3ControllerGains":
        return cls(
            kp=float(cfg.kp),
            kv=float(cfg.kv),
            kR=float(cfg.kR),
            kOmega=float(cfg.kOmega),
        )


@dataclass
class SO3ControlOutput:
    f: float
    tau: np.ndarray

    def clamp(self, f_min: float, f_max: float, tau_max: float) -> "SO3ControlOutput":
        """Clamp thrust and torque to physical limits."""
        f = np.clip(self.f, f_min, f_max)
        tau_norm = np.linalg.norm(self.tau)
        if tau_norm > tau_max and tau_max > 0:
            tau = self.tau * (tau_max / tau_norm)
        else:
            tau = self.tau.copy()
        return SO3ControlOutput(f=float(f), tau=tau)


class SO3GeometricController:
    """Geometric tracking controller on SO(3).

    Converts a desired trajectory tuple ``(p_d, v_d, a_d, psi_d, psi_dot_d)``
    plus the current quadrotor state into thrust *f* and torque *tau*.

    Control law::

        F_d = -k_p e_p - k_v e_v + m g e3 + m a_d
        b3d = F_d / ||F_d||
        R_d = [b1d, b2d, b3d]  (from b3d and psi_d)
        e_R = 0.5 * (R_d^T R - R^T R_d)^vee
        e_Omega = Omega - R^T R_d Omega_d
        f = F_d^T R e3
        tau = -k_R e_R - k_Omega e_Omega + Omega × J Omega
              - J (hat(Omega) R^T R_d Omega_d - R^T R_d dot_Omega_d)

    Usage::

        ctrl = SO3GeometricController(gains, mass, J)
        out = ctrl.compute_control(
            p_U, v_U, R_U, Omega_U,
            p_d, v_d, a_d, psi_d, psi_dot_d=0.0, dot_Omega_d=None,
        )
        print(out.f, out.tau)
    """

    GRAVITY: float = 9.81
    E3: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def __init__(
        self,
        gains: SO3ControllerGains,
        mass: float,
        J: np.ndarray,
        f_min: float = 0.0,
        f_max: float = 20.0,
        tau_max: float = 1.0,
    ):
        self._kp = gains.kp
        self._kv = gains.kv
        self._kR = gains.kR
        self._kOmega = gains.kOmega
        self._m = float(mass)
        self._J = np.asarray(J, dtype=np.float64)
        if self._J.ndim == 1:
            self._J = np.diag(self._J)
        self._J_inv = np.linalg.inv(self._J)

        self._f_min = float(f_min)
        self._f_max = float(f_max)
        self._tau_max = float(tau_max)

    # ---- public API ---------------------------------------------------------

    def compute_control(
        self,
        p_U: np.ndarray,
        v_U: np.ndarray,
        R_U: np.ndarray,
        Omega_U: np.ndarray,
        p_d: np.ndarray,
        v_d: np.ndarray,
        a_d: np.ndarray,
        psi_d: float,
        psi_dot_d: float = 0.0,
        dot_Omega_d: np.ndarray | None = None,
    ) -> SO3ControlOutput:
        """Compute thrust and torque commands.

        Args:
            p_U: Current world position (3,).
            v_U: Current world velocity (3,).
            R_U: Current attitude in SO(3) (3,3).
            Omega_U: Current body angular velocity (3,).
            p_d: Desired world position (3,).
            v_d: Desired world velocity (3,).
            a_d: Desired world acceleration (3,).
            psi_d: Desired yaw angle [rad].
            psi_dot_d: Desired yaw rate [rad/s].
            dot_Omega_d: Desired angular acceleration (3,). Zero if None.

        Returns:
            SO3ControlOutput(f, tau).
        """
        e_p = p_U - p_d
        e_v = v_U - v_d

        # Desired resultant force
        F_d = -self._kp * e_p - self._kv * e_v + self._m * self.GRAVITY * self.E3 + self._m * a_d

        # Desired body z-axis
        b3d = F_d / np.linalg.norm(F_d)

        # Desired rotation matrix from b3d and psi_d
        R_d = self._compute_R_desired(b3d, psi_d)

        # Desired angular velocity
        Omega_d = self._compute_Omega_desired(R_d, R_U, psi_dot_d)

        if dot_Omega_d is None:
            dot_Omega_d = np.zeros(3)

        # Attitude error
        e_R = self._attitude_error(R_d, R_U)

        # Angular velocity error
        e_Omega = Omega_U - R_U.T @ R_d @ Omega_d

        # Thrust
        f = float(F_d @ R_U @ self.E3)

        # Torque
        Omega = Omega_U
        tau = (
            -self._kR * e_R
            - self._kOmega * e_Omega
            + np.cross(Omega, self._J @ Omega)
            - self._J @ (
                hat(Omega) @ R_U.T @ R_d @ Omega_d
                - R_U.T @ R_d @ dot_Omega_d
            )
        )

        # Clamp
        f = np.clip(f, self._f_min, self._f_max)
        tau_norm = np.linalg.norm(tau)
        if tau_norm > self._tau_max and self._tau_max > 0:
            tau = tau * (self._tau_max / tau_norm)

        return SO3ControlOutput(f=float(f), tau=tau)

    def get_errors(
        self,
        p_U: np.ndarray,
        v_U: np.ndarray,
        R_U: np.ndarray,
        Omega_U: np.ndarray,
        p_d: np.ndarray,
        v_d: np.ndarray,
        a_d: np.ndarray,
        psi_d: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (e_p, e_v, e_R, e_Omega) for diagnostics."""
        e_p = p_U - p_d
        e_v = v_U - v_d

        F_d = -self._kp * e_p - self._kv * e_v + self._m * self.GRAVITY * self.E3 + self._m * a_d
        b3d = F_d / np.linalg.norm(F_d)
        R_d = self._compute_R_desired(b3d, psi_d)
        Omega_d = self._compute_Omega_desired(R_d, R_U, 0.0)

        e_R = self._attitude_error(R_d, R_U)
        e_Omega = Omega_U - R_U.T @ R_d @ Omega_d

        return e_p, e_v, e_R, e_Omega

    # ---- internal -----------------------------------------------------------

    @staticmethod
    def _compute_R_desired(b3d: np.ndarray, psi_d: float) -> np.ndarray:
        """Build desired rotation matrix R_d = [b1d, b2d, b3d]."""
        b1d_proj = np.array([np.cos(psi_d), np.sin(psi_d), 0.0], dtype=np.float64)

        b2d = np.cross(b3d, b1d_proj)
        b2d_norm = np.linalg.norm(b2d)
        if b2d_norm < 1e-10:
            # b3d is close to e3; use a fallback
            b2d = np.array([-np.sin(psi_d), np.cos(psi_d), 0.0], dtype=np.float64)
            b2d_norm = np.linalg.norm(b2d)
        b2d = b2d / b2d_norm

        b1d = np.cross(b2d, b3d)
        b1d = b1d / np.linalg.norm(b1d)

        return np.column_stack([b1d, b2d, b3d])

    @staticmethod
    def _compute_Omega_desired(
        R_d: np.ndarray,
        R_U: np.ndarray,
        psi_dot_d: float,
    ) -> np.ndarray:
        """Approximate desired body angular velocity.

        Uses the finite-difference-like relation Ω_d ≈ (R_d^T R_d_dot)^vee,
        which we approximate as Ω_d ≈ (R_d^T R_d)^vee = 0 plus yaw component.
        A more accurate version would require R_d_dot input.
        """
        # In the absence of R_d_dot, return the yaw-rate contribution only.
        Omega_d = np.array([0.0, 0.0, psi_dot_d], dtype=np.float64)
        return Omega_d

    @staticmethod
    def _attitude_error(R_d: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Compute attitude error e_R = 0.5 (R_d^T R - R^T R_d)^vee."""
        S = R_d.T @ R - R.T @ R_d
        return 0.5 * vee(S)
