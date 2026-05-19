"""Quadrotor simplified rigid-body dynamics integrator.

State:    [p_U (3,), v_U (3,), R_U (3,3), Omega_U (3,)]
Control:  [f (scalar), tau (3,)]

Continuous dynamics:
    p_dot   = v
    v_dot   = g·e3 − (f/m)·R·e3
    R_dot   = R · hat(Omega)
    Omega_dot = J⁻¹ · (tau − Omega × J·Omega)

Supports Forward Euler and RK4 integration.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from common.types import QuadrotorState


class QuadrotorDynamics:
    """Numerical integrator for the quadrotor state.

    Usage::

        dyn = QuadrotorDynamics.from_config(cfg.quadrotor, dt=cfg.env.dt)
        new_state = dyn.step(state, f, tau)
    """

    GRAVITY: float = 9.81
    E3: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def __init__(
        self,
        mass: float,
        J: np.ndarray,
        dt: float,
        integration: str = "rk4",
        max_velocity: float = 20.0,
        max_angular_velocity: float = 10.0,
    ):
        self._m = float(mass)
        self._J = np.asarray(J, dtype=np.float64)
        if self._J.ndim == 1:
            self._J = np.diag(self._J)
        self._J_inv = np.linalg.inv(self._J)
        self._dt = float(dt)
        self._integration = integration.lower()
        self._v_max = float(max_velocity)
        self._omega_max = float(max_angular_velocity)

    @classmethod
    def from_config(cls, quad_cfg: Any, dt: float = 0.02) -> "QuadrotorDynamics":
        return cls(
            mass=float(quad_cfg.mass),
            J=np.array(quad_cfg.J, dtype=np.float64),
            dt=dt,
            integration=str(quad_cfg.integration),
        )

    # ---- public API ---------------------------------------------------------

    def step(self, state: QuadrotorState, f: float, tau: np.ndarray) -> QuadrotorState:
        """Forward-integrate one time-step."""
        if self._integration == "rk4":
            new_state = self._rk4_step(state, f, tau)
        else:
            new_state = self._euler_step(state, f, tau)
        return self._clip_state(new_state)

    # ---- integrator variants ------------------------------------------------

    def _euler_step(self, state: QuadrotorState, f: float, tau: np.ndarray) -> QuadrotorState:
        state_dot = self._state_derivative(state.p_U, state.v_U, state.R_U, state.Omega_U, f, tau)
        return QuadrotorState(
            p_U=state.p_U + self._dt * state_dot[0],
            v_U=state.v_U + self._dt * state_dot[1],
            R_U=self._project_so3(state.R_U + self._dt * state_dot[2]),
            Omega_U=state.Omega_U + self._dt * state_dot[3],
        )

    def _rk4_step(self, state: QuadrotorState, f: float, tau: np.ndarray) -> QuadrotorState:
        p, v, R, Omega = state.p_U, state.v_U, state.R_U, state.Omega_U
        h = self._dt

        # Clamp Omega at entry
        Omega = np.clip(Omega, -self._omega_max, self._omega_max)

        # k1
        k1_p, k1_v, k1_R, k1_Omega = self._state_derivative(p, v, R, Omega, f, tau)
        # k2
        Omega_k2 = np.clip(Omega + 0.5 * h * k1_Omega, -self._omega_max, self._omega_max)
        R_k2_in = self._project_so3(R + 0.5 * h * k1_R)
        k2_p, k2_v, k2_R, k2_Omega = self._state_derivative(
            p + 0.5 * h * k1_p, v + 0.5 * h * k1_v,
            R_k2_in, Omega_k2, f, tau,
        )
        # k3
        Omega_k3 = np.clip(Omega + 0.5 * h * k2_Omega, -self._omega_max, self._omega_max)
        R_k3_in = self._project_so3(R + 0.5 * h * k2_R)
        k3_p, k3_v, k3_R, k3_Omega = self._state_derivative(
            p + 0.5 * h * k2_p, v + 0.5 * h * k2_v,
            R_k3_in, Omega_k3, f, tau,
        )
        # k4
        Omega_k4 = np.clip(Omega + h * k3_Omega, -self._omega_max, self._omega_max)
        R_k4_in = self._project_so3(R + h * k3_R)
        k4_p, k4_v, k4_R, k4_Omega = self._state_derivative(
            p + h * k3_p, v + h * k3_v,
            R_k4_in, Omega_k4, f, tau,
        )

        p_next = p + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        v_next = v + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        R_next = self._project_so3(R + (h / 6.0) * (k1_R + 2.0 * k2_R + 2.0 * k3_R + k4_R))
        Omega_next = Omega + (h / 6.0) * (k1_Omega + 2.0 * k2_Omega + 2.0 * k3_Omega + k4_Omega)

        return QuadrotorState(p_U=p_next, v_U=v_next, R_U=R_next, Omega_U=Omega_next)

    # ---- internal -----------------------------------------------------------

    def _state_derivative(
        self,
        p: np.ndarray,
        v: np.ndarray,
        R: np.ndarray,
        Omega: np.ndarray,
        f: float,
        tau: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Guard against non-finite inputs in training hot-path
        if not np.isfinite(R).all():
            R = np.eye(3, dtype=np.float64)
        if not np.isfinite(Omega).all():
            Omega = np.zeros(3, dtype=np.float64)

        p_dot = v.copy()
        v_dot = -self.GRAVITY * self.E3 + (f / self._m) * (R @ self.E3)
        R_dot = R @ _hat(Omega)
        Omega_dot = self._J_inv @ (tau - np.cross(Omega, self._J @ Omega))

        # Clamp Omega_dot magnitude
        omega_dot_norm = float(np.linalg.norm(Omega_dot))
        if omega_dot_norm > self._omega_max * 20.0:
            Omega_dot = Omega_dot * (self._omega_max * 20.0 / omega_dot_norm)

        return p_dot, v_dot, R_dot, Omega_dot

    @staticmethod
    def _project_so3(M: np.ndarray) -> np.ndarray:
        """Gram-Schmidt projection onto SO(3) — no SVD, no MKL abort risk."""
        return QuadrotorDynamics._gram_schmidt_so3(M)

    def _clip_state(self, state: QuadrotorState) -> QuadrotorState:
        """Clip velocity and angular velocity to safe ranges."""
        v_norm = float(np.linalg.norm(state.v_U))
        if v_norm > self._v_max:
            state.v_U = state.v_U * (self._v_max / v_norm)
        omega_norm = float(np.linalg.norm(state.Omega_U))
        if omega_norm > self._omega_max:
            state.Omega_U = state.Omega_U * (self._omega_max / omega_norm)
        # Replace NaN/Inf with zeros
        if not np.isfinite(state.p_U).all():
            state.p_U = np.zeros(3, dtype=np.float64)
        if not np.isfinite(state.v_U).all():
            state.v_U = np.zeros(3, dtype=np.float64)
        if not np.isfinite(state.R_U).all():
            state.R_U = np.eye(3, dtype=np.float64)
        if not np.isfinite(state.Omega_U).all():
            state.Omega_U = np.zeros(3, dtype=np.float64)
        return state

    @staticmethod
    def _gram_schmidt_so3(M: np.ndarray) -> np.ndarray:
        """Gram-Schmidt SO(3) projection — always succeeds, no SVD."""
        if not np.isfinite(M).all():
            return np.eye(3, dtype=np.float64)
        b1 = M[:, 0].copy()
        b2 = M[:, 1].copy()
        n1 = np.linalg.norm(b1)
        if n1 < 1e-12:
            return np.eye(3, dtype=np.float64)
        b1 = b1 / n1
        b2 = b2 - b1 * np.dot(b1, b2)
        n2 = np.linalg.norm(b2)
        if n2 < 1e-12:
            return np.eye(3, dtype=np.float64)
        b2 = b2 / n2
        b3 = np.cross(b1, b2)
        n3 = np.linalg.norm(b3)
        if n3 < 1e-12:
            return np.eye(3, dtype=np.float64)
        b3 = b3 / n3
        return np.column_stack([b1, b2, b3])


def _hat(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix from R^3 to R^{3×3}."""
    return np.array([
        [0.0,      -v[2],  v[1]],
        [v[2],      0.0,  -v[0]],
        [-v[1],     v[0],  0.0],
    ], dtype=np.float64)
