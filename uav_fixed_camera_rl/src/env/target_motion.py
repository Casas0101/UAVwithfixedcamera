"""M2 – Target Motion Generator.

Generates ground-target trajectories following an accelerate–cruise–decelerate
velocity profile along a unit direction vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from common.types import TargetState


@dataclass
class MotionProfile:
    """Pre-computed phase timing for the velocity profile."""

    direction: np.ndarray
    a_0: float
    a_d: float
    v_max: float
    T_acc: float
    T_const: float
    T_dec: float
    episode_length: float

    @classmethod
    def from_config(cls, cfg: Any, episode_length: float | None = None) -> "MotionProfile":
        direction = np.asarray(cfg.motion_direction, dtype=np.float64)
        norm = np.linalg.norm(direction)
        if norm < 1e-12:
            raise ValueError("motion_direction must be non-zero")
        direction = direction / norm

        a_0 = float(cfg.acceleration)
        a_d = float(cfg.deceleration)
        T_acc = float(cfg.accel_duration)
        T_dec = float(cfg.decel_duration)
        T_const = float(cfg.const_vel_duration)

        if episode_length is None:
            episode_length = T_acc + T_const + T_dec

        # Use the minimum of explicit max_velocity and a_0*T_acc
        v_max_cfg = float(cfg.max_velocity)
        v_max_computed = a_0 * T_acc
        v_max = min(v_max_cfg, v_max_computed)

        return cls(
            direction=direction,
            a_0=a_0,
            a_d=a_d,
            v_max=v_max,
            T_acc=T_acc,
            T_const=T_const,
            T_dec=T_dec,
            episode_length=episode_length,
        )


class TargetMotionGenerator:
    """Piecewise-constant-acceleration target trajectory.

    Phases: initial_static → accelerating → constant_velocity → decelerating → final_static

    Usage::

        gen = TargetMotionGenerator(profile, initial_position)
        gen.reset()
        for _ in range(N):
            state = gen.step(dt)
            print(state.p_T, state.v_T, state.sigma_T)
    """

    def __init__(self, profile: MotionProfile, initial_position: np.ndarray):
        self._profile = profile
        self._p0 = np.asarray(initial_position, dtype=np.float64)

        d = profile.direction
        a0 = profile.a_0
        ad = profile.a_d

        # Effective phase durations derived from profile.v_max (single source of truth)
        self._T_acc_eff = profile.v_max / a0 if a0 > 0 else 0.0
        self._T_dec_eff = profile.v_max / ad if ad > 0 else 0.0

        self._T1 = self._T_acc_eff
        self._T2 = self._T_acc_eff + profile.T_const
        self._T3 = self._T_acc_eff + profile.T_const + self._T_dec_eff

        self._v_cruise = profile.v_max * d

        # Pre-compute positions at phase boundaries
        # p1 = p0 + 0.5 * a0 * d * (T_acc_eff)^2
        self._p1 = self._p0 + 0.5 * a0 * self._T_acc_eff * self._T_acc_eff * d
        # p2 = p1 + v_max * d * T_const
        self._p2 = self._p1 + profile.v_max * profile.T_const * d
        # p3 = p2 + v_max*d*T_dec_eff - 0.5*ad*d*(T_dec_eff)^2
        self._p3 = self._p2 + profile.v_max * self._T_dec_eff * d - 0.5 * ad * self._T_dec_eff * self._T_dec_eff * d

        self._t: float = 0.0
        self._state: TargetState | None = None

    # ---- public API ---------------------------------------------------------

    def reset(self, t: float = 0.0) -> TargetState:
        """Reset generator to time *t* and return initial state."""
        self._t = float(t)
        self._state = self._compute_state()
        return self._state

    def step(self, dt: float) -> TargetState:
        """Advance by *dt* seconds and return the new state."""
        self._t += float(dt)
        self._state = self._compute_state()
        return self._state

    def get_state(self) -> TargetState:
        """Return current state (without advancing)."""
        if self._state is None:
            self._state = self._compute_state()
        return self._state

    @property
    def t(self) -> float:
        return self._t

    @property
    def profile(self) -> MotionProfile:
        return self._profile

    # ---- internal -----------------------------------------------------------

    def _phase(self) -> str:
        if self._t < 0.0:
            return "initial_static"
        if self._t < self._T1:
            return "accelerating"
        if self._t < self._T2:
            return "constant_velocity"
        if self._t < self._T3:
            return "decelerating"
        return "final_static"

    def _compute_state(self) -> TargetState:
        """Compute p_T, v_T, a_T for the current time."""
        phase = self._phase()
        d = self._profile.direction
        a0 = self._profile.a_0
        ad = self._profile.a_d
        v_max = self._profile.v_max

        if phase == "initial_static":
            p = self._p0.copy()
            v = np.zeros(3)
            a = np.zeros(3)
        elif phase == "accelerating":
            tau = self._t
            v_mag = min(a0 * tau, v_max)
            p = self._p0 + 0.5 * a0 * tau * tau * d
            v = v_mag * d
            a = a0 * d
        elif phase == "constant_velocity":
            tau = self._t - self._T1
            p = self._p1 + v_max * tau * d
            v = v_max * d
            a = np.zeros(3)
        elif phase == "decelerating":
            tau = self._t - self._T2
            v_mag = max(v_max - ad * tau, 0.0)
            p = self._p2 + v_max * tau * d - 0.5 * ad * tau * tau * d
            v = v_mag * d
            a = -ad * d
        else:  # final_static
            p = self._p3.copy()
            v = np.zeros(3)
            a = np.zeros(3)

        return TargetState(p_T=p, v_T=v, a_T=a, sigma_T=phase)
