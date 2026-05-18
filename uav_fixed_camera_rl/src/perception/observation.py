"""M5 – Observation Builder (Level 0 / Level 1).

Constructs observation vectors from environment state and perception output.

Level 0: ground-truth geometry (oracle).
Level 1: noisy pixel detection with delay and dropout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from common.types import QuadrotorState, TargetState, ImageProjection, ImagingQuality


@dataclass
class ObsConfig:
    """Normalisation reference values for observation construction."""

    v_max: float = 5.0
    omega_max: float = 3.0
    z_max: float = 30.0
    d_max: float = 50.0          # max relative distance UAV→target
    A_px_ref: float = 500.0      # approximate initial pixel area
    V_img_max: float = 500.0
    B_max: float = 5.0
    alpha_max: float = 0.5236    # 30 deg

    @classmethod
    def from_config(cls, cfg: Any) -> "ObsConfig":
        return cls(
            v_max=float(cfg.quadrotor.max_velocity),
            omega_max=float(cfg.quadrotor.max_angular_velocity),
            z_max=float(cfg.quadrotor.max_height),
            d_max=50.0,
            V_img_max=float(cfg.constraints.max_image_velocity),
            B_max=float(cfg.constraints.max_blur),
            alpha_max=np.radians(float(cfg.constraints.max_view_angle)),
        )


class ObservationBuilder:
    """Base class for all observation builders.

    Subclasses override :meth:`build` and set :attr:`obs_dim`.
    """

    def __init__(self, config: ObsConfig, level: int):
        self.config = config
        self.level = level

    @property
    def obs_dim(self) -> int:
        raise NotImplementedError

    def build(
        self,
        quad_state: QuadrotorState,
        target_state: TargetState,
        proj: ImageProjection,
        quality: ImagingQuality,
        step_count: int = 0,
    ) -> np.ndarray:
        raise NotImplementedError


class Level0ObservationBuilder(ObservationBuilder):
    """Oracle observation — ground-truth geometry.

    Observation vector (18-D):
        [0:2]   e_img       – normalized center error (2,)
        [2]     A_px_norm   – A_px / A_px_ref
        [3]     Z_C_norm    – Z_C / z_max
        [4]     alpha_norm  – alpha / alpha_max
        [5]     V_img_norm  – V_img / V_img_max
        [6]     B_t_norm    – B_t / B_max
        [7]     Q_t         – overall quality [0,1]
        [8:11]  v_U_norm    – UAV velocity / v_max (3,)
        [11:14] Omega_norm  – UAV angular velocity / omega_max (3,)
        [14]    z_U_norm    – UAV height / z_max
        [15:18] p_rel_norm  – (p_T − p_U) / d_max (3,)
    """

    OBS_DIM = 18

    def __init__(self, config: ObsConfig):
        super().__init__(config, level=0)

    @property
    def obs_dim(self) -> int:
        return self.OBS_DIM

    def build(
        self,
        quad_state: QuadrotorState,
        target_state: TargetState,
        proj: ImageProjection,
        quality: ImagingQuality,
        step_count: int = 0,
    ) -> np.ndarray:
        c = self.config
        obs = np.empty(self.OBS_DIM, dtype=np.float32)

        obs[0:2] = quality.e_img
        obs[2] = quality.A_px / c.A_px_ref if c.A_px_ref > 0 else 0.0
        obs[3] = proj.Z_C / c.z_max if proj.Z_C > 0 else 0.0
        obs[4] = quality.alpha / c.alpha_max if c.alpha_max > 0 else 0.0
        obs[5] = quality.V_img / c.V_img_max if c.V_img_max > 0 else 0.0
        obs[6] = quality.B_t / c.B_max if c.B_max > 0 else 0.0
        obs[7] = quality.Q_t
        obs[8:11] = np.clip(quad_state.v_U / c.v_max, -10.0, 10.0)
        obs[11:14] = np.clip(quad_state.Omega_U / c.omega_max, -10.0, 10.0)
        obs[14] = np.clip(quad_state.p_U[2] / c.z_max, 0.0, 10.0)
        p_rel = target_state.p_T - quad_state.p_U
        obs[15:18] = np.clip(p_rel / c.d_max, -10.0, 10.0)

        return obs


class Level1ObservationBuilder(ObservationBuilder):
    """Noisy observation — adds pixel noise, detection delay, and dropout.

    Wraps a Level0ObservationBuilder and applies:
      - Gaussian noise on (u, v)
      - Detection delay (buffer of recent projections)
      - Random dropout

    The (u, v) are perturbed; all derived quantities in the observation
    are re-computed from the noisy projection by the caller (M1a/M1).
    This builder only perturbs the pixel coordinates stored as obs[0:2].

    Config keys used:
        observation.pixel_noise_std
        observation.detection_delay_steps
        observation.drop_probability
    """

    def __init__(self, obs_config: ObsConfig, obs_cfg: Any, camera_cfg: Any):
        super().__init__(obs_config, level=1)
        self._noise_std = float(obs_cfg.pixel_noise_std)
        self._delay_steps = int(obs_cfg.detection_delay_steps)
        self._drop_prob = float(obs_cfg.drop_probability)
        self._buffer: list[tuple[float, float]] = []
        self._rng = np.random.default_rng()
        # Per-pixel intrinsics for e_img computation from raw (u, v)
        self._cx = float(camera_cfg.intrinsics.cx)
        self._cy = float(camera_cfg.intrinsics.cy)
        self._W = float(camera_cfg.width)
        self._H = float(camera_cfg.height)

    @property
    def obs_dim(self) -> int:
        return Level0ObservationBuilder.OBS_DIM

    def reset(self, seed: int | None = None) -> None:
        self._buffer.clear()
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def build(
        self,
        quad_state: QuadrotorState,
        target_state: TargetState,
        proj: ImageProjection,
        quality: ImagingQuality,
        step_count: int = 0,
    ) -> np.ndarray:
        u_clean = float(proj.u)
        v_clean = float(proj.v)

        # Apply noise
        u_noisy = u_clean + self._rng.normal(0.0, self._noise_std)
        v_noisy = v_clean + self._rng.normal(0.0, self._noise_std)

        # Push to delay buffer
        self._buffer.append((u_noisy, v_noisy))
        if len(self._buffer) > self._delay_steps + 1:
            self._buffer.pop(0)

        # Extract delayed or dropped value
        if len(self._buffer) > self._delay_steps:
            u_delayed, v_delayed = self._buffer[0]
        else:
            u_delayed, v_delayed = u_noisy, v_noisy

        if self._drop_prob > 0 and self._rng.random() < self._drop_prob:
            u_delayed, v_delayed = 0.0, 0.0

        # Build observation using the polluted pixel coordinates
        # (The caller is responsible for re-computing ImagingQuality from
        #  noisy pixels if desired; here we use the ground-truth quality
        #  and only replace the e_img components.)
        c = self.config
        obs = np.empty(self.obs_dim, dtype=np.float32)

        # Compute e_img from the perturbed pixel coordinates
        e_x = (u_delayed - self._cx) / (self._W / 2.0)
        e_y = (v_delayed - self._cy) / (self._H / 2.0)
        obs[0] = float(e_x)
        obs[1] = float(e_y)

        obs[2] = quality.A_px / c.A_px_ref if c.A_px_ref > 0 else 0.0
        obs[3] = proj.Z_C / c.z_max if proj.Z_C > 0 else 0.0
        obs[4] = quality.alpha / c.alpha_max if c.alpha_max > 0 else 0.0
        obs[5] = quality.V_img / c.V_img_max if c.V_img_max > 0 else 0.0
        obs[6] = quality.B_t / c.B_max if c.B_max > 0 else 0.0
        obs[7] = quality.Q_t
        obs[8:11] = np.clip(quad_state.v_U / c.v_max, -10.0, 10.0)
        obs[11:14] = np.clip(quad_state.Omega_U / c.omega_max, -10.0, 10.0)
        obs[14] = np.clip(quad_state.p_U[2] / c.z_max, 0.0, 10.0)
        p_rel = target_state.p_T - quad_state.p_U
        obs[15:18] = np.clip(p_rel / c.d_max, -10.0, 10.0)

        return obs

    def get_perturbed_pixels(self) -> tuple[float, float] | None:
        """Return the most recent noisy pixel coordinates for M4 re-evaluation."""
        if self._buffer:
            return self._buffer[-1]
        return None
