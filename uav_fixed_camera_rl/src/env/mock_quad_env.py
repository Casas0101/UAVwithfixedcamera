"""M1a – Python Mock Quadrotor Environment.

A gym-style closed-loop environment using pure-Python components:
  M2 TargetMotionGenerator → M6 SO3GeometricController → QuadrotorDynamics
  → M3 FixedCameraProjection → M4 ImagingQualityEvaluator
  → M5 ObservationBuilder → M8 RewardFunction / ConstraintCosts

Action space:   Box(4,)  [vx_d, vy_d, vz_d, psi_dot_d]  normalized to [-1, 1]
Observation space: set by ObservationBuilder after injection

References:
  - code_module_generation_plan_v2.md §3 (M1a spec)
  - base.yaml env / quadrotor / camera / target sections
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import gymnasium as gym
except ImportError:
    import gym

from common.types import (
    QuadrotorState,
    TargetState,
    ImageProjection,
    ImagingQuality,
    CameraIntrinsics,
    CameraExtrinsics,
)
from env.target_motion import TargetMotionGenerator, MotionProfile
from env.quadrotor_dynamics import QuadrotorDynamics
from control.so3_controller import SO3GeometricController, SO3ControllerGains, SO3ControlOutput
from perception.camera_projection import FixedCameraProjection
from perception.imaging_quality import ImagingQualityEvaluator
from perception.observation import (
    ObservationBuilder,
    Level0ObservationBuilder,
    Level1ObservationBuilder,
    ObsConfig,
)
from rl.reward import RewardFunction, ConstraintCosts


@dataclass
class EnvConfig:
    """Bundled configuration slices for the mock environment."""
    dt: float
    max_episode_steps: int
    initial_height: float
    action_vel_scale: float
    action_yaw_rate_scale: float


class PythonMockQuadEnv(gym.Env):
    """Python-only closed-loop quadrotor visual-keeping environment.

    Usage::

        cfg = Config("config/base.yaml")
        env = PythonMockQuadEnv(cfg)
        env.set_obs_builder(Level0ObservationBuilder(ObsConfig.from_config(cfg)))
        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step(action)
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Any):
        super().__init__()

        self._cfg = config
        self._dt = float(config.env.dt)
        self._max_steps = int(config.env.max_episode_steps)

        # ---- sub-modules --------------------------------------------------------
        # M2: target motion
        self._target_profile = MotionProfile.from_config(
            config.target,
            episode_length=self._dt * self._max_steps,
        )

        # M6: inner controller
        gains = SO3ControllerGains.from_config(config.inner_controller)
        self._inner_ctrl = SO3GeometricController(
            gains=gains,
            mass=float(config.quadrotor.mass),
            J=np.array(config.quadrotor.J, dtype=np.float64),
            f_min=float(config.quadrotor.min_thrust),
            f_max=float(config.quadrotor.max_thrust),
            tau_max=float(config.quadrotor.max_torque),
        )

        # Dynamics
        self._dynamics = QuadrotorDynamics.from_config(config.quadrotor, dt=self._dt)

        # M3: camera
        ci = CameraIntrinsics.from_config(config.camera)
        ce = CameraExtrinsics.from_config(config.camera)
        self._camera = FixedCameraProjection(ci, ce, safe_margin_ratio=float(config.camera.safe_margin_ratio))

        # M4: quality evaluator
        self._quality_eval = ImagingQualityEvaluator.from_config(
            config.camera, config.target, config.constraints,
        )

        # M8: reward + costs
        self._reward_fn = RewardFunction(config)
        self._constraint_costs = ConstraintCosts(config)

        # ---- state placeholders -------------------------------------------------
        self._target_gen: TargetMotionGenerator | None = None
        self._quad_state: QuadrotorState | None = None
        self._target_state: TargetState | None = None
        self._p_d: np.ndarray | None = None       # desired position
        self._v_d: np.ndarray | None = None       # desired velocity
        self._psi_d: float = 0.0                   # desired yaw
        self._psi_dot_d: float = 0.0                # desired yaw rate
        self._u_prev: float = 0.0
        self._v_prev: float = 0.0
        self._step_count: int = 0
        self._last_control: SO3ControlOutput | None = None

        # ---- action / observation spaces ----------------------------------------
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32,
        )

        # observation builder injected later
        self._obs_builder: ObservationBuilder | None = None
        self.observation_space: gym.spaces.Box | None = None  # type: ignore[assignment]

        # ---- constants from config ----------------------------------------------
        rl = config.rl
        self._use_ppo = str(rl.algorithm).lower() == "ppo"
        self._p_d_max = 200.0       # max position offset before clamping

        # Action / trajectory smoothing
        env_cfg = config.env
        self._beta = float(getattr(env_cfg, "action_smoothing_beta", 0.6))
        self._accel_scale = float(getattr(env_cfg, "desired_acceleration_scale", 2.0))
        self._action_clip = float(getattr(env_cfg, "action_clip", 1.0))

    # ---- public: observation builder injection ---------------------------------

    def set_obs_builder(self, builder: ObservationBuilder) -> None:
        """Inject the observation builder (call before first reset)."""
        self._obs_builder = builder
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(builder.obs_dim,), dtype=np.float32,
        )

    # ---- gym.Env interface ------------------------------------------------------

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        if self._obs_builder is None:
            raise RuntimeError("Call set_obs_builder() before reset().")

        # Initial quadrotor state — flat hover
        self._quad_state = QuadrotorState(
            p_U=np.array([0.0, 0.0, 5.0], dtype=np.float64),
            v_U=np.zeros(3, dtype=np.float64),
            R_U=np.eye(3, dtype=np.float64),
            Omega_U=np.zeros(3, dtype=np.float64),
        )

        # Initial desired trajectory = current state
        self._p_d = self._quad_state.p_U.copy()
        self._v_d = np.zeros(3, dtype=np.float64)
        self._psi_d = 0.0
        self._psi_dot_d = 0.0
        self._v_d_prev = np.zeros(3, dtype=np.float64)

        # Target motion generator
        init_pos = self._quad_state.p_U + np.array(
            self._cfg.target.initial_position, dtype=np.float64,
        )
        self._target_gen = TargetMotionGenerator(self._target_profile, init_pos)
        self._target_gen.reset(t=0.0)
        self._target_state = self._target_gen.get_state()

        # First projection for initial (u, v) and quality
        proj = self._camera.project(
            self._quad_state.p_U, self._quad_state.R_U, self._target_state.p_T,
        )
        self._u_prev, self._v_prev = float(proj.u), float(proj.v)

        # Initial quality evaluation (V_img = 0 on first step)
        quality = self._quality_eval.evaluate(
            self._quad_state.p_U,
            self._quad_state.R_U,
            self._target_state.p_T,
            proj,
            self._u_prev, self._v_prev,
            self._dt,
        )

        # Set A_min based on initial pixel area
        self._quality_eval.set_initial_area(quality.A_px)
        self._constraint_costs.set_initial_area(quality.A_px)

        self._step_count = 0
        self._last_control = None

        obs = self._build_obs(proj, quality)
        info = self._build_info(proj, quality, 0.0)
        return obs.astype(np.float32), info

    def step(
        self, action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        act = np.asarray(action, dtype=np.float64).flatten()
        if act.size != 4:
            raise ValueError(f"Action must have 4 elements, got {act.size}")

        # Enforce action bounds
        act = np.clip(act, -self._action_clip, self._action_clip)

        # ---- 1. Decode action ---------------------------------------------------
        vx_d_raw = float(act[0] * self._cfg.quadrotor.max_velocity)
        vy_d_raw = float(act[1] * self._cfg.quadrotor.max_velocity)
        vz_d_raw = float(act[2] * self._cfg.quadrotor.max_vertical_velocity)
        psi_dot_raw = float(act[3] * self._cfg.quadrotor.max_angular_velocity)

        # ---- 2. Update desired trajectory (with smoothing) -----------------------
        if hasattr(self, "_v_d_prev"):
            vx_d = self._beta * self._v_d_prev[0] + (1.0 - self._beta) * vx_d_raw
            vy_d = self._beta * self._v_d_prev[1] + (1.0 - self._beta) * vy_d_raw
            vz_d = self._beta * self._v_d_prev[2] + (1.0 - self._beta) * vz_d_raw
            psi_dot = self._beta * self._psi_dot_d + (1.0 - self._beta) * psi_dot_raw
        else:
            vx_d, vy_d, vz_d = vx_d_raw, vy_d_raw, vz_d_raw
            psi_dot = psi_dot_raw

        self._v_d = np.array([vx_d, vy_d, vz_d], dtype=np.float64)
        self._p_d = self._p_d + self._v_d * self._dt
        self._psi_dot_d = psi_dot
        self._psi_d += psi_dot * self._dt

        # Clamp desired position
        self._p_d = np.clip(self._p_d, -self._p_d_max, self._p_d_max)

        # Desired acceleration (finite-difference, clamped)
        if hasattr(self, "_v_d_prev"):
            a_d = (self._v_d - self._v_d_prev) / self._dt
            a_norm = float(np.linalg.norm(a_d))
            a_max = self._cfg.quadrotor.max_acceleration_xy * self._accel_scale
            if a_norm > a_max:
                a_d = a_d * (a_max / a_norm)
        else:
            a_d = np.zeros(3)
        self._v_d_prev = self._v_d.copy()

        # ---- 3. SO(3) inner controller → f, tau --------------------------------
        ctrl_out = self._inner_ctrl.compute_control(
            self._quad_state.p_U,
            self._quad_state.v_U,
            self._quad_state.R_U,
            self._quad_state.Omega_U,
            self._p_d,
            self._v_d,
            a_d,
            self._psi_d,
            psi_dot_d=self._psi_dot_d,
        )
        self._last_control = ctrl_out

        # ---- 4. Integrate dynamics ----------------------------------------------
        self._quad_state = self._dynamics.step(
            self._quad_state, ctrl_out.f, ctrl_out.tau,
        )

        # ---- 5. Advance target ------------------------------------------------
        self._target_state = self._target_gen.step(self._dt)

        # ---- 6. Camera projection ----------------------------------------------
        proj = self._camera.project(
            self._quad_state.p_U,
            self._quad_state.R_U,
            self._target_state.p_T,
        )

        # ---- 7. Imaging quality ------------------------------------------------
        quality = self._quality_eval.evaluate(
            self._quad_state.p_U,
            self._quad_state.R_U,
            self._target_state.p_T,
            proj,
            self._u_prev, self._v_prev,
            self._dt,
        )
        self._u_prev, self._v_prev = float(proj.u), float(proj.v)

        # ---- 8. Observation ----------------------------------------------------
        obs = self._build_obs(proj, quality)

        # ---- 9. Reward ---------------------------------------------------------
        reward = self._reward_fn.compute(
            e_img=quality.e_img,
            Q_t=quality.Q_t,
            V_img=quality.V_img,
            Omega_U=self._quad_state.Omega_U,
            R_U=self._quad_state.R_U,
            R_U_ref=np.eye(3),
            action=act,
        )

        # ---- 10. Costs ---------------------------------------------------------
        fov_margin = self._camera.fov_margin(float(proj.u), float(proj.v))
        costs = self._constraint_costs.compute_all(
            fov_margin=fov_margin,
            Q_t=quality.Q_t,
            A_px=quality.A_px,
            B_t=quality.B_t,
            z_U=float(self._quad_state.p_U[2]),
            Omega_norm=float(np.linalg.norm(self._quad_state.Omega_U)),
            f=float(ctrl_out.f),
            tau_norm=float(np.linalg.norm(ctrl_out.tau)),
        )

        # ---- 11. Termination / truncation --------------------------------------
        self._step_count += 1

        terminated = bool(
            not proj.in_fov
            or float(self._quad_state.p_U[2]) < float(self._cfg.constraints.min_height)
            or float(self._quad_state.p_U[2]) > float(self._cfg.constraints.max_height)
        )
        truncated = self._step_count >= self._max_steps

        # ---- 12. Info dict -----------------------------------------------------
        info = self._build_info(proj, quality, reward)
        info.update(costs)
        info["action"] = act

        return obs.astype(np.float32), float(reward), terminated, truncated, info

    # ---- helpers ---------------------------------------------------------------

    def _build_obs(self, proj: ImageProjection, quality: ImagingQuality) -> np.ndarray:
        return self._obs_builder.build(
            quad_state=self._quad_state,
            target_state=self._target_state,
            proj=proj,
            quality=quality,
            step_count=self._step_count,
        )

    def _build_info(
        self, proj: ImageProjection, quality: ImagingQuality, reward: float,
    ) -> dict:
        qs = self._quad_state
        ts = self._target_state
        yaw, roll, pitch = 0.0, 0.0, 0.0
        if qs.R_U is not None:
            try:
                yaw = float(np.arctan2(qs.R_U[1, 0], qs.R_U[0, 0]))
                roll = float(np.arcsin(np.clip(-qs.R_U[1, 2], -1.0, 1.0)))
                pitch = float(np.arctan2(qs.R_U[0, 2], qs.R_U[2, 2]))
            except (IndexError, ValueError):
                pass

        return {
            "u": float(proj.u),
            "v": float(proj.v),
            "in_fov": bool(proj.in_fov),
            "fov_margin": self._camera.fov_margin(float(proj.u), float(proj.v)),
            "e_img_norm": float(np.linalg.norm(quality.e_img)),
            "A_px": float(quality.A_px),
            "V_img": float(quality.V_img),
            "B_t": float(quality.B_t),
            "alpha": float(quality.alpha),
            "Q_t": float(quality.Q_t),
            "z_U": float(qs.p_U[2]),
            "Omega_norm": float(np.linalg.norm(qs.Omega_U)),
            "p_U_0": float(qs.p_U[0]),
            "p_U_1": float(qs.p_U[1]),
            "p_U_2": float(qs.p_U[2]),
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "p_T_0": float(ts.p_T[0]),
            "p_T_1": float(ts.p_T[1]),
            "sigma_T": ts.sigma_T,
            "reward": reward,
        }

    # ---- public: accessors ---------------------------------------------------

    def get_ground_truth_state(self) -> "EnvState":
        from common.types import EnvState
        return EnvState(
            quadrotor=self._quad_state,
            target=self._target_state,
            time=self._step_count * self._dt,
            f=float(self._last_control.f) if self._last_control else 0.0,
            tau=self._last_control.tau.copy() if self._last_control else np.zeros(3),
        )

    def get_rgb_image(self) -> None:
        return None

    def get_depth_image(self) -> None:
        return None

    def get_segmentation(self) -> None:
        return None
