"""M13 – Logging & Metrics.

Provides TrainingLogger (TensorBoard / CSV) and EpisodeLogger
(per-step accumulation, per-episode aggregates).

References:
  - Theory doc §24, §25
  - base.yaml logging section
  - code_module_generation_plan_v2.md §13
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


# ---- Training logger --------------------------------------------------------


class TrainingLogger:
    """Writes scalar metrics to CSV and optionally TensorBoard.

    Usage::

        logger = TrainingLogger.from_config(cfg)
        logger.log_scalars("train/reward", {"r_t": 0.5, "r_center": -0.1}, step=0)
        logger.close()
    """

    def __init__(
        self,
        log_dir: str | Path = "logs",
        experiment_name: str = "default",
        tensorboard: bool = True,
    ):
        self._log_dir = Path(log_dir) / experiment_name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._run_dir = self._log_dir / timestamp
        self._run_dir.mkdir(parents=True, exist_ok=True)

        self._tensorboard = tensorboard
        self._writer = None
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._writer = SummaryWriter(log_dir=str(self._run_dir))
            except ImportError:
                self._tensorboard = False

        self._csv_path = self._run_dir / "metrics.csv"
        self._csv_file: Any = None
        self._csv_writer: Any = None
        self._csv_header_written = False

    @classmethod
    def from_config(cls, cfg: Any) -> "TrainingLogger":
        return cls(
            log_dir=str(cfg.logging.log_dir),
            experiment_name=str(cfg.experiment.name),
            tensorboard=bool(cfg.logging.tensorboard),
        )

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        if self._writer is not None:
            self._writer.add_scalar(tag, value, step)
        self._write_csv_row(tag, value, step)

    def log_scalars(self, prefix: str, scalars: dict[str, float], step: int) -> None:
        for key, value in scalars.items():
            tag = f"{prefix}/{key}" if prefix else key
            self.log_scalar(tag, value, step)

    def log_config(self, config_dict: dict) -> None:
        path = self._run_dir / "config.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, default=str)

    def save_checkpoint_path(self) -> Path:
        ckpt_dir = self._run_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        return ckpt_dir

    def close(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    @property
    def run_dir(self) -> Path:
        return self._run_dir

    def _write_csv_row(self, tag: str, value: float, step: int) -> None:
        if self._csv_file is None:
            self._csv_file = open(self._csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)

        if not self._csv_header_written:
            self._csv_writer.writerow(["step", "tag", "value"])
            self._csv_header_written = True

        self._csv_writer.writerow([step, tag, value])
        self._csv_file.flush()


# ---- Episode logger ---------------------------------------------------------


class EpisodeLogger:
    """Accumulates per-step data within one episode and flushes aggregates.

    Usage::

        ep = EpisodeLogger()
        ep.reset()
        for step in range(max_steps):
            info = {
                "u": 360.0, "v": 240.0, "in_fov": True,
                "fov_margin": 50.0, "Q_t": 0.85,
                "C_FOV": 0.0, "C_Q": 0.0, "C_total": 0.0,
                ...
            }
            ep.log_step(info)
        summary = ep.flush()
        print(summary["episode_return"])
    """

    def __init__(self, gamma: float = 0.99):
        self._gamma = float(gamma)
        self._steps: list[dict[str, float]] = []

    def reset(self) -> None:
        self._steps.clear()

    def log_step(self, info: dict[str, Any]) -> None:
        row = {}
        for k, v in info.items():
            if isinstance(v, (int, float, bool, np.bool_)):
                row[k] = float(v)
            elif isinstance(v, np.ndarray):
                if v.size <= 3:
                    for i, val in enumerate(v.flat):
                        row[f"{k}_{i}"] = float(val)
                else:
                    row[k] = float(np.linalg.norm(v))
        self._steps.append(row)

    def flush(self) -> dict[str, float]:
        if not self._steps:
            return {}

        n = len(self._steps)
        summary: dict[str, float] = {}

        # Episode return (discounted sum of rewards)
        rewards = [s.get("reward", 0.0) for s in self._steps]
        discounted = 0.0
        for r in reversed(rewards):
            discounted = r + self._gamma * discounted
        summary["episode_return"] = float(discounted)

        summary["episode_length"] = float(n)

        # Summations
        for key in ["C_FOV", "C_Q", "C_A", "C_B", "C_z", "C_Omega", "C_u", "C_total"]:
            summary[f"episode_cost_{key}"] = float(sum(s.get(key, 0.0) for s in self._steps))

        # Violation flags
        for key in ["in_fov", "Q_t", "B_t", "A_px"]:
            values = [s.get(key, 0.0) for s in self._steps]
            if key == "in_fov":
                summary["fov_violation"] = float(any(not bool(s.get("in_fov", True)) for s in self._steps))
            else:
                summary[f"{key}_min"] = float(min(values)) if values else 0.0
                summary[f"{key}_max"] = float(max(values)) if values else 0.0

        # Aggregates for common metrics
        summary["e_img_avg"] = float(np.mean([s.get("e_img_norm", 0.0) for s in self._steps]))
        summary["V_img_max"] = float(max(s.get("V_img", 0.0) for s in self._steps))

        return summary
