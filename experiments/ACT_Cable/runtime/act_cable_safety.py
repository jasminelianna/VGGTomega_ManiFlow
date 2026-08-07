from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class AbsoluteActionSafetyGate:
    def __init__(self, config_path):
        config_path = Path(config_path)

        self.config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        self.labels = list(
            self.config["dimension_labels"]
        )

        self.hard_min = np.asarray(
            self.config["hard_min"],
            dtype=np.float64,
        )
        self.hard_max = np.asarray(
            self.config["hard_max"],
            dtype=np.float64,
        )
        self.task_min = np.asarray(
            self.config["task_envelope_min"],
            dtype=np.float64,
        )
        self.task_max = np.asarray(
            self.config["task_envelope_max"],
            dtype=np.float64,
        )
        self.max_step = np.asarray(
            self.config["maximum_step"],
            dtype=np.float64,
        )

        expected_shape = (14,)

        for name, value in [
            ("hard_min", self.hard_min),
            ("hard_max", self.hard_max),
            ("task_min", self.task_min),
            ("task_max", self.task_max),
            ("max_step", self.max_step),
        ]:
            if value.shape != expected_shape:
                raise RuntimeError(
                    f"{name} has shape {value.shape}"
                )

        if np.any(self.hard_min >= self.hard_max):
            raise RuntimeError("Invalid hard bounds")

        if np.any(self.task_min >= self.task_max):
            raise RuntimeError("Invalid task envelope")

        if np.any(self.task_min < self.hard_min):
            raise RuntimeError(
                "Task minimum lies outside hard bounds"
            )

        if np.any(self.task_max > self.hard_max):
            raise RuntimeError(
                "Task maximum lies outside hard bounds"
            )

        if np.any(self.max_step <= 0):
            raise RuntimeError(
                "Maximum steps must be positive"
            )

        # This module only filters targets. It never sends them.
        self.commands_enabled = False

    @staticmethod
    def _action_array(value, name):
        array = np.asarray(
            value,
            dtype=np.float64,
        )

        if array.shape != (14,):
            raise ValueError(
                f"{name} must have shape (14,), "
                f"got {array.shape}"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"{name} contains NaN or Inf"
            )

        return array

    def filter(self, current_qpos, predicted_target):
        current = self._action_array(
            current_qpos,
            "current_qpos",
        )

        predicted = self._action_array(
            predicted_target,
            "predicted_target",
        )

        current_hard_violation = (
            (current < self.hard_min)
            | (current > self.hard_max)
        )

        if current_hard_violation.any():
            indices = np.flatnonzero(
                current_hard_violation
            ).tolist()

            raise RuntimeError(
                f"Current state violates hard bounds "
                f"at indices {indices}"
            )

        predicted_hard_violation = (
            (predicted < self.hard_min)
            | (predicted > self.hard_max)
        )

        gripper_indices = np.asarray(
            [6, 13],
            dtype=np.int64,
        )

        arm_mask = np.ones(
            14,
            dtype=bool,
        )
        arm_mask[gripper_indices] = False

        arm_hard_violation = (
            predicted_hard_violation
            & arm_mask
        )

        if arm_hard_violation.any():
            indices = np.flatnonzero(
                arm_hard_violation
            ).tolist()

            raise RuntimeError(
                f"Arm prediction violates hard bounds "
                f"at indices {indices}"
            )

        # Neural regressors may slightly overshoot a bounded
        # gripper value. Permit only a small overshoot, then clip.
        gripper_tolerance = 0.02

        gripper_values = predicted[
            gripper_indices
        ]

        gripper_too_far = (
            (
                gripper_values
                < self.hard_min[gripper_indices]
                - gripper_tolerance
            )
            | (
                gripper_values
                > self.hard_max[gripper_indices]
                + gripper_tolerance
            )
        )

        if gripper_too_far.any():
            indices = gripper_indices[
                gripper_too_far
            ].tolist()

            raise RuntimeError(
                f"Gripper prediction exceeds clipping "
                f"tolerance at indices {indices}"
            )

        bounded_prediction = predicted.copy()

        bounded_prediction[gripper_indices] = np.clip(
            bounded_prediction[gripper_indices],
            self.hard_min[gripper_indices],
            self.hard_max[gripper_indices],
        )

        gripper_clip_mask = (
            bounded_prediction != predicted
        )

        envelope_clipped = np.clip(
            bounded_prediction,
            self.task_min,
            self.task_max,
        )

        envelope_clip_mask = (
            (envelope_clipped != bounded_prediction)
            | gripper_clip_mask
        )

        raw_delta = envelope_clipped - current

        limited_delta = np.clip(
            raw_delta,
            -self.max_step,
            self.max_step,
        )

        step_clip_mask = (
            limited_delta != raw_delta
        )

        safe_target = current + limited_delta

        if not np.isfinite(safe_target).all():
            raise RuntimeError(
                "Safety gate produced NaN or Inf"
            )

        if np.any(safe_target < self.hard_min):
            raise RuntimeError(
                "Safe target fell below hard bounds"
            )

        if np.any(safe_target > self.hard_max):
            raise RuntimeError(
                "Safe target exceeded hard bounds"
            )

        metadata = {
            "envelope_clipped_dimensions": (
                np.flatnonzero(
                    envelope_clip_mask
                ).tolist()
            ),
            "step_clipped_dimensions": (
                np.flatnonzero(
                    step_clip_mask
                ).tolist()
            ),
            "maximum_requested_step": float(
                np.max(np.abs(raw_delta))
            ),
            "maximum_applied_step": float(
                np.max(np.abs(limited_delta))
            ),
            "commands_enabled": False,
        }

        return safe_target.astype(
            np.float64,
            copy=False,
        ), metadata
