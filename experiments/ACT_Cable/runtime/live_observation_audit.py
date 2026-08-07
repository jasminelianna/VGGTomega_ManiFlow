#!/usr/bin/env python3

from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState

from act_cable_runtime import ACTCablePreprocessor
from act_cable_safety import AbsoluteActionSafetyGate


CONTRACT = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "act_training_contract.json"
)
SAFETY = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "act_deployment_safety_config.json"
)
REPORT = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "phase8f_live_observation_audit.json"
)
LOG = Path(
    "/home/cartin/workspaces/ACT_Cable/pilot/"
    "phase8f_live_observations.npz"
)

TOPICS = {
    "image": "/zed/zed_node/rgb/color/rect/image",
    "robot1": "/robot1/joint_states",
    "gripper1": "/gripper1/joint_states",
    "robot2": "/robot2/joint_states",
    "gripper2": "/gripper2/joint_states",
}

EXPECTED_NAMES = {
    "robot1": [
        "robot1_shoulder_pan_joint",
        "robot1_shoulder_lift_joint",
        "robot1_elbow_joint",
        "robot1_wrist_1_joint",
        "robot1_wrist_2_joint",
        "robot1_wrist_3_joint",
    ],
    "gripper1": ["gripper1_finger_joint"],
    "robot2": [
        "robot2_shoulder_pan_joint",
        "robot2_shoulder_lift_joint",
        "robot2_elbow_joint",
        "robot2_wrist_1_joint",
        "robot2_wrist_2_joint",
        "robot2_wrist_3_joint",
    ],
    "gripper2": ["gripper2_finger_joint"],
}

TARGET_SAMPLES = 100
MAX_AGE_MS = 250.0
MAX_SKEW_MS = 150.0
TIMEOUT_SECONDS = 30.0


class LiveObservationAudit(Node):
    def __init__(self):
        super().__init__("act_cable_live_observation_audit")

        self.preprocessor = ACTCablePreprocessor(CONTRACT)
        self.gate = AbsoluteActionSafetyGate(SAFETY)

        self.latest = {}
        self.image_rgb = None
        self.image_receipt_ns = None
        self.last_processed_image_ns = None

        self.qpos_samples = []
        self.image_receipts = []
        self.maximum_ages_ms = []
        self.skews_ms = []
        self.rejected_stale = 0
        self.task_envelope_violations = 0

        self.started = time.monotonic()
        self.failed = False
        self.failure_reason = None
        self.done = False
        self._subscription_handles = []

        self._subscription_handles.append(
            self.create_subscription(
                Image,
                TOPICS["image"],
                self.on_image,
                qos_profile_sensor_data,
            )
        )

        for key in ("robot1", "gripper1", "robot2", "gripper2"):
            self._subscription_handles.append(
                self.create_subscription(
                    JointState,
                    TOPICS[key],
                    partial(
                        self.on_joint_state,
                        key=key,
                        expected_names=EXPECTED_NAMES[key],
                    ),
                    qos_profile_sensor_data,
                )
            )

        self.timer = self.create_timer(0.02, self.tick)

        print("Observation-only node started")
        print("Publishers created: 0")
        print("Robot command interfaces imported: 0")

    def receipt_time_ns(self) -> int:
        return int(self.get_clock().now().nanoseconds)

    def on_joint_state(
        self,
        message: JointState,
        *,
        key: str,
        expected_names: list[str],
    ):
        if len(message.name) != len(message.position):
            raise RuntimeError(
                f"{key}: name/position length mismatch"
            )

        by_name = {
            name: float(position)
            for name, position in zip(
                message.name,
                message.position,
            )
        }

        missing = [
            name
            for name in expected_names
            if name not in by_name
        ]

        if missing:
            raise RuntimeError(
                f"{key}: missing joints {missing}"
            )

        values = np.asarray(
            [by_name[name] for name in expected_names],
            dtype=np.float64,
        )

        if not np.isfinite(values).all():
            raise RuntimeError(
                f"{key}: NaN or Inf in joint state"
            )

        self.latest[key] = (
            values,
            self.receipt_time_ns(),
        )

    def on_image(self, message: Image):
        if message.encoding.lower() != "bgra8":
            raise RuntimeError(
                f"Expected bgra8, got {message.encoding}"
            )

        if (
            int(message.width) != 960
            or int(message.height) != 540
            or int(message.step) < 960 * 4
        ):
            raise RuntimeError(
                "Unexpected live ZED image layout"
            )

        raw = np.frombuffer(
            message.data,
            dtype=np.uint8,
            count=int(message.height) * int(message.step),
        ).reshape(
            int(message.height),
            int(message.step),
        )

        bgra = raw[:, : int(message.width) * 4].reshape(
            int(message.height),
            int(message.width),
            4,
        )

        self.image_rgb = self.preprocessor.bgra_to_rgb(
            bgra
        )
        self.image_receipt_ns = self.receipt_time_ns()

    def fail(self, reason: str):
        self.failed = True
        self.failure_reason = reason
        self.finish()

    def tick(self):
        if self.done:
            return

        if time.monotonic() - self.started > TIMEOUT_SECONDS:
            self.fail(
                f"Timed out with only "
                f"{len(self.qpos_samples)}/{TARGET_SAMPLES} "
                f"valid observations"
            )
            return

        if (
            self.image_rgb is None
            or self.image_receipt_ns is None
            or any(
                key not in self.latest
                for key in EXPECTED_NAMES
            )
        ):
            return

        if self.image_receipt_ns == self.last_processed_image_ns:
            return

        self.last_processed_image_ns = self.image_receipt_ns

        receipts = [self.image_receipt_ns]
        receipts.extend(
            self.latest[key][1]
            for key in (
                "robot1",
                "gripper1",
                "robot2",
                "gripper2",
            )
        )

        now_ns = self.receipt_time_ns()
        maximum_age_ms = (
            now_ns - min(receipts)
        ) / 1e6
        skew_ms = (
            max(receipts) - min(receipts)
        ) / 1e6

        if (
            maximum_age_ms > MAX_AGE_MS
            or skew_ms > MAX_SKEW_MS
        ):
            self.rejected_stale += 1
            return

        qpos = np.concatenate(
            [
                self.latest["robot1"][0],
                self.latest["gripper1"][0],
                self.latest["robot2"][0],
                self.latest["gripper2"][0],
            ]
        )

        if qpos.shape != (14,):
            self.fail(f"Bad qpos shape: {qpos.shape}")
            return

        if np.any(qpos < self.gate.hard_min) or np.any(
            qpos > self.gate.hard_max
        ):
            self.fail("Live qpos violates hard bounds")
            return

        outside_task = (
            (qpos < self.gate.task_min)
            | (qpos > self.gate.task_max)
        )

        if outside_task.any():
            self.task_envelope_violations += 1
            self.fail(
                "Live qpos lies outside task envelope at "
                f"indices "
                f"{np.flatnonzero(outside_task).tolist()}"
            )
            return

        image_tensor = self.preprocessor.preprocess_rgb(
            self.image_rgb
        )
        qpos_tensor = self.preprocessor.preprocess_qpos(
            qpos.astype(np.float32)
        )

        if image_tensor.shape != (1, 1, 3, 288, 512):
            self.fail(
                f"Bad image tensor shape: "
                f"{tuple(image_tensor.shape)}"
            )
            return

        if qpos_tensor.shape != (1, 14):
            self.fail(
                f"Bad qpos tensor shape: "
                f"{tuple(qpos_tensor.shape)}"
            )
            return

        if not torch.isfinite(image_tensor).all():
            self.fail("Image tensor contains NaN or Inf")
            return

        if not torch.isfinite(qpos_tensor).all():
            self.fail("Qpos tensor contains NaN or Inf")
            return

        self.qpos_samples.append(qpos.copy())
        self.image_receipts.append(self.image_receipt_ns)
        self.maximum_ages_ms.append(maximum_age_ms)
        self.skews_ms.append(skew_ms)

        count = len(self.qpos_samples)

        if count % 20 == 0:
            print(
                f"Valid observations: {count}/{TARGET_SAMPLES} | "
                f"age {maximum_age_ms:.1f} ms | "
                f"skew {skew_ms:.1f} ms"
            )

        if count >= TARGET_SAMPLES:
            self.finish()

    def finish(self):
        if self.done:
            return

        self.done = True
        self.timer.cancel()

        qpos_array = np.asarray(
            self.qpos_samples,
            dtype=np.float64,
        )

        status = (
            "failed"
            if self.failed
            else "passed"
        )

        report = {
            "status": status,
            "valid_observations": len(self.qpos_samples),
            "target_observations": TARGET_SAMPLES,
            "rejected_stale_or_skewed": self.rejected_stale,
            "maximum_allowed_age_ms": MAX_AGE_MS,
            "maximum_allowed_skew_ms": MAX_SKEW_MS,
            "observed_maximum_age_ms": (
                float(max(self.maximum_ages_ms))
                if self.maximum_ages_ms
                else None
            ),
            "observed_median_age_ms": (
                float(np.median(self.maximum_ages_ms))
                if self.maximum_ages_ms
                else None
            ),
            "observed_maximum_skew_ms": (
                float(max(self.skews_ms))
                if self.skews_ms
                else None
            ),
            "observed_median_skew_ms": (
                float(np.median(self.skews_ms))
                if self.skews_ms
                else None
            ),
            "task_envelope_violations": (
                self.task_envelope_violations
            ),
            "image_tensor_shape": [1, 1, 3, 288, 512],
            "qpos_tensor_shape": [1, 14],
            "checkpoint_loaded": False,
            "gpu_used": False,
            "publishers_created": 0,
            "robot_command_interfaces_imported": 0,
            "commands_enabled": False,
            "failure_reason": self.failure_reason,
        }

        REPORT.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        if len(qpos_array):
            LOG.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            np.savez_compressed(
                LOG,
                qpos=qpos_array,
                image_receipt_ns=np.asarray(
                    self.image_receipts,
                    dtype=np.int64,
                ),
                maximum_age_ms=np.asarray(
                    self.maximum_ages_ms,
                ),
                receive_skew_ms=np.asarray(
                    self.skews_ms,
                ),
            )

        print()
        print(
            "========== PHASE 8F LIVE OBSERVATION "
            f"{status.upper()} =========="
        )
        print(
            f"Valid observations:       "
            f"{len(self.qpos_samples)}/{TARGET_SAMPLES}"
        )
        print(
            f"Rejected stale/skewed:    "
            f"{self.rejected_stale}"
        )

        if self.maximum_ages_ms:
            print(
                f"Maximum receive age:      "
                f"{max(self.maximum_ages_ms):.3f} ms"
            )
            print(
                f"Maximum receive skew:     "
                f"{max(self.skews_ms):.3f} ms"
            )

        print(
            f"Task-envelope violations: "
            f"{self.task_envelope_violations}"
        )
        print("Image tensor:             (1, 1, 3, 288, 512)")
        print("Qpos tensor:              (1, 14)")
        print("Checkpoint loaded:        no")
        print("GPU used:                 no")
        print("Publishers created:       0")
        print("Robot commands enabled:   no")
        print(f"Report:                    {REPORT}")

        if self.failure_reason:
            print(
                f"Failure reason:            "
                f"{self.failure_reason}"
            )

        rclpy.shutdown()


def main():
    rclpy.init()
    node = LiveObservationAudit()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    if node.failed:
        raise RuntimeError(node.failure_reason)


if __name__ == "__main__":
    main()
