#!/usr/bin/env python3
"""
Continuous live ManiFlow inference for the dual-UR10e cable task.

DRY-RUN ONLY:
- This script has no ROS action client.
- It cannot send robot or gripper commands.
- It only reads live observations, runs ManiFlow, and reports predictions.

Confirmed model format:
- observation history: 2 steps
- point cloud: 1024 x 6 per step
- state/action order:
    right arm (6), right gripper (1),
    left arm (6), left gripper (1)
- result["action"] shape: (batch, 15, 14)
- result["action"][0, 0] is the first future absolute state
"""

import os

# Must be set before importing rclpy.
os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
os.environ["ROS_DOMAIN_ID"] = "3"

import argparse
import importlib
import inspect
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import dill
import numpy as np
import rclpy
import torch
import zarr
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String


RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"
CAMERA_INFO_TOPIC = "/zed/zed_node/depth/camera_info"

R1_TOPIC = "/robot1/joint_states"       # RIGHT arm
R2_TOPIC = "/robot2/joint_states"       # LEFT arm
G1_TOPIC = "/gripper1/joint_states"     # RIGHT gripper
G2_TOPIC = "/gripper2/joint_states"     # LEFT gripper
STATUS_TOPIC = "/bimanual_teleop/status"

# We do not publish to these topics. We only check that no competing
# command source is active before continuing the deployment audit.
JOINT_TRAJECTORY_TOPIC = "/bimanual_teleop/joint_trajectory"
TARGET_JOINT_STATE_TOPIC = "/bimanual_teleop/target_joint_state"

CHECKPOINT_DEFAULT = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/outputs/"
    "cable_train_fixed/checkpoints/epoch99_final.ckpt"
)
ZARR_DEFAULT = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/cable_disentangle.zarr"
)

NUM_POINTS = 1024
ACTION_DIM = 14
EXPECTED_ACTION_STEPS = 15

MAX_SYNC_NS = 100_000_000       # 100 ms
MAX_RECEIPT_AGE_S = 0.50
MAX_STATUS_AGE_S = 1.0
STARTUP_TIMEOUT_S = 40.0
OBSERVATION_STALL_TIMEOUT_S = 3.0

ARM_SUFFIXES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

# Model order:
# 0:6   right arm
# 6     right gripper
# 7:13  left arm
# 13    left gripper
MODEL_ARM_INDICES = np.asarray(
    [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12],
    dtype=np.int64,
)

DISPLAY_ARM_NAMES = [
    "right_shoulder_pan",
    "right_shoulder_lift",
    "right_elbow",
    "right_wrist_1",
    "right_wrist_2",
    "right_wrist_3",
    "left_shoulder_pan",
    "left_shoulder_lift",
    "left_elbow",
    "left_wrist_1",
    "left_wrist_2",
    "left_wrist_3",
]


def stamp_to_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def decode_rgb(msg: Image) -> np.ndarray:
    if msg.encoding.lower() != "bgra8":
        raise ValueError(
            f"Expected RGB encoding bgra8, received {msg.encoding!r}"
        )

    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    rows = raw.reshape(msg.height, msg.step)
    bgra = rows[:, : msg.width * 4].reshape(
        msg.height,
        msg.width,
        4,
    )
    return np.ascontiguousarray(bgra[:, :, [2, 1, 0]])


def decode_depth(msg: Image) -> np.ndarray:
    if msg.encoding.upper() != "32FC1":
        raise ValueError(
            f"Expected depth encoding 32FC1, received {msg.encoding!r}"
        )

    dtype = ">f4" if msg.is_bigendian else "<f4"
    values_per_row = msg.step // 4

    depth = np.frombuffer(
        bytes(msg.data),
        dtype=dtype,
    ).reshape(msg.height, values_per_row)

    return depth[:, : msg.width].astype(
        np.float32,
        copy=False,
    )


def extract_arm(msg: JointState, robot_name: str) -> np.ndarray:
    mapping = {
        name: float(position)
        for name, position in zip(msg.name, msg.position)
    }

    values = []
    for suffix in ARM_SUFFIXES:
        full_name = f"{robot_name}_{suffix}"
        if full_name not in mapping:
            raise KeyError(
                f"Missing {full_name}; "
                f"available names={list(msg.name)}"
            )
        values.append(mapping[full_name])

    result = np.asarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(
            f"{robot_name} state contains NaN or infinity"
        )

    return result


def extract_gripper(msg: JointState, label: str) -> np.float32:
    if not msg.position:
        raise ValueError(
            f"{label} JointState contains no position"
        )

    value = np.float32(msg.position[0])

    if not np.isfinite(value):
        raise ValueError(
            f"{label} contains NaN or infinity"
        )

    if value < -0.05 or value > 1.05:
        raise ValueError(
            f"{label}={float(value):.6f} "
            "is outside the expected range"
        )

    return value


def make_point_cloud(
    depth: np.ndarray,
    rgb: np.ndarray,
    camera_matrix: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])
    cx = float(camera_matrix[0, 2])
    cy = float(camera_matrix[1, 2])

    valid = (
        np.isfinite(depth)
        & (depth > 0.1)
        & (depth < 2.0)
    )

    rows, cols = np.nonzero(valid)

    if len(rows) == 0:
        raise ValueError(
            "No valid depth pixels between 0.1 m and 2.0 m"
        )

    chosen = rng.choice(
        len(rows),
        size=NUM_POINTS,
        replace=len(rows) < NUM_POINTS,
    )

    v = rows[chosen]
    u = cols[chosen]
    z = depth[v, u].astype(np.float32, copy=False)

    x = (u.astype(np.float32) - cx) * z / fx
    y = (v.astype(np.float32) - cy) * z / fy

    xyz = np.stack(
        [x, y, z],
        axis=1,
    ).astype(np.float32)

    color = rgb[v, u].astype(np.float32) / 255.0

    return np.concatenate(
        [xyz, color],
        axis=1,
    ).astype(np.float32)


def find_workspace_class():
    module = importlib.import_module(
        "maniflow.workspace.train_maniflow_robotwin_workspace"
    )

    candidates = [
        obj
        for obj in vars(module).values()
        if (
            inspect.isclass(obj)
            and obj.__module__ == module.__name__
            and hasattr(obj, "load_payload")
            and hasattr(obj, "create_from_checkpoint")
        )
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            "Expected one ManiFlow workspace class, found "
            f"{[candidate.__name__ for candidate in candidates]}"
        )

    return candidates[0]


def load_policy(
    checkpoint_path: Path,
    device: torch.device,
):
    print(f"Loading checkpoint: {checkpoint_path}")

    payload = torch.load(
        checkpoint_path,
        pickle_module=dill,
        map_location="cpu",
    )

    workspace_class = find_workspace_class()
    workspace = workspace_class(payload["cfg"])

    excluded = tuple(
        key
        for key in payload["state_dicts"].keys()
        if key not in {"model", "ema_model"}
    )

    workspace.load_payload(
        payload,
        exclude_keys=excluded,
        include_keys=(),
    )

    policy = (
        workspace.ema_model
        if getattr(workspace, "ema_model", None) is not None
        else workspace.model
    )

    policy.to(device)
    policy.eval()
    del payload

    print("Policy:", type(policy).__name__)
    print(
        "Using EMA:",
        getattr(workspace, "ema_model", None) is not None,
    )

    return workspace, policy


def normalize_state_name(value: Any) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


class ContinuousDryRunNode(Node):
    def __init__(
        self,
        policy,
        device: torch.device,
        zarr_path: Path,
        duration_s: float,
        rate_hz: float,
        max_step_rad: float,
        max_raw_jump_rad: float,
        report_every: int,
    ):
        super().__init__("maniflow_continuous_dry_run")

        self.policy = policy
        self.device = device
        self.duration_s = duration_s
        self.rate_hz = rate_hz
        self.minimum_cycle_period_s = 1.0 / rate_hz
        self.max_step_rad = max_step_rad
        self.max_raw_jump_rad = max_raw_jump_rad
        self.report_every = report_every

        self.data_lock = threading.Lock()
        self.worker_lock = threading.Lock()

        self.latest = {
            "rgb": None,
            "depth": None,
            "robot1": None,
            "robot2": None,
            "gripper1": None,
            "gripper2": None,
        }

        self.camera_matrix = None
        self.status = None
        self.status_receipt_wall = None

        self.history = deque(maxlen=2)
        self.last_rgb_stamp = None
        self.last_valid_observation_wall = None
        self.rng = np.random.default_rng(0)

        self.done = False
        self.exit_code = 1
        self.error_message: Optional[str] = None

        self.startup_wall = time.monotonic()
        self.run_start_wall = None
        self.last_inference_start_wall = None

        self.inference_running = False
        self.worker_thread: Optional[threading.Thread] = None

        self.observation_count = 0
        self.inference_count = 0
        self.safe_count = 0
        self.rejected_count = 0

        self.inference_times = []
        self.inference_start_times = []
        self.sync_offsets_ms = []
        self.raw_arm_maxima = []

        root = zarr.open(str(zarr_path), mode="r")

        state_data = np.asarray(
            root["data/state"][:],
            dtype=np.float32,
        )
        action_data = np.asarray(
            root["data/action"][:],
            dtype=np.float32,
        )

        self.state_min = state_data.min(axis=0)
        self.state_max = state_data.max(axis=0)
        self.action_min = action_data.min(axis=0)
        self.action_max = action_data.max(axis=0)

        self.create_subscription(
            CameraInfo,
            CAMERA_INFO_TOPIC,
            self.camera_info_callback,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            Image,
            RGB_TOPIC,
            lambda message: self.store("rgb", message),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            Image,
            DEPTH_TOPIC,
            lambda message: self.store("depth", message),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            JointState,
            R1_TOPIC,
            lambda message: self.store("robot1", message),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            JointState,
            R2_TOPIC,
            lambda message: self.store("robot2", message),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            JointState,
            G1_TOPIC,
            lambda message: self.store("gripper1", message),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            JointState,
            G2_TOPIC,
            lambda message: self.store("gripper2", message),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            String,
            STATUS_TOPIC,
            self.status_callback,
            10,
        )

        # Poll at 50 Hz so the roughly 30 Hz camera stream is observed.
        self.timer = self.create_timer(0.02, self.process)

    def finish(
        self,
        exit_code: int,
        error_message: Optional[str] = None,
    ):
        with self.worker_lock:
            if self.done:
                return

            self.exit_code = exit_code
            self.error_message = error_message
            self.done = True

    def camera_info_callback(self, msg: CameraInfo):
        with self.data_lock:
            self.camera_matrix = np.asarray(
                msg.k,
                dtype=np.float32,
            ).reshape(3, 3)

    def store(self, key: str, msg):
        with self.data_lock:
            self.latest[key] = (
                msg,
                stamp_to_ns(msg.header.stamp),
                time.monotonic(),
            )

    def status_callback(self, msg: String):
        try:
            parsed = json.loads(msg.data)
        except Exception:
            parsed = {"raw": msg.data}

        with self.data_lock:
            self.status = parsed
            self.status_receipt_wall = time.monotonic()

    def process(self):
        if self.done:
            return

        now = time.monotonic()

        if self.run_start_wall is None:
            if now - self.startup_wall > STARTUP_TIMEOUT_S:
                self.finish(
                    2,
                    "Timed out waiting for the first two "
                    "synchronized observations.",
                )
                return
        else:
            elapsed_s = now - self.run_start_wall

            if elapsed_s >= self.duration_s:
                with self.worker_lock:
                    worker_running = self.inference_running

                if not worker_running:
                    self.finish(0)
                return

            if (
                self.last_valid_observation_wall is not None
                and (
                    now - self.last_valid_observation_wall
                    > OBSERVATION_STALL_TIMEOUT_S
                )
            ):
                self.finish(
                    3,
                    "The live observation pipeline stalled for more "
                    f"than {OBSERVATION_STALL_TIMEOUT_S:.1f} seconds.",
                )
                return

        with self.data_lock:
            if self.camera_matrix is None:
                return

            if any(
                item is None
                for item in self.latest.values()
            ):
                return

            if (
                self.status is None
                or self.status_receipt_wall is None
            ):
                return

            copied = dict(self.latest)
            camera_matrix = self.camera_matrix.copy()
            status = dict(self.status)
            status_age_s = now - self.status_receipt_wall

        if status_age_s > MAX_STATUS_AGE_S:
            return

        rgb_msg, rgb_stamp, _ = copied["rgb"]

        if rgb_stamp == self.last_rgb_stamp:
            return

        receipt_ages_s = {
            key: now - copied[key][2]
            for key in copied
        }

        if any(
            age_s > MAX_RECEIPT_AGE_S
            for age_s in receipt_ages_s.values()
        ):
            return

        sync_offsets_ns = {
            key: abs(rgb_stamp - copied[key][1])
            for key in (
                "depth",
                "robot1",
                "robot2",
                "gripper1",
                "gripper2",
            )
        }

        max_sync_ns = max(sync_offsets_ns.values())

        if max_sync_ns > MAX_SYNC_NS:
            return

        system_state = normalize_state_name(
            status.get("system_state", "")
        )

        allowed_states = {
            "teleop_passive",
            "motion_plan_idle",
        }

        if system_state not in allowed_states:
            self.finish(
                4,
                "Refusing dry inference because system_state="
                f"{status.get('system_state')!r}; "
                f"allowed={sorted(allowed_states)}",
            )
            return

        # This script cannot command the robots. We still verify that no
        # other command source is active before progressing toward V3/V4.
        joint_trajectory_publishers = self.count_publishers(
            JOINT_TRAJECTORY_TOPIC
        )
        target_state_publishers = self.count_publishers(
            TARGET_JOINT_STATE_TOPIC
        )

        if (
            joint_trajectory_publishers != 0
            or target_state_publishers != 0
        ):
            self.finish(
                5,
                "Another command-topic publisher exists: "
                f"joint_trajectory={joint_trajectory_publishers}, "
                f"target_joint_state={target_state_publishers}",
            )
            return

        try:
            rgb = decode_rgb(rgb_msg)
            depth = decode_depth(copied["depth"][0])

            point_cloud = make_point_cloud(
                depth,
                rgb,
                camera_matrix,
                self.rng,
            )

            right_arm = extract_arm(
                copied["robot1"][0],
                "robot1",
            )

            left_arm = extract_arm(
                copied["robot2"][0],
                "robot2",
            )

            right_gripper = extract_gripper(
                copied["gripper1"][0],
                "right_gripper",
            )

            left_gripper = extract_gripper(
                copied["gripper2"][0],
                "left_gripper",
            )

            state = np.concatenate(
                [
                    right_arm,
                    [right_gripper],
                    left_arm,
                    [left_gripper],
                ]
            ).astype(np.float32)

        except Exception as exc:
            self.finish(
                6,
                f"Preprocessing failed: "
                f"{type(exc).__name__}: {exc}",
            )
            return

        self.last_rgb_stamp = rgb_stamp
        self.last_valid_observation_wall = now

        self.history.append(
            (
                point_cloud,
                state,
                rgb_stamp,
                max_sync_ns,
            )
        )

        self.observation_count += 1

        if len(self.history) < 2:
            return

        with self.worker_lock:
            if self.inference_running:
                return

            if (
                self.last_inference_start_wall is not None
                and (
                    now - self.last_inference_start_wall
                    < self.minimum_cycle_period_s
                )
            ):
                return

            point_cloud_np = np.stack(
                [item[0] for item in self.history],
                axis=0,
            )[None, ...]

            agent_pos_np = np.stack(
                [item[1] for item in self.history],
                axis=0,
            )[None, ...]

            self.inference_running = True
            self.last_inference_start_wall = now

            if self.run_start_wall is None:
                self.run_start_wall = now

            self.worker_thread = threading.Thread(
                target=self.run_inference_worker,
                args=(
                    point_cloud_np,
                    agent_pos_np,
                    max_sync_ns,
                    system_state,
                    now,
                ),
                daemon=True,
            )

            self.worker_thread.start()

    def run_inference_worker(
        self,
        point_cloud_np: np.ndarray,
        agent_pos_np: np.ndarray,
        max_sync_ns: int,
        system_state: str,
        inference_start_wall: float,
    ):
        try:
            current_state = agent_pos_np[0, -1].copy()

            current_out_of_distribution = (
                (current_state < self.state_min)
                | (current_state > self.state_max)
            )

            if np.any(current_out_of_distribution):
                self.finish(
                    7,
                    "Current state is outside the training range "
                    "at model dimensions "
                    f"{np.flatnonzero(current_out_of_distribution).tolist()}",
                )
                return

            observation = {
                "point_cloud": torch.from_numpy(
                    point_cloud_np
                ).to(self.device),
                "agent_pos": torch.from_numpy(
                    agent_pos_np
                ).to(self.device),
            }

            # Match the guarded one-step controller's repeatable sampling.
            torch.manual_seed(0)

            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(0)
                torch.cuda.synchronize()

            inference_start = time.perf_counter()

            with torch.inference_mode():
                result = self.policy.predict_action(
                    observation
                )

            if self.device.type == "cuda":
                torch.cuda.synchronize()

            inference_s = (
                time.perf_counter() - inference_start
            )

            prediction = (
                result["action"][0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            expected_shape = (
                EXPECTED_ACTION_STEPS,
                ACTION_DIM,
            )

            if prediction.shape != expected_shape:
                self.finish(
                    8,
                    "Unexpected result['action'] shape: "
                    f"{prediction.shape}; "
                    f"expected {expected_shape}",
                )
                return

            if not np.isfinite(prediction).all():
                self.finish(
                    9,
                    "Prediction contains NaN or infinity.",
                )
                return

            first_action = prediction[0]

            # The model predicts an absolute next state.
            raw_delta = first_action - current_state
            raw_arm_delta = raw_delta[MODEL_ARM_INDICES]

            raw_arm_max = float(
                np.max(np.abs(raw_arm_delta))
            )

            rejection_reasons = []

            if raw_arm_max > self.max_raw_jump_rad:
                rejection_reasons.append(
                    "raw arm jump "
                    f"{raw_arm_max:.6f} rad exceeds "
                    f"{self.max_raw_jump_rad:.6f} rad"
                )

            predicted_arm_out_of_range = (
                (
                    first_action[MODEL_ARM_INDICES]
                    < self.action_min[MODEL_ARM_INDICES]
                )
                | (
                    first_action[MODEL_ARM_INDICES]
                    > self.action_max[MODEL_ARM_INDICES]
                )
            )

            if np.any(predicted_arm_out_of_range):
                bad_model_dimensions = MODEL_ARM_INDICES[
                    np.flatnonzero(
                        predicted_arm_out_of_range
                    )
                ].tolist()

                rejection_reasons.append(
                    "predicted arm action outside training "
                    f"range at dimensions {bad_model_dimensions}"
                )

            clipped_arm_delta = np.clip(
                raw_arm_delta,
                -self.max_step_rad,
                self.max_step_rad,
            )

            target_state = current_state.copy()

            target_state[MODEL_ARM_INDICES] = (
                current_state[MODEL_ARM_INDICES]
                + clipped_arm_delta
            )

            # Grippers remain unchanged in Phase V2.
            target_state[6] = current_state[6]
            target_state[13] = current_state[13]

            target_arm_out_of_range = (
                (
                    target_state[MODEL_ARM_INDICES]
                    < self.action_min[MODEL_ARM_INDICES]
                )
                | (
                    target_state[MODEL_ARM_INDICES]
                    > self.action_max[MODEL_ARM_INDICES]
                )
            )

            if np.any(target_arm_out_of_range):
                rejection_reasons.append(
                    "clamped arm target outside training range"
                )

            with self.worker_lock:
                self.inference_count += 1
                cycle = self.inference_count

                self.inference_times.append(inference_s)
                self.inference_start_times.append(
                    inference_start_wall
                )
                self.sync_offsets_ms.append(
                    max_sync_ns / 1e6
                )
                self.raw_arm_maxima.append(raw_arm_max)

                if rejection_reasons:
                    self.rejected_count += 1
                else:
                    self.safe_count += 1

            if rejection_reasons:
                safety_text = (
                    "REJECT: "
                    + "; ".join(rejection_reasons)
                )
            else:
                safety_text = "SAFE"

            clipped_max = float(
                np.max(np.abs(clipped_arm_delta))
            )

            print(
                f"[{cycle:03d}] "
                f"inference={inference_s:.4f}s  "
                f"sync={max_sync_ns / 1e6:.2f}ms  "
                f"raw_max={raw_arm_max:.6f}rad  "
                f"clipped_max={clipped_max:.6f}rad  "
                f"state={system_state}  "
                f"{safety_text}",
                flush=True,
            )

            if (
                cycle == 1
                or cycle % self.report_every == 0
            ):
                print(
                    f"{'joint':<28} "
                    f"{'raw delta(rad)':>15} "
                    f"{'clipped(rad)':>15}"
                )
                print("-" * 62)

                for name, raw, clipped in zip(
                    DISPLAY_ARM_NAMES,
                    raw_arm_delta,
                    clipped_arm_delta,
                ):
                    print(
                        f"{name:<28} "
                        f"{float(raw):>15.7f} "
                        f"{float(clipped):>15.7f}"
                    )

                print("-" * 62, flush=True)

        except Exception as exc:
            self.finish(
                10,
                "Inference worker failed: "
                f"{type(exc).__name__}: {exc}",
            )

        finally:
            with self.worker_lock:
                self.inference_running = False

    def wait_for_worker(self):
        worker = self.worker_thread

        if worker is not None and worker.is_alive():
            print(
                "Waiting for the current inference cycle "
                "to finish..."
            )
            worker.join()

    def print_summary(self):
        print("\n" + "=" * 78)
        print("MANIFLOW CONTINUOUS DRY-RUN SUMMARY")
        print("=" * 78)
        print("Robot commands sent: 0")
        print(
            "Accepted synchronized observations:",
            self.observation_count,
        )
        print("Inference cycles:", self.inference_count)
        print(
            "Safety-passing predictions:",
            self.safe_count,
        )
        print(
            "Safety-rejected predictions:",
            self.rejected_count,
        )

        if self.inference_times:
            inference_values = np.asarray(
                self.inference_times,
                dtype=np.float64,
            )

            print(
                "Inference time mean / median / max:",
                f"{inference_values.mean():.4f} / "
                f"{np.median(inference_values):.4f} / "
                f"{inference_values.max():.4f} s",
            )

            print(
                "Inference-only throughput:",
                f"{1.0 / inference_values.mean():.3f} Hz",
            )

        if len(self.inference_start_times) >= 2:
            start_values = np.asarray(
                self.inference_start_times,
                dtype=np.float64,
            )

            intervals = np.diff(start_values)
            positive_intervals = intervals[
                intervals > 0
            ]

            if len(positive_intervals) > 0:
                print(
                    "Achieved cycle rate:",
                    f"{1.0 / positive_intervals.mean():.3f} Hz",
                )

                print(
                    "Median cycle rate:",
                    f"{1.0 / np.median(positive_intervals):.3f} Hz",
                )

        if self.sync_offsets_ms:
            sync_values = np.asarray(
                self.sync_offsets_ms,
                dtype=np.float64,
            )

            print(
                "Sync offset mean / max:",
                f"{sync_values.mean():.2f} / "
                f"{sync_values.max():.2f} ms",
            )

        if self.raw_arm_maxima:
            raw_values = np.asarray(
                self.raw_arm_maxima,
                dtype=np.float64,
            )

            print(
                "Raw arm jump mean / max:",
                f"{raw_values.mean():.6f} / "
                f"{raw_values.max():.6f} rad",
            )

        if self.error_message:
            print("Final error:", self.error_message)

        print("Exit code:", self.exit_code)
        print("=" * 78)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_DEFAULT,
    )

    parser.add_argument(
        "--zarr",
        type=Path,
        default=ZARR_DEFAULT,
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help=(
            "Dry-inference duration in seconds, beginning "
            "with the first inference cycle. Default: 10."
        ),
    )

    parser.add_argument(
        "--rate-hz",
        type=float,
        default=1.0,
        help=(
            "Maximum inference-start rate. The achieved rate "
            "may be lower if inference is slower. Default: 1."
        ),
    )

    parser.add_argument(
        "--max-step-rad",
        type=float,
        default=0.005,
        help=(
            "Hypothetical per-joint arm clamp used only for "
            "dry-run reporting. Default: 0.005 rad."
        ),
    )

    parser.add_argument(
        "--max-raw-jump-rad",
        type=float,
        default=0.05,
        help=(
            "Mark a prediction rejected if its largest raw "
            "arm jump exceeds this. Default: 0.05 rad."
        ),
    )

    parser.add_argument(
        "--report-every",
        type=int,
        default=5,
        help=(
            "Print the full 12-joint delta table every N "
            "inferences. Default: 5."
        ),
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be positive")

    if args.rate_hz <= 0 or args.rate_hz > 30:
        parser.error(
            "--rate-hz must be greater than 0 and no more than 30"
        )

    if (
        args.max_step_rad <= 0
        or args.max_step_rad > 0.01
    ):
        parser.error(
            "--max-step-rad must be greater than 0 "
            "and no more than 0.01"
        )

    if args.max_raw_jump_rad <= 0:
        parser.error(
            "--max-raw-jump-rad must be positive"
        )

    if args.report_every <= 0:
        parser.error("--report-every must be positive")

    return args


def main():
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)

    if not args.zarr.exists():
        raise FileNotFoundError(args.zarr)

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 78)
    print("MANIFLOW CONTINUOUS DRY INFERENCE — PHASE V2")
    print("=" * 78)
    print("Commands can be sent by this script: NO")
    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print("Requested maximum rate:", args.rate_hz, "Hz")
    print("Duration:", args.duration, "s")
    print(
        "Hypothetical per-joint clamp:",
        args.max_step_rad,
        "rad",
    )
    print(
        "Raw-jump rejection threshold:",
        args.max_raw_jump_rad,
        "rad",
    )
    print("Expected policy action shape: (1, 15, 14)")
    print("=" * 78)

    workspace, policy = load_policy(
        args.checkpoint,
        device,
    )

    rclpy.init()

    node = ContinuousDryRunNode(
        policy=policy,
        device=device,
        zarr_path=args.zarr,
        duration_s=args.duration,
        rate_hz=args.rate_hz,
        max_step_rad=args.max_step_rad,
        max_raw_jump_rad=args.max_raw_jump_rad,
        report_every=args.report_every,
    )

    executor = MultiThreadedExecutor(
        num_threads=4
    )
    executor.add_node(node)

    try:
        while rclpy.ok() and not node.done:
            executor.spin_once(
                timeout_sec=0.1
            )

    except KeyboardInterrupt:
        print("\nCancelled by user.")
        node.finish(
            130,
            "Cancelled by user with Ctrl+C.",
        )

    finally:
        node.wait_for_worker()
        node.print_summary()

        try:
            executor.remove_node(node)
        except Exception:
            pass

        try:
            executor.shutdown()
        except Exception:
            pass

        try:
            node.destroy_node()
        except Exception:
            pass

        if rclpy.ok():
            rclpy.shutdown()

    _ = workspace
    sys.exit(node.exit_code)


if __name__ == "__main__":
    main()
