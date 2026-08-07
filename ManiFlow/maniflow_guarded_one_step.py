#!/usr/bin/env python3
"""
One guarded ManiFlow-predicted arm step for the dual-UR10e cable task.

DEFAULT: dry run only. No command is sent.

To send one step:
  python maniflow_guarded_one_step.py \
    --send --confirm SEND_GUARDED_STEP

Safety:
- Forces Fast DDS to match the bimanual_teleop Docker container.
- Requires fresh, synchronized ZED + robot + gripper observations.
- Requires TELEOP_PASSIVE or MOTION_PLAN_IDLE.
- Refuses concurrent publishers on the two command topics.
- Loads the trained EMA ManiFlow policy.
- Uses only the first predicted action.
- Preserves both grippers exactly; grippers are NOT commanded to move.
- Clamps every arm-joint change to +/- 0.005 rad by default.
- Refuses non-finite, out-of-range, stale, or unusually large predictions.
- Sends exactly one 14-D action goal.
"""

import os

# Must be set before importing rclpy.
os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
os.environ["ROS_DOMAIN_ID"] = "3"

import argparse
import importlib
import inspect
import json
import math
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import dill
import numpy as np
import rclpy
import torch
import zarr
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint


RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"
CAMERA_INFO_TOPIC = "/zed/zed_node/depth/camera_info"

R1_TOPIC = "/robot1/joint_states"       # RIGHT arm
R2_TOPIC = "/robot2/joint_states"       # LEFT arm
G1_TOPIC = "/gripper1/joint_states"     # RIGHT gripper
G2_TOPIC = "/gripper2/joint_states"     # LEFT gripper
STATUS_TOPIC = "/bimanual_teleop/status"

ACTION_NAME = "/bimanual_teleop/follow_joint_trajectory"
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
MAX_SYNC_NS = 100_000_000
MAX_RECEIPT_AGE_S = 0.50

ARM_SUFFIXES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

# Model state/action order:
# 0:6 robot1/right arm, 6 right gripper,
# 7:13 robot2/left arm, 13 left gripper.
MODEL_ARM_INDICES = np.asarray(
    [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12],
    dtype=np.int64,
)

RIGHT_FEEDBACK_NAMES = [
    "robot1_shoulder_pan_joint",
    "robot1_shoulder_lift_joint",
    "robot1_elbow_joint",
    "robot1_wrist_1_joint",
    "robot1_wrist_2_joint",
    "robot1_wrist_3_joint",
]
LEFT_FEEDBACK_NAMES = [
    "robot2_shoulder_pan_joint",
    "robot2_shoulder_lift_joint",
    "robot2_elbow_joint",
    "robot2_wrist_1_joint",
    "robot2_wrist_2_joint",
    "robot2_wrist_3_joint",
]

# Exact names expected by the bimanual_teleop command parser.
LEFT_COMMAND_NAMES = [
    "left_shoulder_pan",
    "left_shoulder_lift",
    "left_elbow",
    "left_wrist_1",
    "left_wrist_2",
    "left_wrist_3",
    "left_gripper",
]
RIGHT_COMMAND_NAMES = [
    "right_shoulder_pan",
    "right_shoulder_lift",
    "right_elbow",
    "right_wrist_1",
    "right_wrist_2",
    "right_wrist_3",
    "right_gripper",
]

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
    bgra = rows[:, : msg.width * 4].reshape(msg.height, msg.width, 4)
    return np.ascontiguousarray(bgra[:, :, [2, 1, 0]])


def decode_depth(msg: Image) -> np.ndarray:
    if msg.encoding.upper() != "32FC1":
        raise ValueError(
            f"Expected depth encoding 32FC1, received {msg.encoding!r}"
        )
    dtype = ">f4" if msg.is_bigendian else "<f4"
    values_per_row = msg.step // 4
    depth = np.frombuffer(
        bytes(msg.data), dtype=dtype
    ).reshape(msg.height, values_per_row)
    return depth[:, : msg.width].astype(np.float32, copy=False)


def extract_arm(msg: JointState, robot_name: str) -> np.ndarray:
    mapping = {
        name: float(position)
        for name, position in zip(msg.name, msg.position)
    }
    values = []
    for suffix in ARM_SUFFIXES:
        name = f"{robot_name}_{suffix}"
        if name not in mapping:
            raise KeyError(
                f"Missing {name}; available names={list(msg.name)}"
            )
        values.append(mapping[name])
    result = np.asarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{robot_name} state contains NaN/inf")
    return result


def extract_gripper(msg: JointState, label: str) -> np.float32:
    if not msg.position:
        raise ValueError(f"{label} JointState contains no position")
    value = np.float32(msg.position[0])
    if not np.isfinite(value):
        raise ValueError(f"{label} contains NaN/inf")
    if value < -0.05 or value > 1.05:
        raise ValueError(
            f"{label}={float(value):.6f} is outside expected range"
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

    valid = np.isfinite(depth) & (depth > 0.1) & (depth < 2.0)
    rows, cols = np.nonzero(valid)
    if len(rows) == 0:
        raise ValueError("No valid depth pixels in 0.1-2.0 m")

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
    xyz = np.stack([x, y, z], axis=1).astype(np.float32)
    color = rgb[v, u].astype(np.float32) / 255.0
    return np.concatenate([xyz, color], axis=1).astype(np.float32)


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
            f"{[c.__name__ for c in candidates]}"
        )
    return candidates[0]


def load_policy(checkpoint_path: Path, device: torch.device):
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
    print("Using EMA:", getattr(workspace, "ema_model", None) is not None)
    return workspace, policy


def normalize_state_name(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


class GuardedOneStepNode(Node):
    def __init__(
        self,
        policy,
        device: torch.device,
        zarr_path: Path,
        max_step_rad: float,
        max_raw_jump_rad: float,
        send_enabled: bool,
    ):
        super().__init__("maniflow_guarded_one_step")

        self.policy = policy
        self.device = device
        self.max_step_rad = max_step_rad
        self.max_raw_jump_rad = max_raw_jump_rad
        self.send_enabled = send_enabled

        self.lock = threading.Lock()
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
        self.status_receipt = None
        self.history = deque(maxlen=2)
        self.last_rgb_stamp = None
        self.rng = np.random.default_rng(0)

        self.done = False
        self.exit_code = 1
        self.start_wall = time.monotonic()
        self.goal_start_wall = None
        self.inference_started = False

        root = zarr.open(str(zarr_path), mode="r")
        state_data = np.asarray(root["data/state"][:], dtype=np.float32)
        action_data = np.asarray(root["data/action"][:], dtype=np.float32)
        self.state_min = state_data.min(axis=0)
        self.state_max = state_data.max(axis=0)
        self.action_min = action_data.min(axis=0)
        self.action_max = action_data.max(axis=0)

        self.action_client = ActionClient(
            self, FollowJointTrajectory, ACTION_NAME
        )

        self.create_subscription(
            CameraInfo,
            CAMERA_INFO_TOPIC,
            self.camera_info_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image, RGB_TOPIC, lambda m: self.store("rgb", m),
            qos_profile_sensor_data
        )
        self.create_subscription(
            Image, DEPTH_TOPIC, lambda m: self.store("depth", m),
            qos_profile_sensor_data
        )
        self.create_subscription(
            JointState, R1_TOPIC, lambda m: self.store("robot1", m),
            qos_profile_sensor_data
        )
        self.create_subscription(
            JointState, R2_TOPIC, lambda m: self.store("robot2", m),
            qos_profile_sensor_data
        )
        self.create_subscription(
            JointState, G1_TOPIC, lambda m: self.store("gripper1", m),
            qos_profile_sensor_data
        )
        self.create_subscription(
            JointState, G2_TOPIC, lambda m: self.store("gripper2", m),
            qos_profile_sensor_data
        )
        self.create_subscription(
            String, STATUS_TOPIC, self.status_callback, 10
        )

        self.timer = self.create_timer(0.02, self.process)

    def finish(self, code: int):
        self.exit_code = code
        self.done = True

    def camera_info_callback(self, msg: CameraInfo):
        with self.lock:
            self.camera_matrix = np.asarray(
                msg.k, dtype=np.float32
            ).reshape(3, 3)

    def store(self, key: str, msg):
        with self.lock:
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
        with self.lock:
            self.status = parsed
            self.status_receipt = time.monotonic()

    def process(self):
        if self.done:
            return

        now = time.monotonic()

        if self.goal_start_wall is not None:
            if now - self.goal_start_wall > 25.0:
                self.get_logger().error(
                    "Timed out waiting for the action result"
                )
                self.finish(20)
            return

        if now - self.start_wall > 40.0:
            self.get_logger().error(
                "Timed out waiting for synchronized observations"
            )
            self.finish(2)
            return

        if self.inference_started:
            return

        with self.lock:
            if self.camera_matrix is None:
                return
            if any(item is None for item in self.latest.values()):
                return
            if self.status is None or self.status_receipt is None:
                return
            copied = dict(self.latest)
            camera_matrix = self.camera_matrix.copy()
            status = dict(self.status)
            status_age = now - self.status_receipt

        if status_age > 1.0:
            return

        rgb_msg, rgb_stamp, rgb_receipt = copied["rgb"]
        if rgb_stamp == self.last_rgb_stamp:
            return

        receipt_ages = {
            key: now - copied[key][2] for key in copied
        }
        if any(age > MAX_RECEIPT_AGE_S for age in receipt_ages.values()):
            return

        sync_offsets = {
            key: abs(rgb_stamp - copied[key][1])
            for key in (
                "depth", "robot1", "robot2", "gripper1", "gripper2"
            )
        }
        max_sync_ns = max(sync_offsets.values())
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
            self.get_logger().error(
                "Refusing command: system_state="
                f"{status.get('system_state')!r}; "
                f"allowed={sorted(allowed_states)}"
            )
            self.finish(3)
            return

        other_joint_traj_publishers = self.count_publishers(
            JOINT_TRAJECTORY_TOPIC
        )
        other_joint_state_publishers = self.count_publishers(
            TARGET_JOINT_STATE_TOPIC
        )
        if other_joint_traj_publishers != 0 or other_joint_state_publishers != 0:
            self.get_logger().error(
                "Refusing command: another command-topic publisher exists. "
                f"joint_trajectory publishers={other_joint_traj_publishers}, "
                f"target_joint_state publishers={other_joint_state_publishers}"
            )
            self.finish(4)
            return

        try:
            rgb = decode_rgb(rgb_msg)
            depth = decode_depth(copied["depth"][0])
            point_cloud = make_point_cloud(
                depth, rgb, camera_matrix, self.rng
            )

            right_arm = extract_arm(
                copied["robot1"][0], "robot1"
            )
            left_arm = extract_arm(
                copied["robot2"][0], "robot2"
            )
            right_gripper = extract_gripper(
                copied["gripper1"][0], "right_gripper"
            )
            left_gripper = extract_gripper(
                copied["gripper2"][0], "left_gripper"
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
            self.get_logger().error(f"Preprocessing failed: {exc}")
            self.finish(5)
            return

        self.last_rgb_stamp = rgb_stamp
        self.history.append((point_cloud, state, rgb_stamp))

        if len(self.history) < 2:
            return

        self.inference_started = True
        self.run_inference_and_maybe_send(
            max_sync_ns=max_sync_ns,
            system_state=system_state,
        )

    def run_inference_and_maybe_send(
        self,
        max_sync_ns: int,
        system_state: str,
    ):
        point_cloud_np = np.stack(
            [item[0] for item in self.history], axis=0
        )[None, ...]
        agent_pos_np = np.stack(
            [item[1] for item in self.history], axis=0
        )[None, ...]

        current_state = agent_pos_np[0, -1].copy()

        current_ood = (
            (current_state < self.state_min)
            | (current_state > self.state_max)
        )
        if np.any(current_ood):
            self.get_logger().error(
                "Refusing command: current state outside training range "
                f"at dimensions {np.flatnonzero(current_ood).tolist()}"
            )
            self.finish(6)
            return

        observation = {
            "point_cloud": torch.from_numpy(
                point_cloud_np
            ).to(self.device),
            "agent_pos": torch.from_numpy(
                agent_pos_np
            ).to(self.device),
        }

        torch.manual_seed(0)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(0)
            torch.cuda.synchronize()

        start = time.perf_counter()
        with torch.inference_mode():
            result = self.policy.predict_action(observation)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        inference_s = time.perf_counter() - start

        prediction = (
            result["action"][0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        if prediction.ndim != 2 or prediction.shape[1] != 14:
            self.get_logger().error(
                f"Unexpected prediction shape: {prediction.shape}"
            )
            self.finish(7)
            return
        if not np.isfinite(prediction).all():
            self.get_logger().error(
                "Prediction contains NaN or infinity"
            )
            self.finish(8)
            return

        first_action = prediction[0]
        raw_delta = first_action - current_state
        raw_arm_delta = raw_delta[MODEL_ARM_INDICES]
        raw_arm_max = float(np.max(np.abs(raw_arm_delta)))

        if raw_arm_max > self.max_raw_jump_rad:
            self.get_logger().error(
                "Refusing command: raw predicted arm jump "
                f"{raw_arm_max:.6f} rad exceeds limit "
                f"{self.max_raw_jump_rad:.6f} rad"
            )
            self.finish(9)
            return

        predicted_arm_oor = (
            (first_action[MODEL_ARM_INDICES]
             < self.action_min[MODEL_ARM_INDICES])
            | (first_action[MODEL_ARM_INDICES]
               > self.action_max[MODEL_ARM_INDICES])
        )
        if np.any(predicted_arm_oor):
            bad_model_dims = MODEL_ARM_INDICES[
                np.flatnonzero(predicted_arm_oor)
            ].tolist()
            self.get_logger().error(
                "Refusing command: predicted arm action outside "
                f"training range at model dimensions {bad_model_dims}"
            )
            self.finish(10)
            return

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
        # Grippers remain exactly current.
        target_state[6] = current_state[6]
        target_state[13] = current_state[13]

        target_arm_oor = (
            (target_state[MODEL_ARM_INDICES]
             < self.action_min[MODEL_ARM_INDICES])
            | (target_state[MODEL_ARM_INDICES]
               > self.action_max[MODEL_ARM_INDICES])
        )
        if np.any(target_arm_oor):
            self.get_logger().error(
                "Refusing command: clamped target outside training range"
            )
            self.finish(11)
            return

        right_delta = clipped_arm_delta[:6]
        left_delta = clipped_arm_delta[6:]

        print("\n" + "=" * 92)
        print("MANIFLOW GUARDED ONE-STEP REPORT")
        print("=" * 92)
        print("Mode:", "SEND ENABLED" if self.send_enabled else "DRY RUN")
        print("RMW:", os.environ["RMW_IMPLEMENTATION"])
        print("System state:", system_state)
        print(f"Synchronization max offset: {max_sync_ns / 1e6:.2f} ms")
        print(f"Inference time: {inference_s:.4f} s")
        print(f"Raw maximum arm jump: {raw_arm_max:.6f} rad")
        print(f"Per-joint clamp: +/-{self.max_step_rad:.6f} rad")
        print(
            "Executed maximum arm change: "
            f"{float(np.max(np.abs(clipped_arm_delta))):.6f} rad"
        )
        print("Grippers preserved exactly: YES")
        print()
        print(
            f"{'joint':<28} {'raw delta(rad)':>15} "
            f"{'sent delta(rad)':>16} {'sent delta(deg)':>16}"
        )
        print("-" * 92)
        for name, raw, sent in zip(
            DISPLAY_ARM_NAMES,
            raw_arm_delta,
            clipped_arm_delta,
        ):
            print(
                f"{name:<28} {float(raw):>15.7f} "
                f"{float(sent):>16.7f} "
                f"{math.degrees(float(sent)):>16.4f}"
            )
        print("=" * 92)

        if not self.send_enabled:
            print("DRY RUN COMPLETE: no robot command was sent.")
            self.finish(0)
            return

        # Final mapping into bimanual_teleop command order:
        # left arm + left gripper, then right arm + right gripper.
        command_names = LEFT_COMMAND_NAMES + RIGHT_COMMAND_NAMES
        command_positions = (
            target_state[7:13].tolist()
            + [float(current_state[13])]
            + target_state[0:6].tolist()
            + [float(current_state[6])]
        )

        if not self.action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("Action server unavailable")
            self.finish(12)
            return

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = command_names
        point = JointTrajectoryPoint()
        point.positions = command_positions
        point.time_from_start.sec = 3
        point.time_from_start.nanosec = 0
        goal.trajectory.points = [point]

        print("\nSending ONE clamped arm-only ManiFlow step...")
        print("Expected: a very small arm adjustment; no gripper motion.")
        self.goal_start_wall = time.monotonic()

        future = self.action_client.send_goal_async(goal)
        future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        try:
            handle = future.result()
        except Exception as exc:
            self.get_logger().error(f"Goal request failed: {exc}")
            self.finish(13)
            return

        if not handle.accepted:
            print("Goal was REJECTED. No step was executed.")
            self.finish(14)
            return

        print("Goal was ACCEPTED.")
        result_future = handle.get_result_async()
        result_future.add_done_callback(self.result_callback)

    def result_callback(self, future):
        try:
            wrapped = future.result()
            result = wrapped.result
            status = wrapped.status
        except Exception as exc:
            self.get_logger().error(f"Result retrieval failed: {exc}")
            self.finish(15)
            return

        print("\nAction finished.")
        print("Action status:", status)
        print("Controller error_code:", result.error_code)
        print(
            "Controller error_string:",
            result.error_string or "<empty>",
        )

        if (
            status == 4
            and result.error_code
            == FollowJointTrajectory.Result.SUCCESSFUL
        ):
            print("GUARDED ONE-STEP TEST PASSED.")
            self.finish(0)
        else:
            print("GUARDED ONE-STEP TEST DID NOT PASS.")
            self.finish(16)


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
        "--max-step-rad",
        type=float,
        default=0.005,
        help="Maximum sent change for each arm joint. Default 0.005 rad.",
    )
    parser.add_argument(
        "--max-raw-jump-rad",
        type=float,
        default=0.05,
        help="Refuse if raw predicted arm jump exceeds this. Default 0.05 rad.",
    )
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--confirm", default="")
    args = parser.parse_args()

    if args.send and args.confirm != "SEND_GUARDED_STEP":
        parser.error(
            "To send, use --send --confirm SEND_GUARDED_STEP"
        )
    if args.max_step_rad <= 0 or args.max_step_rad > 0.01:
        parser.error("--max-step-rad must be >0 and <=0.01")
    if args.max_raw_jump_rad <= 0:
        parser.error("--max-raw-jump-rad must be positive")
    return args


def main():
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    if not args.zarr.exists():
        raise FileNotFoundError(args.zarr)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 76)
    print("MANIFLOW GUARDED ONE-STEP")
    print("Default behavior is DRY RUN: no command is sent.")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Maximum per-joint sent step:", args.max_step_rad, "rad")
    print("Grippers enabled: NO")
    print("=" * 76)

    workspace, policy = load_policy(args.checkpoint, device)

    rclpy.init()
    node = GuardedOneStepNode(
        policy=policy,
        device=device,
        zarr_path=args.zarr,
        max_step_rad=args.max_step_rad,
        max_raw_jump_rad=args.max_raw_jump_rad,
        send_enabled=args.send,
    )

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        while rclpy.ok() and not node.done:
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        print("\nCancelled by user.")
        node.exit_code = 130
    finally:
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
