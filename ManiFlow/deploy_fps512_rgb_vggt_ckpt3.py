#!/usr/bin/env python3
"""
Guarded continuous deployment for checkpoint #3:
FPS512 RGB point-cloud ManiFlow + online VGGT-Omega scene tokens.

DEFAULT MODE: DRY RUN. No command is sent unless BOTH are supplied:
    --send --confirm SEND_FULL_MANIFLOW_14D

Deployment observation path:
- live synchronized ZED RGB/depth and 14-D robot/gripper state;
- 4096 XYZRGB points per observation; ManiFlow performs FPS to 512;
- two consecutive policy observations;
- an 8-frame causal RGB window ending at each observation;
- frozen VGGT-Omega produces 16 x 2048 scene/register tokens;
- checkpoint #3 receives point_cloud, agent_pos, and vggt_scene_tokens;
- policy outputs absolute 14-D joint/gripper targets;
- existing range, step, home, synchronization, and command-conflict guards remain.

This is the naive deployment-v1 path: VGGT-Omega runs for every policy query.
TFPNet/fast-slow acceleration is intentionally not included yet.
"""

import os

# These must be set before importing rclpy.
os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
os.environ["ROS_DOMAIN_ID"] = "3"

import argparse
import importlib
import importlib.util
import inspect
import json
import math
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
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint


# ---------------------------------------------------------------------------
# ROS interfaces
# ---------------------------------------------------------------------------

RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"
CAMERA_INFO_TOPIC = "/zed/zed_node/depth/camera_info"

R1_TOPIC = "/robot1/joint_states"       # GUI Right Arm, 192.168.1.10
R2_TOPIC = "/robot2/joint_states"       # GUI Left Arm,  192.168.1.20
G1_TOPIC = "/gripper1/joint_states"     # GUI Right gripper
G2_TOPIC = "/gripper2/joint_states"     # GUI Left gripper
STATUS_TOPIC = "/bimanual_teleop/status"

ACTION_NAME = "/bimanual_teleop/follow_joint_trajectory"

# Competing command paths that must have zero publishers.
JOINT_TRAJECTORY_TOPIC = "/bimanual_teleop/joint_trajectory"
TARGET_JOINT_STATE_TOPIC = "/bimanual_teleop/target_joint_state"


# ---------------------------------------------------------------------------
# Files and model format
# ---------------------------------------------------------------------------

CHECKPOINT_DEFAULT = None

ZARR_DEFAULT = Path(
    "/home/cartin/workspaces/ManiFlow_Policy/zarr/"
    "vanilla_action_4096_ycrop_rgb_newfolder.zarr"
)

VGGT_CHECKPOINT_DEFAULT = Path(
    "/home/cartin/workspaces/perception_exp/vggt-omega/checkpoints/"
    "VGGT-Omega-1B-512/model.pt"
)

VGGT_REPO_DEFAULT = Path(
    "/home/cartin/workspaces/perception_exp/vggt-omega"
)

VGGT_HELPERS_DEFAULT = Path(
    "/home/cartin/workspaces/VGGT_ManiFlow_Perception/project_tools/"
    "vggt_omega/extract_vggt_omega_rosbags.py"
)

NUM_POINTS = 4096
ACTION_DIM = 14
EXPECTED_ACTION_STEPS = 15
VGGT_WINDOW_SIZE = 8
VGGT_SCENE_TOKENS = 16
VGGT_TOKEN_DIM = 2048
VGGT_IMAGE_RESOLUTION = 512
VGGT_RESIZE_MODE = "max_size"
POINT_Z_MIN = 0.40
POINT_Z_MAX = 0.70
POINT_Y_MIN = -0.245
POINT_Y_MAX = 0.255

MAX_SYNC_NS = 100_000_000       # 100 ms
MAX_RECEIPT_AGE_S = 0.50
MAX_STATUS_AGE_S = 1.0
STARTUP_TIMEOUT_S = 40.0
OBSERVATION_STALL_TIMEOUT_S = 3.0


# ---------------------------------------------------------------------------
# Joint order and verified home pose
# ---------------------------------------------------------------------------

ARM_SUFFIXES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

# Model state/action order:
# 0:6   robot1 / GUI Right Arm
# 6     gripper1 / GUI Right gripper
# 7:13  robot2 / GUI Left Arm
# 13    gripper2 / GUI Left gripper
MODEL_ARM_INDICES = np.asarray(
    [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12],
    dtype=np.int64,
)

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

# Verified from the GUI and live ROS topics on 2026-07-02.
HOME_STATE = np.asarray(
    [
        # robot1 / GUI Right Arm
        -0.9578989188,
        -1.9195167027,
         2.5166903178,
        -3.4193426571,
        -2.0268357436,
         0.2502088547,
         1.0,                  # GUI Right gripper closed

        # robot2 / GUI Left Arm
        -2.1549947898,
        -1.4351957601,
        -2.4564218521,
         0.5894071299,
        -4.1042850653,
        -0.2312176863,
         0.0,                  # GUI Left gripper open
    ],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def stamp_to_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def duration_to_sec_nanosec(duration_s: float) -> tuple[int, int]:
    seconds = int(duration_s)
    nanoseconds = int(round((duration_s - seconds) * 1_000_000_000))

    if nanoseconds >= 1_000_000_000:
        seconds += 1
        nanoseconds -= 1_000_000_000

    return seconds, nanoseconds


def normalize_state_name(value: Any) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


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

    return np.ascontiguousarray(
        bgra[:, :, [2, 1, 0]]
    )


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


def extract_arm(
    msg: JointState,
    robot_name: str,
) -> np.ndarray:
    positions = {
        name: float(position)
        for name, position in zip(msg.name, msg.position)
    }

    values = []

    for suffix in ARM_SUFFIXES:
        full_name = f"{robot_name}_{suffix}"

        if full_name not in positions:
            raise KeyError(
                f"Joint {full_name} was not found. "
                f"Available names: {list(msg.name)}"
            )

        values.append(positions[full_name])

    result = np.asarray(values, dtype=np.float32)

    if not np.isfinite(result).all():
        raise ValueError(
            f"{robot_name} joint state contains NaN or infinity"
        )

    return result


def extract_gripper(
    msg: JointState,
    label: str,
) -> np.float32:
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
            f"{label}={float(value):.6f} is outside "
            "the expected range"
        )

    return value


def make_point_cloud(
    depth: np.ndarray,
    rgb: np.ndarray,
    camera_matrix: np.ndarray,
    rng: np.random.Generator,
    z_min: float = POINT_Z_MIN,
    z_max: float = POINT_Z_MAX,
    y_min: Optional[float] = None,
    y_max: Optional[float] = None,
) -> np.ndarray:
    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])
    cx = float(camera_matrix[0, 2])
    cy = float(camera_matrix[1, 2])

    valid = (
        np.isfinite(depth)
        & (depth >= z_min)
        & (depth <= z_max)
    )

    rows, cols = np.nonzero(valid)

    if len(rows) == 0:
        raise ValueError(
            f"No valid depth pixels between {z_min:.3f} m and {z_max:.3f} m"
        )

    z_all = depth[rows, cols].astype(np.float32, copy=False)
    y_all = (rows.astype(np.float32) - cy) * z_all / fy
    if y_min is not None:
        keep = y_all >= float(y_min)
        rows, cols, z_all, y_all = rows[keep], cols[keep], z_all[keep], y_all[keep]
    if y_max is not None:
        keep = y_all <= float(y_max)
        rows, cols, z_all, y_all = rows[keep], cols[keep], z_all[keep], y_all[keep]
    if len(rows) == 0:
        raise ValueError("No point-cloud pixels remain after the configured Y crop")

    selected = rng.choice(
        len(rows),
        size=NUM_POINTS,
        replace=len(rows) < NUM_POINTS,
    )

    v = rows[selected]
    u = cols[selected]
    z = z_all[selected]
    y = y_all[selected]
    x = (u.astype(np.float32) - cx) * z / fx

    xyz = np.stack([x, y, z], axis=1).astype(np.float32)
    colors = rgb[v, u].astype(np.float32) / 255.0

    return np.concatenate(
        [xyz, colors],
        axis=1,
    ).astype(np.float32)


def find_workspace_class():
    module = importlib.import_module(
        "maniflow.workspace.train_maniflow_robotwin_transformer_workspace"
    )
    candidates = [
        obj for obj in vars(module).values()
        if (
            inspect.isclass(obj)
            and obj.__module__ == module.__name__
            and hasattr(obj, "load_payload")
            and hasattr(obj, "create_from_checkpoint")
        )
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            "Expected one transformer ManiFlow workspace class, found "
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


def load_vggt_omega(
    repo_path: Path,
    checkpoint_path: Path,
    helpers_path: Path,
    device: torch.device,
):
    if device.type != "cuda":
        raise RuntimeError("VGGT-Omega deployment requires CUDA")
    if not repo_path.is_dir():
        raise FileNotFoundError(repo_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not helpers_path.is_file():
        raise FileNotFoundError(helpers_path)

    sys.path.insert(0, str(repo_path))
    spec = importlib.util.spec_from_file_location(
        "ckpt3_vggt_helpers", str(helpers_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import VGGT helper module: {helpers_path}")
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)

    from vggt_omega.models import VGGTOmega

    print(f"Loading VGGT-Omega checkpoint: {checkpoint_path}")
    model = VGGTOmega()
    helpers.load_checkpoint(model, checkpoint_path)
    model = model.to(device).eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    print("VGGT-Omega loaded on CUDA")
    return model, helpers.preprocess_rgb


# ---------------------------------------------------------------------------
# ROS node
# ---------------------------------------------------------------------------

class ManiFlowDeployNode(Node):
    def __init__(
        self,
        policy,
        vggt_model,
        vggt_preprocess,
        device: torch.device,
        zarr_path: Path,
        send_enabled: bool,
        duration_s: float,
        max_cycles: int,
        rate_hz: float,
        chunk_steps: int,
        point_period_s: float,
        max_step_rad: float,
        max_gripper_step: float,
        max_raw_jump_rad: float,
        home_tolerance_rad: float,
        max_state_drift_rad: float,
        report_every: int,
        point_z_min: float,
        point_z_max: float,
        point_y_min: Optional[float],
        point_y_max: Optional[float],
    ):
        super().__init__("deploy_maniflow_fps512_vggt_ckpt3")

        self.policy = policy
        self.vggt_model = vggt_model
        self.vggt_preprocess = vggt_preprocess
        self.device = device
        self.send_enabled = send_enabled
        self.duration_s = duration_s
        self.max_cycles = max_cycles
        self.rate_hz = rate_hz
        self.minimum_cycle_period_s = 1.0 / rate_hz
        self.chunk_steps = chunk_steps
        self.point_period_s = point_period_s
        self.chunk_duration_s = chunk_steps * point_period_s
        self.max_step_rad = max_step_rad
        self.max_gripper_step = max_gripper_step
        self.max_raw_jump_rad = max_raw_jump_rad
        self.home_tolerance_rad = home_tolerance_rad
        self.max_state_drift_rad = max_state_drift_rad
        self.report_every = report_every
        self.point_z_min = point_z_min
        self.point_z_max = point_z_max
        self.point_y_min = point_y_min
        self.point_y_max = point_y_max

        self.data_lock = threading.Lock()
        self.control_lock = threading.RLock()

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
        self.vggt_rgb_history = deque(maxlen=VGGT_WINDOW_SIZE)
        self.last_rgb_stamp = None
        self.last_valid_observation_wall = None
        self.rng = np.random.default_rng(0)

        self.done = False
        self.exit_code = 1
        self.error_message: Optional[str] = None

        self.startup_wall = time.monotonic()
        self.run_start_wall = None
        self.last_inference_start_wall = None

        self.home_verified = False

        self.inference_running = False
        self.inference_thread: Optional[threading.Thread] = None

        self.pending_goal = None
        self.pending_goal_metadata = None

        self.goal_in_flight = False
        self.goal_handle = None
        self.goal_start_wall = None
        self.cancel_requested = False
        self.cancel_pending_reason: Optional[str] = None

        # The action server reports motion_plan_executing while one of our
        # own trajectory goals is running. After the result callback, the
        # status topic may lag briefly before returning to an idle state.
        # This flag prevents a new inference during that expected transition.
        self.awaiting_idle_after_goal = False

        self.observation_count = 0
        self.inference_count = 0
        self.safe_prediction_count = 0
        self.rejected_prediction_count = 0
        self.goal_sent_count = 0
        self.goal_completed_count = 0
        self.goal_discarded_count = 0

        self.inference_times = []
        self.vggt_inference_times = []
        self.policy_inference_times = []
        self.inference_start_times = []
        self.sync_offsets_ms = []
        self.raw_arm_maxima = []
        self.goal_times = []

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

        self.action_client = ActionClient(
            self,
            FollowJointTrajectory,
            ACTION_NAME,
        )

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

        # Poll faster than the roughly 29-30 Hz input stream.
        self.timer = self.create_timer(
            0.02,
            self.process,
        )

    # ------------------------------------------------------------------
    # Basic state helpers
    # ------------------------------------------------------------------

    def finish(
        self,
        exit_code: int,
        error_message: Optional[str] = None,
    ):
        with self.control_lock:
            if self.done:
                return

            self.exit_code = exit_code
            self.error_message = error_message
            self.done = True

    def camera_info_callback(
        self,
        msg: CameraInfo,
    ):
        with self.data_lock:
            self.camera_matrix = np.asarray(
                msg.k,
                dtype=np.float32,
            ).reshape(3, 3)

    def store(
        self,
        key: str,
        msg,
    ):
        with self.data_lock:
            self.latest[key] = (
                msg,
                stamp_to_ns(msg.header.stamp),
                time.monotonic(),
            )

    def status_callback(
        self,
        msg: String,
    ):
        try:
            parsed = json.loads(msg.data)
        except Exception:
            parsed = {"raw": msg.data}

        with self.data_lock:
            self.status = parsed
            self.status_receipt_wall = time.monotonic()

    def current_feedback_state(self) -> np.ndarray:
        with self.data_lock:
            copied = dict(self.latest)

        if any(
            copied[key] is None
            for key in (
                "robot1",
                "robot2",
                "gripper1",
                "gripper2",
            )
        ):
            raise RuntimeError(
                "Current feedback state is incomplete"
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

        return np.concatenate(
            [
                right_arm,
                [right_gripper],
                left_arm,
                [left_gripper],
            ]
        ).astype(np.float32)

    def limits_reached(self) -> bool:
        if self.run_start_wall is None:
            return False

        duration_reached = (
            time.monotonic() - self.run_start_wall
            >= self.duration_s
        )

        cycle_limit_reached = (
            self.max_cycles > 0
            and self.inference_count >= self.max_cycles
        )

        return duration_reached or cycle_limit_reached

    def control_idle(self) -> bool:
        with self.control_lock:
            return (
                not self.inference_running
                and self.pending_goal is None
                and not self.goal_in_flight
            )

    # ------------------------------------------------------------------
    # Main ROS timer
    # ------------------------------------------------------------------

    def process(self):
        if self.done:
            return

        now = time.monotonic()

        self.monitor_active_goal(now)

        if self.done:
            return

        self.dispatch_pending_goal()

        if self.done:
            return

        # Once duration/cycle limit is reached, stop only after all work
        # and the last accepted goal have finished.
        if self.limits_reached():
            if self.control_idle():
                self.finish(0)
            return

        if self.run_start_wall is None:
            if (
                now - self.startup_wall
                > STARTUP_TIMEOUT_S
            ):
                self.finish(
                    2,
                    "Timed out waiting for the first two "
                    "fresh synchronized observations.",
                )
                return

        elif (
            self.last_valid_observation_wall is not None
            and (
                now - self.last_valid_observation_wall
                > OBSERVATION_STALL_TIMEOUT_S
            )
        ):
            if self.send_enabled:
                self.request_cancel_active_goal(
                    "Live observation pipeline stalled"
                )

            self.finish(
                3,
                "The live observation pipeline stalled for "
                f"more than {OBSERVATION_STALL_TIMEOUT_S:.1f} s.",
            )
            return

        observation_added = self.collect_latest_observation(
            now
        )

        if self.done:
            return

        # We schedule inference only after processing a genuinely new RGB
        # observation. This prevents repeatedly inferring on the same pair.
        if not observation_added:
            return

        if len(self.history) < 2:
            return

        with self.control_lock:
            # Re-check the inference limit while reserving the worker.
            # This prevents an extra cycle under MultiThreadedExecutor.
            if (
                self.max_cycles > 0
                and self.inference_count >= self.max_cycles
            ):
                return

            if (
                self.inference_running
                or self.pending_goal is not None
                or self.goal_in_flight
                or self.awaiting_idle_after_goal
            ):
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

            vggt_windows = torch.stack(
                [item[5] for item in self.history],
                dim=0,
            )

            max_sync_ns = int(
                self.history[-1][3]
            )

            system_state = str(
                self.history[-1][4]
            )

            self.inference_running = True
            self.last_inference_start_wall = now

            if self.run_start_wall is None:
                self.run_start_wall = now

            self.inference_thread = threading.Thread(
                target=self.run_inference_worker,
                args=(
                    point_cloud_np,
                    agent_pos_np,
                    vggt_windows,
                    max_sync_ns,
                    system_state,
                    now,
                ),
                daemon=True,
            )

            self.inference_thread.start()

    # ------------------------------------------------------------------
    # Observation collection and safety gates
    # ------------------------------------------------------------------

    def collect_latest_observation(
        self,
        now: float,
    ) -> bool:
        with self.data_lock:
            if self.camera_matrix is None:
                return False

            if any(
                item is None
                for item in self.latest.values()
            ):
                return False

            if (
                self.status is None
                or self.status_receipt_wall is None
            ):
                return False

            copied = dict(self.latest)
            camera_matrix = self.camera_matrix.copy()
            status = dict(self.status)
            status_age_s = (
                now - self.status_receipt_wall
            )

        if status_age_s > MAX_STATUS_AGE_S:
            return False

        rgb_msg, rgb_stamp, _ = copied["rgb"]

        if rgb_stamp == self.last_rgb_stamp:
            return False

        receipt_ages_s = {
            key: now - copied[key][2]
            for key in copied
        }

        if any(
            age_s > MAX_RECEIPT_AGE_S
            for age_s in receipt_ages_s.values()
        ):
            return False

        sync_offsets_ns = {
            key: abs(
                rgb_stamp - copied[key][1]
            )
            for key in (
                "depth",
                "robot1",
                "robot2",
                "gripper1",
                "gripper2",
            )
        }

        max_sync_ns = max(
            sync_offsets_ns.values()
        )

        if max_sync_ns > MAX_SYNC_NS:
            return False

        system_state = normalize_state_name(
            status.get("system_state", "")
        )

        idle_states = {
            "teleop_passive",
            "motion_plan_idle",
            "idle",
        }

        with self.control_lock:
            own_goal_active = self.goal_in_flight
            awaiting_idle = self.awaiting_idle_after_goal
            cancellation_active = (
                self.cancel_requested
                or self.cancel_pending_reason is not None
            )

        if system_state in idle_states:
            if awaiting_idle:
                with self.control_lock:
                    self.awaiting_idle_after_goal = False

                print(
                    "Controller returned to an idle state; "
                    "replanning may continue.",
                    flush=True,
                )

        elif (
            system_state == "motion_plan_executing"
            and (own_goal_active or awaiting_idle)
        ):
            # Expected while our own FollowJointTrajectory goal is active,
            # and briefly afterward while the status topic catches up.
            pass

        elif (
            system_state == "motion_plan_stopping"
            and own_goal_active
            and cancellation_active
        ):
            # Expected only while cancelling one of our own goals.
            pass

        else:
            if self.send_enabled and own_goal_active:
                self.request_cancel_active_goal(
                    "Unexpected controller state"
                )

            self.finish(
                4,
                "Refusing operation because system_state="
                f"{status.get('system_state')!r}. "
                "Idle states are "
                f"{sorted(idle_states)}; "
                "motion_plan_executing is allowed only while "
                "this script owns an active or just-completed goal.",
            )
            return False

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
            if self.send_enabled:
                self.request_cancel_active_goal(
                    "Another command source appeared"
                )

            self.finish(
                5,
                "Another command-topic publisher exists: "
                f"joint_trajectory="
                f"{joint_trajectory_publishers}, "
                f"target_joint_state="
                f"{target_state_publishers}",
            )
            return False

        try:
            rgb = decode_rgb(rgb_msg)

            depth = decode_depth(
                copied["depth"][0]
            )

            point_cloud = make_point_cloud(
                depth,
                rgb,
                camera_matrix,
                self.rng,
                z_min=self.point_z_min,
                z_max=self.point_z_max,
                y_min=self.point_y_min,
                y_max=self.point_y_max,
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

            vggt_frame = self.vggt_preprocess(
                rgb,
                mode=VGGT_RESIZE_MODE,
                image_resolution=VGGT_IMAGE_RESOLUTION,
            )
            self.vggt_rgb_history.append(vggt_frame)
            frames = list(self.vggt_rgb_history)
            if len(frames) < VGGT_WINDOW_SIZE:
                frames = [frames[0]] * (VGGT_WINDOW_SIZE - len(frames)) + frames
            vggt_window = torch.stack(frames[-VGGT_WINDOW_SIZE:], dim=0)

        except Exception as exc:
            self.finish(
                6,
                "Preprocessing failed: "
                f"{type(exc).__name__}: {exc}",
            )
            return False

        if (
            self.send_enabled
            and not self.home_verified
        ):
            arm_home_error = float(
                np.max(
                    np.abs(
                        state[MODEL_ARM_INDICES]
                        - HOME_STATE[MODEL_ARM_INDICES]
                    )
                )
            )

            right_gripper_error = abs(
                float(state[6] - HOME_STATE[6])
            )

            left_gripper_error = abs(
                float(state[13] - HOME_STATE[13])
            )

            if (
                arm_home_error
                > self.home_tolerance_rad
                or right_gripper_error > 0.20
                or left_gripper_error > 0.05
            ):
                self.finish(
                    7,
                    "SEND refused: robot is not sufficiently "
                    "close to the verified home state. "
                    f"Maximum arm error="
                    f"{arm_home_error:.6f} rad, "
                    f"right gripper error="
                    f"{right_gripper_error:.6f}, "
                    f"left gripper error="
                    f"{left_gripper_error:.6f}.",
                )
                return False

            print(
                "HOME CHECK PASSED: "
                f"maximum arm error="
                f"{arm_home_error:.6f} rad",
                flush=True,
            )

            self.home_verified = True

        self.last_rgb_stamp = rgb_stamp
        self.last_valid_observation_wall = now

        self.history.append(
            (
                point_cloud,
                state,
                rgb_stamp,
                max_sync_ns,
                system_state,
                vggt_window,
            )
        )

        self.observation_count += 1
        return True

    # ------------------------------------------------------------------
    # Inference and target construction
    # ------------------------------------------------------------------

    def run_inference_worker(
        self,
        point_cloud_np: np.ndarray,
        agent_pos_np: np.ndarray,
        vggt_windows: torch.Tensor,
        max_sync_ns: int,
        system_state: str,
        inference_start_wall: float,
    ):
        try:
            current_state = (
                agent_pos_np[0, -1].copy()
            )

            current_out_of_distribution = (
                (current_state < self.state_min)
                | (current_state > self.state_max)
            )

            if np.any(
                current_out_of_distribution
            ):
                bad_dimensions = np.flatnonzero(
                    current_out_of_distribution
                ).tolist()

                self.reject_or_finish(
                    "Current state is outside the training "
                    "range at dimensions "
                    f"{bad_dimensions}",
                    exit_code=8,
                )
                return

            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            torch.cuda.synchronize()

            inference_start = time.perf_counter()
            vggt_start = time.perf_counter()
            with torch.inference_mode():
                predictions = self.vggt_model(
                    vggt_windows.to(self.device, non_blocking=True)
                )
                tokens = predictions["camera_and_register_tokens"]
                if tokens.ndim != 4 or tuple(tokens.shape[1:3]) != (
                    VGGT_WINDOW_SIZE,
                    VGGT_SCENE_TOKENS + 1,
                ):
                    raise RuntimeError(
                        f"Unexpected VGGT token shape: {tuple(tokens.shape)}"
                    )
                scene_tokens = tokens[:, -1, 1:]
                if tuple(scene_tokens.shape) != (2, VGGT_SCENE_TOKENS, VGGT_TOKEN_DIM):
                    raise RuntimeError(
                        f"Unexpected scene-token shape: {tuple(scene_tokens.shape)}"
                    )
                vggt_scene_tokens = scene_tokens.unsqueeze(0)

                # Deployment-readiness audit: these are the live VGGT-Omega
                # tokens that will be supplied to checkpoint #3.
                expected_vggt_shape = (
                    1,
                    2,
                    VGGT_SCENE_TOKENS,
                    VGGT_TOKEN_DIM,
                )

                if tuple(vggt_scene_tokens.shape) != expected_vggt_shape:
                    raise RuntimeError(
                        "Live VGGT token shape mismatch: "
                        f"{tuple(vggt_scene_tokens.shape)}; "
                        f"expected {expected_vggt_shape}"
                    )

                if not torch.isfinite(vggt_scene_tokens).all():
                    raise RuntimeError(
                        "Live VGGT tokens contain NaN or infinity"
                    )

                vggt_token_std = float(
                    vggt_scene_tokens.float().std().item()
                )

                vggt_observation_delta = float(
                    (
                        vggt_scene_tokens[:, 1]
                        - vggt_scene_tokens[:, 0]
                    )
                    .float()
                    .abs()
                    .mean()
                    .item()
                )

                if vggt_token_std <= 1e-6:
                    raise RuntimeError(
                        "Live VGGT tokens are effectively constant"
                    )

                print(
                    "LIVE VGGT TOKEN AUDIT PASSED: "
                    f"shape={tuple(vggt_scene_tokens.shape)}, "
                    f"dtype={vggt_scene_tokens.dtype}, "
                    f"std={vggt_token_std:.6f}, "
                    f"two-observation delta="
                    f"{vggt_observation_delta:.6f}",
                    flush=True,
                )

            torch.cuda.synchronize()
            vggt_inference_s = time.perf_counter() - vggt_start

            observation = {
                "point_cloud": torch.from_numpy(point_cloud_np).to(self.device),
                "agent_pos": torch.from_numpy(agent_pos_np).to(self.device),
                "vggt_scene_tokens": vggt_scene_tokens,
            }

            policy_start = time.perf_counter()
            with torch.inference_mode():
                result = self.policy.predict_action(observation)
            torch.cuda.synchronize()
            policy_inference_s = time.perf_counter() - policy_start
            inference_s = time.perf_counter() - inference_start

            prediction = (
                result["action"][0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            expected_shape = (EXPECTED_ACTION_STEPS, ACTION_DIM)

            if prediction.ndim != 2 or prediction.shape[1] != ACTION_DIM or prediction.shape[0] < self.chunk_steps:
                self.reject_or_finish(
                    "Unexpected result['action'] shape: "
                    f"{prediction.shape}; "
                    f"expected at least ({self.chunk_steps}, {ACTION_DIM}); "
                    f"configured training horizon is {expected_shape}",
                    exit_code=9,
                )
                return

            if not np.isfinite(
                prediction
            ).all():
                self.reject_or_finish(
                    "Prediction contains NaN or infinity.",
                    exit_code=10,
                )
                return

            raw_chunk = prediction[: self.chunk_steps].copy()
            safe_chunk = np.empty_like(raw_chunk)

            rejection_reasons = []
            raw_arm_step_maxima = []
            safe_arm_step_maxima = []
            right_gripper_raw = []
            left_gripper_raw = []
            right_gripper_safe = []
            left_gripper_safe = []

            raw_previous = current_state.copy()
            safe_previous = current_state.copy()

            for point_index, model_target in enumerate(raw_chunk):
                # Checkpoint #3 predicts absolute joint/gripper targets.
                raw_step = model_target - raw_previous
                raw_arm_step = raw_step[MODEL_ARM_INDICES]
                raw_arm_step_max = float(np.max(np.abs(raw_arm_step)))
                raw_arm_step_maxima.append(raw_arm_step_max)

                if raw_arm_step_max > self.max_raw_jump_rad:
                    rejection_reasons.append(
                        f"point {point_index + 1}: raw arm step "
                        f"{raw_arm_step_max:.6f} rad exceeds "
                        f"{self.max_raw_jump_rad:.6f} rad"
                    )

                predicted_arm_out_of_range = (
                    (model_target[MODEL_ARM_INDICES] < self.action_min[MODEL_ARM_INDICES])
                    | (model_target[MODEL_ARM_INDICES] > self.action_max[MODEL_ARM_INDICES])
                )
                if np.any(predicted_arm_out_of_range):
                    bad_dimensions = MODEL_ARM_INDICES[
                        np.flatnonzero(predicted_arm_out_of_range)
                    ].tolist()
                    rejection_reasons.append(
                        f"point {point_index + 1}: predicted arm action outside "
                        f"training range at dimensions {bad_dimensions}"
                    )

                model_right = float(model_target[6])
                model_left = float(model_target[13])
                right_gripper_raw.append(model_right)
                left_gripper_raw.append(model_left)

                if not (-0.05 <= model_right <= 1.05):
                    rejection_reasons.append(
                        f"point {point_index + 1}: GUI Right gripper prediction "
                        f"{model_right:.6f} is outside [-0.05, 1.05]"
                    )
                if not (-0.05 <= model_left <= 1.05):
                    rejection_reasons.append(
                        f"point {point_index + 1}: GUI Left gripper prediction "
                        f"{model_left:.6f} is outside [-0.05, 1.05]"
                    )

                proposed_right_gripper = float(np.clip(model_right, 0.0, 1.0))
                proposed_left_gripper = float(np.clip(model_left, 0.0, 1.0))

                # The GUI Right gripper is the holding gripper. It stayed at 1.0
                # throughout 99/100 demonstrations and had no within-episode
                # transitions. Reject rather than execute an inferred opening.
                if proposed_right_gripper < 0.50:
                    rejection_reasons.append(
                        f"point {point_index + 1}: GUI Right gripper target "
                        f"{proposed_right_gripper:.6f} would open the demonstrated holding gripper"
                    )

                safe_target = safe_previous.copy()
                requested_arm_step = (
                    model_target[MODEL_ARM_INDICES]
                    - safe_previous[MODEL_ARM_INDICES]
                )
                safe_arm_step = np.clip(
                    requested_arm_step,
                    -self.max_step_rad,
                    self.max_step_rad,
                )
                safe_target[MODEL_ARM_INDICES] = (
                    safe_previous[MODEL_ARM_INDICES] + safe_arm_step
                )
                safe_arm_step_maxima.append(
                    float(np.max(np.abs(safe_arm_step)))
                )

                # The checkpoint still chooses both gripper targets. We only
                # clip them to [0, 1] and rate-limit adjacent trajectory points.
                requested_right = proposed_right_gripper
                requested_left = proposed_left_gripper
                safe_target[6] = safe_previous[6] + float(
                    np.clip(
                        requested_right - float(safe_previous[6]),
                        -self.max_gripper_step,
                        self.max_gripper_step,
                    )
                )
                safe_target[13] = safe_previous[13] + float(
                    np.clip(
                        requested_left - float(safe_previous[13]),
                        -self.max_gripper_step,
                        self.max_gripper_step,
                    )
                )
                safe_target[6] = float(np.clip(safe_target[6], 0.0, 1.0))
                safe_target[13] = float(np.clip(safe_target[13], 0.0, 1.0))

                target_arm_out_of_range = (
                    (safe_target[MODEL_ARM_INDICES] < self.state_min[MODEL_ARM_INDICES])
                    | (safe_target[MODEL_ARM_INDICES] > self.state_max[MODEL_ARM_INDICES])
                )
                if np.any(target_arm_out_of_range):
                    rejection_reasons.append(
                        f"point {point_index + 1}: safety-limited arm target is "
                        "outside the training range"
                    )

                safe_chunk[point_index] = safe_target
                right_gripper_safe.append(float(safe_target[6]))
                left_gripper_safe.append(float(safe_target[13]))
                raw_previous = model_target.copy()
                safe_previous = safe_target

            # Avoid duplicate messages if more than one point triggers the same issue.
            rejection_reasons = list(dict.fromkeys(rejection_reasons))
            raw_arm_max = max(raw_arm_step_maxima, default=0.0)
            clipped_arm_max = max(safe_arm_step_maxima, default=0.0)
            with self.control_lock:
                self.inference_count += 1
                cycle = self.inference_count

                self.inference_times.append(inference_s)
                self.vggt_inference_times.append(vggt_inference_s)
                self.policy_inference_times.append(policy_inference_s)

                self.inference_start_times.append(
                    inference_start_wall
                )

                self.sync_offsets_ms.append(
                    max_sync_ns / 1e6
                )

                self.raw_arm_maxima.append(
                    raw_arm_max
                )

                if rejection_reasons:
                    self.rejected_prediction_count += 1
                else:
                    self.safe_prediction_count += 1

            self.print_chunk_report(
                cycle=cycle,
                inference_s=inference_s,
                max_sync_ns=max_sync_ns,
                system_state=system_state,
                current_state=current_state,
                raw_chunk=raw_chunk,
                safe_chunk=safe_chunk,
                raw_arm_step_maxima=raw_arm_step_maxima,
                safe_arm_step_maxima=safe_arm_step_maxima,
                right_gripper_raw=right_gripper_raw,
                left_gripper_raw=left_gripper_raw,
                right_gripper_safe=right_gripper_safe,
                left_gripper_safe=left_gripper_safe,
                rejection_reasons=rejection_reasons,
            )

            if rejection_reasons:
                if self.send_enabled:
                    self.finish(
                        11,
                        "SEND stopped on rejected prediction: "
                        + "; ".join(
                            rejection_reasons
                        ),
                    )
                return

            if not self.send_enabled:
                return

            goal, metadata = self.build_goal(
                target_chunk=safe_chunk,
                source_state=current_state,
                cycle=cycle,
                inference_s=inference_s,
            )

            with self.control_lock:
                if (
                    self.pending_goal is not None
                    or self.goal_in_flight
                ):
                    self.finish(
                        12,
                        "Internal safety error: attempted to "
                        "queue a second goal.",
                    )
                    return

                self.pending_goal = goal
                self.pending_goal_metadata = metadata

        except Exception as exc:
            self.finish(
                13,
                "Inference worker failed: "
                f"{type(exc).__name__}: {exc}",
            )

        finally:
            with self.control_lock:
                self.inference_running = False

    def reject_or_finish(
        self,
        message: str,
        exit_code: int,
    ):
        with self.control_lock:
            self.inference_count += 1
            self.rejected_prediction_count += 1

        if self.send_enabled:
            self.finish(
                exit_code,
                message,
            )
        else:
            print(
                f"DRY-RUN REJECTION: {message}",
                flush=True,
            )

    def print_chunk_report(
        self,
        cycle: int,
        inference_s: float,
        max_sync_ns: int,
        system_state: str,
        current_state: np.ndarray,
        raw_chunk: np.ndarray,
        safe_chunk: np.ndarray,
        raw_arm_step_maxima: list[float],
        safe_arm_step_maxima: list[float],
        right_gripper_raw: list[float],
        left_gripper_raw: list[float],
        right_gripper_safe: list[float],
        left_gripper_safe: list[float],
        rejection_reasons: list[str],
    ):
        safety_text = (
            "SAFE"
            if not rejection_reasons
            else "REJECT: " + "; ".join(rejection_reasons)
        )
        raw_max = max(raw_arm_step_maxima, default=0.0)
        safe_max = max(safe_arm_step_maxima, default=0.0)

        print(
            f"[{cycle:03d}] inference={inference_s:.4f}s  "
            f"sync={max_sync_ns / 1e6:.2f}ms  "
            f"chunk={len(raw_chunk)}x{self.point_period_s:.3f}s  "
            f"raw_step_max={raw_max:.6f}rad  "
            f"safe_step_max={safe_max:.6f}rad  "
            f"state={system_state}  {safety_text}",
            flush=True,
        )

        if cycle == 1 or cycle % self.report_every == 0:
            print(
                f"{'pt':>3} {'time(s)':>8} {'raw arm max':>13} "
                f"{'safe arm max':>14} {'R grip raw':>11} "
                f"{'R grip cmd':>11} {'L grip raw':>11} {'L grip cmd':>11}"
            )
            print("-" * 104)
            for index in range(len(raw_chunk)):
                print(
                    f"{index + 1:>3d} "
                    f"{(index + 1) * self.point_period_s:>8.3f} "
                    f"{raw_arm_step_maxima[index]:>13.6f} "
                    f"{safe_arm_step_maxima[index]:>14.6f} "
                    f"{right_gripper_raw[index]:>11.6f} "
                    f"{right_gripper_safe[index]:>11.6f} "
                    f"{left_gripper_raw[index]:>11.6f} "
                    f"{left_gripper_safe[index]:>11.6f}"
                )
            print("-" * 104)
            print(
                "Current grippers: "
                f"GUI Right={float(current_state[6]):.6f}, "
                f"GUI Left={float(current_state[13]):.6f}"
            )
            print(
                "Chunk-end grippers: "
                f"GUI Right={float(safe_chunk[-1, 6]):.6f}, "
                f"GUI Left={float(safe_chunk[-1, 13]):.6f}"
            )
            print("-" * 104, flush=True)

    # ------------------------------------------------------------------
    # Goal construction, dispatch, result, cancellation
    # ------------------------------------------------------------------

    def build_goal(
        self,
        target_chunk: np.ndarray,
        source_state: np.ndarray,
        cycle: int,
        inference_s: float,
    ):
        # Command parser order:
        # GUI Left arm + left gripper, then GUI Right arm + right gripper.
        command_names = LEFT_COMMAND_NAMES + RIGHT_COMMAND_NAMES

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = command_names

        for point_index, target_state in enumerate(target_chunk):
            command_positions = (
                target_state[7:13].tolist()
                + [float(target_state[13])]
                + target_state[0:6].tolist()
                + [float(target_state[6])]
            )

            point = JointTrajectoryPoint()
            point.positions = command_positions
            seconds, nanoseconds = duration_to_sec_nanosec(
                (point_index + 1) * self.point_period_s
            )
            point.time_from_start.sec = seconds
            point.time_from_start.nanosec = nanoseconds
            goal.trajectory.points.append(point)

        metadata = {
            "cycle": cycle,
            "source_state": source_state.copy(),
            "created_wall": time.monotonic(),
            "inference_s": inference_s,
            "chunk_steps": len(target_chunk),
            "chunk_duration_s": len(target_chunk) * self.point_period_s,
            "left_gripper_end": float(target_chunk[-1, 13]),
            "right_gripper_end": float(target_chunk[-1, 6]),
        }

        return goal, metadata

    def dispatch_pending_goal(self):
        if not self.send_enabled:
            return

        with self.control_lock:
            if (
                self.pending_goal is None
                or self.goal_in_flight
                or self.done
            ):
                return

            goal = self.pending_goal
            metadata = self.pending_goal_metadata

            self.pending_goal = None
            self.pending_goal_metadata = None

        if not self.action_client.server_is_ready():
            if not self.action_client.wait_for_server(
                timeout_sec=5.0
            ):
                self.finish(
                    14,
                    "Action server unavailable: "
                    f"{ACTION_NAME}",
                )
                return

        try:
            latest_state = (
                self.current_feedback_state()
            )

            source_state = metadata[
                "source_state"
            ]

            arm_drift = float(
                np.max(
                    np.abs(
                        latest_state[
                            MODEL_ARM_INDICES
                        ]
                        - source_state[
                            MODEL_ARM_INDICES
                        ]
                    )
                )
            )

            goal_age_s = (
                time.monotonic()
                - metadata["created_wall"]
            )

        except Exception as exc:
            self.finish(
                15,
                "Could not validate feedback before "
                f"goal dispatch: {exc}",
            )
            return

        if (
            arm_drift
            > self.max_state_drift_rad
        ):
            self.goal_discarded_count += 1

            print(
                "Discarding stale target before send: "
                f"feedback drift={arm_drift:.6f} rad "
                f"> {self.max_state_drift_rad:.6f} rad",
                flush=True,
            )
            return

        if goal_age_s > MAX_RECEIPT_AGE_S:
            self.goal_discarded_count += 1

            print(
                "Discarding stale target before send: "
                f"goal age={goal_age_s:.3f} s",
                flush=True,
            )
            return

        print(
            f"Sending cycle {metadata['cycle']} as a "
            f"{metadata['chunk_steps']}-point, "
            f"{metadata['chunk_duration_s']:.3f} s full 14-D trajectory "
            f"(GUI Left gripper end={metadata['left_gripper_end']:.3f})...",
            flush=True,
        )

        with self.control_lock:
            self.goal_in_flight = True
            self.goal_start_wall = time.monotonic()
            self.goal_sent_count += 1
            self.cancel_requested = False
            self.cancel_pending_reason = None

        future = self.action_client.send_goal_async(
            goal
        )

        future.add_done_callback(
            self.goal_response_callback
        )

    def goal_response_callback(
        self,
        future,
    ):
        try:
            handle = future.result()
        except Exception as exc:
            self.finish(
                16,
                f"Goal request failed: {exc}",
            )
            return

        if not handle.accepted:
            with self.control_lock:
                self.goal_in_flight = False
                self.goal_start_wall = None

            self.finish(
                17,
                "Goal was rejected by the action server.",
            )
            return

        with self.control_lock:
            self.goal_handle = handle
            pending_cancel_reason = self.cancel_pending_reason
            self.cancel_pending_reason = None

        if pending_cancel_reason is not None:
            self.request_cancel_active_goal(
                pending_cancel_reason
            )

        result_future = (
            handle.get_result_async()
        )

        result_future.add_done_callback(
            self.goal_result_callback
        )

    def goal_result_callback(
        self,
        future,
    ):
        goal_end_wall = time.monotonic()

        try:
            wrapped = future.result()
            result = wrapped.result
            status = wrapped.status
        except Exception as exc:
            self.finish(
                18,
                f"Result retrieval failed: {exc}",
            )
            return

        with self.control_lock:
            if self.goal_start_wall is not None:
                self.goal_times.append(
                    goal_end_wall
                    - self.goal_start_wall
                )

            self.goal_in_flight = False
            self.goal_handle = None
            self.goal_start_wall = None
            self.cancel_requested = False
            self.cancel_pending_reason = None
            self.awaiting_idle_after_goal = True

        if (
            status == 4
            and result.error_code
            == FollowJointTrajectory.Result.SUCCESSFUL
        ):
            self.goal_completed_count += 1

            print(
                "Goal completed successfully. "
                f"completed={self.goal_completed_count}",
                flush=True,
            )
            return

        self.finish(
            19,
            "Trajectory goal failed: "
            f"status={status}, "
            f"error_code={result.error_code}, "
            f"error_string="
            f"{result.error_string or '<empty>'}",
        )

    def monitor_active_goal(
        self,
        now: float,
    ):
        with self.control_lock:
            in_flight = self.goal_in_flight
            goal_start_wall = self.goal_start_wall

        if (
            not in_flight
            or goal_start_wall is None
        ):
            return

        timeout_s = (
            self.chunk_duration_s + 20.0
        )

        if (
            now - goal_start_wall
            > timeout_s
        ):
            self.request_cancel_active_goal(
                "Trajectory result timeout"
            )

            self.finish(
                20,
                "Timed out waiting for trajectory result "
                f"after {timeout_s:.3f} s.",
            )

    def request_cancel_active_goal(
        self,
        reason: str,
    ):
        with self.control_lock:
            if not self.goal_in_flight:
                return

            handle = self.goal_handle

            # The send request may be in flight before ROS returns a goal
            # handle. Queue the cancellation and execute it immediately
            # when goal_response_callback receives the handle.
            if handle is None:
                self.cancel_pending_reason = reason
                print(
                    "Cancellation queued until the action goal "
                    f"handle arrives: {reason}",
                    flush=True,
                )
                return

            if self.cancel_requested:
                return

            self.cancel_requested = True

        print(
            f"Requesting active-goal cancellation: "
            f"{reason}",
            flush=True,
        )

        try:
            cancel_future = (
                handle.cancel_goal_async()
            )

            cancel_future.add_done_callback(
                self.cancel_callback
            )
        except Exception as exc:
            print(
                f"Cancellation request failed: {exc}",
                flush=True,
            )

    def cancel_callback(
        self,
        future,
    ):
        try:
            response = future.result()
            cancel_count = len(
                response.goals_canceling
            )

            print(
                "Cancellation response: "
                f"goals_canceling={cancel_count}",
                flush=True,
            )

        except Exception as exc:
            print(
                f"Cancellation response failed: {exc}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Shutdown and summary
    # ------------------------------------------------------------------

    def wait_for_inference(self):
        thread = self.inference_thread

        if (
            thread is not None
            and thread.is_alive()
        ):
            print(
                "Waiting for the current inference "
                "cycle to finish..."
            )

            thread.join()

    def print_summary(self):
        print("\n" + "=" * 78)
        print("MANIFLOW FPS512 RGB + VGGT-OMEGA DEPLOYMENT SUMMARY")
        print("=" * 78)
        print(
            "Mode:",
            "SEND — FULL 14-D MULTI-POINT POLICY"
            if self.send_enabled
            else "DRY RUN — FULL 14-D CHUNK PREVIEW, ZERO COMMANDS",
        )
        print(
            "Accepted synchronized observations:",
            self.observation_count,
        )
        print(
            "Inference cycles:",
            self.inference_count,
        )
        print(
            "Safety-passing predictions:",
            self.safe_prediction_count,
        )
        print(
            "Safety-rejected predictions:",
            self.rejected_prediction_count,
        )
        print(
            "Goals sent:",
            self.goal_sent_count,
        )
        print(
            "Goals completed successfully:",
            self.goal_completed_count,
        )
        print(
            "Goals discarded before send:",
            self.goal_discarded_count,
        )

        if self.inference_times:
            values = np.asarray(
                self.inference_times,
                dtype=np.float64,
            )

            print(
                "Inference time mean / median / max:",
                f"{values.mean():.4f} / "
                f"{np.median(values):.4f} / "
                f"{values.max():.4f} s",
            )

            print(
                "End-to-end inference throughput:",
                f"{1.0 / values.mean():.3f} Hz",
            )
        if self.vggt_inference_times:
            values = np.asarray(self.vggt_inference_times, dtype=np.float64)
            print("VGGT-Omega mean / max:", f"{values.mean():.4f} / {values.max():.4f} s")
        if self.policy_inference_times:
            values = np.asarray(self.policy_inference_times, dtype=np.float64)
            print("ManiFlow mean / max:", f"{values.mean():.4f} / {values.max():.4f} s")

        if len(
            self.inference_start_times
        ) >= 2:
            starts = np.asarray(
                self.inference_start_times,
                dtype=np.float64,
            )

            intervals = np.diff(starts)
            positive = intervals[
                intervals > 0
            ]

            if len(positive) > 0:
                print(
                    "Achieved inference-start rate:",
                    f"{1.0 / positive.mean():.3f} Hz",
                )

        if self.goal_times:
            values = np.asarray(
                self.goal_times,
                dtype=np.float64,
            )

            print(
                "Goal completion time mean / max:",
                f"{values.mean():.4f} / "
                f"{values.max():.4f} s",
            )

        if self.sync_offsets_ms:
            values = np.asarray(
                self.sync_offsets_ms,
                dtype=np.float64,
            )

            print(
                "Sync offset mean / max:",
                f"{values.mean():.2f} / "
                f"{values.max():.2f} ms",
            )

        if self.raw_arm_maxima:
            values = np.asarray(
                self.raw_arm_maxima,
                dtype=np.float64,
            )

            print(
                "Raw arm jump mean / max:",
                f"{values.mean():.6f} / "
                f"{values.max():.6f} rad",
            )

        if self.error_message:
            print(
                "Final error:",
                self.error_message,
            )

        print(
            "Exit code:",
            self.exit_code,
        )
        print("=" * 78)


# ---------------------------------------------------------------------------
# CLI and main
# ---------------------------------------------------------------------------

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

    parser.add_argument("--vggt-checkpoint", type=Path, default=VGGT_CHECKPOINT_DEFAULT)
    parser.add_argument("--vggt-repo", type=Path, default=VGGT_REPO_DEFAULT)
    parser.add_argument("--vggt-helpers", type=Path, default=VGGT_HELPERS_DEFAULT)
    parser.add_argument("--point-z-min", type=float, default=POINT_Z_MIN)
    parser.add_argument("--point-z-max", type=float, default=POINT_Z_MAX)
    parser.add_argument("--point-y-min", type=float, default=POINT_Y_MIN)
    parser.add_argument("--point-y-max", type=float, default=POINT_Y_MAX)

    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help=(
            "Run duration beginning with the first "
            "inference cycle. Default: 10 seconds."
        ),
    )

    parser.add_argument(
        "--max-cycles",
        type=int,
        default=0,
        help=(
            "Maximum inference cycles. Zero means use "
            "duration only. Default: 0."
        ),
    )

    parser.add_argument(
        "--rate-hz",
        type=float,
        default=2.0,
        help=(
            "Maximum inference-start rate. The achieved "
            "send rate is lower because goals are sequential. "
            "Default: 2 Hz."
        ),
    )

    parser.add_argument(
        "--chunk-steps",
        type=int,
        default=5,
        help=(
            "Number of consecutive predicted actions placed into each "
            "trajectory goal. Range: 1-16. Default: 5."
        ),
    )

    parser.add_argument(
        "--point-period",
        type=float,
        default=0.10,
        help=(
            "Time between adjacent trajectory points. Range: 0.05-0.50 s. "
            "Default: 0.10 s."
        ),
    )

    parser.add_argument(
        "--max-step-rad",
        type=float,
        default=0.005,
        help=(
            "Maximum commanded change for every arm joint "
            "per goal. Maximum permitted: 0.020 rad."
        ),
    )

    parser.add_argument(
        "--max-gripper-step",
        type=float,
        default=0.35,
        help=(
            "Maximum change of either gripper between adjacent trajectory "
            "points. Range: 0.05-1.0. Default: 0.35."
        ),
    )

    parser.add_argument(
        "--max-raw-jump-rad",
        type=float,
        default=0.05,
        help=(
            "Reject if the largest raw predicted arm jump "
            "exceeds this. Default: 0.05 rad."
        ),
    )

    parser.add_argument(
        "--home-tolerance-rad",
        type=float,
        default=0.10,
        help=(
            "SEND requires each arm joint to begin within "
            "this distance of the verified home pose. "
            "Default: 0.10 rad."
        ),
    )

    parser.add_argument(
        "--max-state-drift-rad",
        type=float,
        default=0.01,
        help=(
            "Discard a computed goal if live feedback moved "
            "this far before dispatch. Default: 0.01 rad."
        ),
    )

    parser.add_argument(
        "--report-every",
        type=int,
        default=10,
        help=(
            "Print the full arm/gripper prediction report "
            "every N cycles. Default: 10."
        ),
    )

    parser.add_argument(
        "--send",
        action="store_true",
        help=(
            "Actually send guarded full 14-D multi-point goals. "
            "Default is dry run."
        ),
    )

    parser.add_argument(
        "--confirm",
        default="",
    )

    args = parser.parse_args()

    if (
        args.send
        and args.confirm
        != "SEND_FULL_MANIFLOW_14D"
    ):
        parser.error(
            "To send commands, use: "
            "--send "
            "--confirm SEND_FULL_MANIFLOW_14D"
        )

    if args.point_z_min >= args.point_z_max:
        parser.error("--point-z-min must be smaller than --point-z-max")
    if (args.point_y_min is None) != (args.point_y_max is None):
        parser.error("--point-y-min and --point-y-max must be supplied together")
    if args.point_y_min is not None and args.point_y_min >= args.point_y_max:
        parser.error("--point-y-min must be smaller than --point-y-max")

    if args.duration <= 0:
        parser.error(
            "--duration must be positive"
        )

    if args.max_cycles < 0:
        parser.error(
            "--max-cycles cannot be negative"
        )

    if (
        args.rate_hz <= 0
        or args.rate_hz > 5.0
    ):
        parser.error(
            "--rate-hz must be greater than 0 "
            "and no more than 5"
        )

    if args.chunk_steps < 1 or args.chunk_steps > EXPECTED_ACTION_STEPS:
        parser.error(
            f"--chunk-steps must be between 1 and {EXPECTED_ACTION_STEPS}"
        )

    if args.point_period < 0.05 or args.point_period > 0.50:
        parser.error(
            "--point-period must be between 0.05 and 0.50 seconds"
        )

    if (
        args.max_step_rad <= 0
        or args.max_step_rad > 0.020
    ):
        parser.error(
            "--max-step-rad must be greater than 0 "
            "and no more than 0.020"
        )

    if args.max_gripper_step < 0.05 or args.max_gripper_step > 1.0:
        parser.error(
            "--max-gripper-step must be between 0.05 and 1.0"
        )

    if args.max_raw_jump_rad <= 0:
        parser.error(
            "--max-raw-jump-rad must be positive"
        )

    if (
        args.home_tolerance_rad <= 0
        or args.home_tolerance_rad > 0.20
    ):
        parser.error(
            "--home-tolerance-rad must be greater "
            "than 0 and no more than 0.20"
        )

    if (
        args.max_state_drift_rad <= 0
        or args.max_state_drift_rad > 0.05
    ):
        parser.error(
            "--max-state-drift-rad must be greater "
            "than 0 and no more than 0.05"
        )

    if args.report_every <= 0:
        parser.error(
            "--report-every must be positive"
        )

    return args


def main():
    args = parse_args()

    if args.checkpoint is None:
        raise RuntimeError(
            "Checkpoint #3 must be supplied explicitly with --checkpoint. "
            "No checkpoint #2 fallback is permitted."
        )

    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)

    if not args.zarr.exists():
        raise FileNotFoundError(args.zarr)
    for required in (args.vggt_checkpoint, args.vggt_repo, args.vggt_helpers):
        if not required.exists():
            raise FileNotFoundError(required)

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 78)
    print("MANIFLOW FPS512 RGB + VGGT-OMEGA DEPLOYMENT — CHECKPOINT #3")
    print("=" * 78)
    print(
        "Mode:",
        "SEND — FULL 14-D MULTI-POINT POLICY"
        if args.send
        else "DRY RUN — FULL 14-D CHUNK PREVIEW, NO COMMANDS",
    )
    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print(
        "Requested maximum inference rate:",
        args.rate_hz,
        "Hz",
    )
    print(
        "Duration:",
        args.duration,
        "s",
    )
    print(
        "Maximum cycles:",
        args.max_cycles
        if args.max_cycles > 0
        else "duration only",
    )
    print(
        "Chunk steps:",
        args.chunk_steps,
    )
    print(
        "Point period:",
        args.point_period,
        "s",
    )
    print(
        "Chunk duration:",
        args.chunk_steps * args.point_period,
        "s",
    )
    print(
        "Maximum per-joint arm step:",
        args.max_step_rad,
        "rad",
    )
    print(
        "Raw-jump rejection threshold:",
        args.max_raw_jump_rad,
        "rad",
    )
    print(
        "Expected policy action shape:",
        "(1, N, 14); N is checked from the loaded checkpoint",
    )
    print(
        "Model-controlled grippers enabled:",
        "YES in send mode; previewed in dry mode",
    )
    print(
        "Maximum gripper step per trajectory point:",
        args.max_gripper_step,
    )
    print("=" * 78)

    workspace, policy = load_policy(args.checkpoint, device)
    policy_horizon = int(getattr(policy, "horizon"))
    policy_obs_steps = int(getattr(policy, "n_obs_steps"))
    policy_action_steps = int(getattr(policy, "n_action_steps"))

    action_start = policy_obs_steps - 1
    returned_action_steps = (
        min(policy_horizon, action_start + policy_action_steps)
        - action_start
    )

    if (
        policy_horizon != 16
        or policy_obs_steps != 2
        or policy_action_steps != 16
        or returned_action_steps != EXPECTED_ACTION_STEPS
    ):
        raise RuntimeError(
            "Checkpoint action contract mismatch: "
            f"horizon={policy_horizon}, "
            f"n_obs_steps={policy_obs_steps}, "
            f"n_action_steps={policy_action_steps}, "
            f"returned_steps={returned_action_steps}; "
            f"expected 16/2/16/{EXPECTED_ACTION_STEPS}"
        )

    print(
        "Checkpoint action contract verified: "
        f"16-step horizon -> {returned_action_steps} returned actions"
    )

    if not getattr(policy, "use_vggt_scene_tokens", False):
        raise RuntimeError("Loaded policy does not have VGGT scene-token conditioning enabled")
    vggt_model, vggt_preprocess = load_vggt_omega(
        args.vggt_repo,
        args.vggt_checkpoint,
        args.vggt_helpers,
        device,
    )

    rclpy.init()

    node = ManiFlowDeployNode(
        policy=policy,
        vggt_model=vggt_model,
        vggt_preprocess=vggt_preprocess,
        device=device,
        zarr_path=args.zarr,
        send_enabled=args.send,
        duration_s=args.duration,
        max_cycles=args.max_cycles,
        rate_hz=args.rate_hz,
        chunk_steps=args.chunk_steps,
        point_period_s=args.point_period,
        max_step_rad=args.max_step_rad,
        max_gripper_step=args.max_gripper_step,
        max_raw_jump_rad=args.max_raw_jump_rad,
        home_tolerance_rad=args.home_tolerance_rad,
        max_state_drift_rad=args.max_state_drift_rad,
        report_every=args.report_every,
        point_z_min=args.point_z_min,
        point_z_max=args.point_z_max,
        point_y_min=args.point_y_min,
        point_y_max=args.point_y_max,
    )

    executor = MultiThreadedExecutor(
        num_threads=4
    )

    executor.add_node(node)

    try:
        while (
            rclpy.ok()
            and not node.done
        ):
            executor.spin_once(
                timeout_sec=0.1
            )

    except KeyboardInterrupt:
        print(
            "\nCtrl+C received.",
            flush=True,
        )

        node.request_cancel_active_goal(
            "User pressed Ctrl+C"
        )

        # Give the executor a brief opportunity to process
        # cancellation and action-result callbacks.
        cancel_deadline = (
            time.monotonic() + 1.5
        )

        while (
            rclpy.ok()
            and time.monotonic()
            < cancel_deadline
        ):
            executor.spin_once(
                timeout_sec=0.1
            )

        node.finish(
            130,
            "Cancelled by user with Ctrl+C.",
        )

    finally:
        node.wait_for_inference()

        # If shutdown begins while a command is still active, request
        # cancellation and keep spinning briefly so ROS can process the
        # cancellation/result callbacks before destroying the node.
        if node.send_enabled and node.goal_in_flight:
            node.request_cancel_active_goal(
                "Program shutdown"
            )

            shutdown_deadline = (
                time.monotonic() + 2.0
            )

            while (
                rclpy.ok()
                and node.goal_in_flight
                and time.monotonic() < shutdown_deadline
            ):
                executor.spin_once(
                    timeout_sec=0.1
                )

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
