#!/usr/bin/env python3

from __future__ import annotations

import os

os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
os.environ["ROS_DOMAIN_ID"] = "3"

import argparse
import json
import time
from pathlib import Path

import numpy as np
import rclpy

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from act_cable_policy_runtime import ACTCablePolicyRuntime
from act_cable_safety import AbsoluteActionSafetyGate


ROOT = Path("/home/cartin/workspaces/ACT_Cable")

CHECKPOINT_DEFAULT = Path(
    "/media/cartin/T7 Shield/act_checkpoints/"
    "ACT-RGB1-Absolute_seed0/policy_best.ckpt"
)

TRAINING_CONTRACT = (
    ROOT / "contracts/act_training_contract.json"
)

POLICY_CONFIG = (
    ROOT / "contracts/act_policy_config.json"
)

SAFETY_CONFIG = (
    ROOT / "contracts/act_deployment_safety_config.json"
)


RGB_TOPIC = "/zed/zed_node/rgb/color/rect/image"
R1_TOPIC = "/robot1/joint_states"
G1_TOPIC = "/gripper1/joint_states"
R2_TOPIC = "/robot2/joint_states"
G2_TOPIC = "/gripper2/joint_states"

STATUS_TOPIC = "/bimanual_teleop/status"

ACTION_NAME = (
    "/bimanual_teleop/follow_joint_trajectory"
)

JOINT_TRAJECTORY_TOPIC = (
    "/bimanual_teleop/joint_trajectory"
)

TARGET_JOINT_STATE_TOPIC = (
    "/bimanual_teleop/target_joint_state"
)


ARM_SUFFIXES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

ARM_INDICES = np.asarray(
    [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12],
    dtype=np.int64,
)

GRIPPER_INDICES = np.asarray(
    [6, 13],
    dtype=np.int64,
)


# Same verified deployment home pose as ManiFlow.
HOME_STATE = np.asarray(
    [
        -0.9578989188,
        -1.9195167027,
         2.5166903178,
        -3.4193426571,
        -2.0268357436,
         0.2502088547,
         1.0,

        -2.1549947898,
        -1.4351957601,
        -2.4564218521,
         0.5894071299,
        -4.1042850653,
        -0.2312176863,
         0.0,
    ],
    dtype=np.float64,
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


MAX_SYNC_NS = 100_000_000
MAX_RECEIPT_AGE_S = 0.50
MAX_STATUS_AGE_S = 1.0


def stamp_ns(stamp):
    return (
        int(stamp.sec) * 1_000_000_000
        + int(stamp.nanosec)
    )


def normalize_state(value):
    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def duration_parts(seconds):
    whole = int(seconds)
    nanos = int(
        round((seconds - whole) * 1_000_000_000)
    )

    if nanos >= 1_000_000_000:
        whole += 1
        nanos -= 1_000_000_000

    return whole, nanos


def decode_rgb(message):
    if message.encoding.lower() != "bgra8":
        raise RuntimeError(
            f"Expected bgra8, got {message.encoding}"
        )

    raw = np.frombuffer(
        bytes(message.data),
        dtype=np.uint8,
    )

    rows = raw.reshape(
        int(message.height),
        int(message.step),
    )

    bgra = rows[
        :,
        : int(message.width) * 4
    ].reshape(
        int(message.height),
        int(message.width),
        4,
    )

    return np.ascontiguousarray(
        bgra[:, :, [2, 1, 0]]
    )


def extract_arm(message, robot):
    positions = {
        name: float(value)
        for name, value in zip(
            message.name,
            message.position,
        )
    }

    result = []

    for suffix in ARM_SUFFIXES:
        name = f"{robot}_{suffix}"

        if name not in positions:
            raise RuntimeError(
                f"Missing {name}"
            )

        result.append(positions[name])

    result = np.asarray(
        result,
        dtype=np.float64,
    )

    if not np.isfinite(result).all():
        raise RuntimeError(
            f"{robot} contains NaN/Inf"
        )

    return result


def extract_gripper(message, label):
    if not message.position:
        raise RuntimeError(
            f"{label} has no position"
        )

    value = float(message.position[0])

    if not np.isfinite(value):
        raise RuntimeError(
            f"{label} is NaN/Inf"
        )

    # Same tolerant physical-feedback window
    # used by the ManiFlow deployment.
    if not -0.05 <= value <= 1.05:
        raise RuntimeError(
            f"{label}={value:.6f} outside [-0.05,1.05]"
        )

    return value


class ACTDeployNode(Node):
    def __init__(self, runtime, gate, args):
        super().__init__("deploy_act_rgb1_absolute")

        self.runtime = runtime
        self.gate = gate
        self.args = args

        self.latest = {
            "rgb": None,
            "robot1": None,
            "gripper1": None,
            "robot2": None,
            "gripper2": None,
        }

        self.status = None
        self.status_receipt = None

        self.last_rgb_stamp = None
        self.last_inference_wall = None
        self.run_start_wall = None

        self.home_verified = False
        self.goal_in_flight = False
        self.goal_handle = None
        self.awaiting_idle = False

        self.done = False
        self.exit_code = 1
        self.error_message = None

        self.cycles = 0
        self.goals_sent = 0
        self.goals_completed = 0

        self.action_client = ActionClient(
            self,
            FollowJointTrajectory,
            ACTION_NAME,
        )

        self.create_subscription(
            Image,
            RGB_TOPIC,
            lambda msg: self.store("rgb", msg),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            JointState,
            R1_TOPIC,
            lambda msg: self.store("robot1", msg),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            JointState,
            G1_TOPIC,
            lambda msg: self.store("gripper1", msg),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            JointState,
            R2_TOPIC,
            lambda msg: self.store("robot2", msg),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            JointState,
            G2_TOPIC,
            lambda msg: self.store("gripper2", msg),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            String,
            STATUS_TOPIC,
            self.status_callback,
            10,
        )

        self.timer = self.create_timer(
            0.02,
            self.process,
        )

    def finish(self, code, message=None):
        if self.done:
            return

        self.exit_code = int(code)
        self.error_message = message
        self.done = True

    def store(self, key, message):
        self.latest[key] = (
            message,
            stamp_ns(message.header.stamp),
            time.monotonic(),
        )

    def status_callback(self, message):
        try:
            self.status = json.loads(
                message.data
            )
        except Exception:
            self.status = {
                "raw": message.data
            }

        self.status_receipt = time.monotonic()

    def current_observation(self):
        now = time.monotonic()

        if any(
            value is None
            for value in self.latest.values()
        ):
            return None

        if (
            self.status is None
            or self.status_receipt is None
        ):
            return None

        if (
            now - self.status_receipt
            > MAX_STATUS_AGE_S
        ):
            return None

        rgb_entry = self.latest["rgb"]
        rgb_stamp = rgb_entry[1]

        if rgb_stamp == self.last_rgb_stamp:
            return None

        receipt_ages = [
            now - value[2]
            for value in self.latest.values()
        ]

        if max(receipt_ages) > MAX_RECEIPT_AGE_S:
            return None

        offsets = [
            abs(
                rgb_stamp
                - self.latest[key][1]
            )
            for key in (
                "robot1",
                "gripper1",
                "robot2",
                "gripper2",
            )
        ]

        max_sync = max(offsets)

        if max_sync > MAX_SYNC_NS:
            return None

        system_state = normalize_state(
            self.status.get(
                "system_state",
                "",
            )
        )

        idle_states = {
            "idle",
            "teleop_passive",
            "motion_plan_idle",
        }

        if self.awaiting_idle:
            if system_state in idle_states:
                self.awaiting_idle = False
            else:
                return None

        elif system_state not in idle_states:
            raise RuntimeError(
                "Controller is not idle: "
                f"{system_state!r}"
            )

        if (
            self.count_publishers(
                JOINT_TRAJECTORY_TOPIC
            ) != 0
            or self.count_publishers(
                TARGET_JOINT_STATE_TOPIC
            ) != 0
        ):
            raise RuntimeError(
                "Competing robot command publisher detected"
            )

        rgb = decode_rgb(
            self.latest["rgb"][0]
        )

        robot1 = extract_arm(
            self.latest["robot1"][0],
            "robot1",
        )

        gripper1 = extract_gripper(
            self.latest["gripper1"][0],
            "gripper1",
        )

        robot2 = extract_arm(
            self.latest["robot2"][0],
            "robot2",
        )

        gripper2 = extract_gripper(
            self.latest["gripper2"][0],
            "gripper2",
        )

        physical_state = np.concatenate(
            [
                robot1,
                [gripper1],
                robot2,
                [gripper2],
            ]
        ).astype(np.float64)

        model_state = physical_state.copy()

        # Gripper training convention is bounded [0,1].
        model_state[GRIPPER_INDICES] = np.clip(
            model_state[GRIPPER_INDICES],
            0.0,
            1.0,
        )

        self.last_rgb_stamp = rgb_stamp

        return (
            rgb,
            physical_state,
            model_state,
            max_sync,
            system_state,
        )

    def verify_home(self, state):
        arm_error = float(
            np.max(
                np.abs(
                    state[ARM_INDICES]
                    - HOME_STATE[ARM_INDICES]
                )
            )
        )

        g1_error = abs(
            float(state[6] - HOME_STATE[6])
        )

        g2_error = abs(
            float(state[13] - HOME_STATE[13])
        )

        if arm_error > self.args.home_tolerance:
            raise RuntimeError(
                "Robot is not at deployment home: "
                f"arm error={arm_error:.6f} rad"
            )

        if g1_error > 0.20:
            raise RuntimeError(
                "gripper1 is not near deployment home"
            )

        if g2_error > 0.10:
            raise RuntimeError(
                "gripper2 is not near deployment home"
            )

        print(
            "HOME CHECK PASSED | "
            f"arm error={arm_error:.6f} rad | "
            f"g1={state[6]:.4f} | "
            f"g2={state[13]:.4f}",
            flush=True,
        )

        self.home_verified = True

    def safety_shape_chunk(
        self,
        prediction,
        current_state,
    ):
        if prediction.shape != (60, 14):
            raise RuntimeError(
                f"Expected ACT output (60,14), "
                f"got {prediction.shape}"
            )

        raw_chunk = np.asarray(
            prediction[: self.args.chunk_steps],
            dtype=np.float64,
        )

        if not np.isfinite(raw_chunk).all():
            raise RuntimeError(
                "ACT output contains NaN/Inf"
            )

        safe_chunk = []

        previous = current_state.copy()
        previous[GRIPPER_INDICES] = np.clip(
            previous[GRIPPER_INDICES],
            0.0,
            1.0,
        )

        maximum_raw_arm_jump = 0.0
        arm_envelope_clips = 0
        gripper_clips = 0

        for point_index, target in enumerate(raw_chunk):
            target = target.copy()

            arm_hard_violation = (
                (
                    target[ARM_INDICES]
                    < self.gate.hard_min[ARM_INDICES]
                )
                | (
                    target[ARM_INDICES]
                    > self.gate.hard_max[ARM_INDICES]
                )
            )

            if arm_hard_violation.any():
                bad = ARM_INDICES[
                    np.flatnonzero(
                        arm_hard_violation
                    )
                ].tolist()

                raise RuntimeError(
                    f"ACT arm hard-bound violation "
                    f"at point {point_index + 1}: {bad}"
                )

            raw_arm_jump = float(
                np.max(
                    np.abs(
                        target[ARM_INDICES]
                        - previous[ARM_INDICES]
                    )
                )
            )

            maximum_raw_arm_jump = max(
                maximum_raw_arm_jump,
                raw_arm_jump,
            )

            if (
                raw_arm_jump
                > self.args.max_raw_jump
            ):
                raise RuntimeError(
                    f"ACT raw arm jump "
                    f"{raw_arm_jump:.6f} rad exceeds "
                    f"{self.args.max_raw_jump:.6f}"
                )

            bounded = target.copy()

            original_arms = bounded[
                ARM_INDICES
            ].copy()

            bounded[ARM_INDICES] = np.clip(
                bounded[ARM_INDICES],
                self.gate.task_min[ARM_INDICES],
                self.gate.task_max[ARM_INDICES],
            )

            arm_envelope_clips += int(
                np.count_nonzero(
                    bounded[ARM_INDICES]
                    != original_arms
                )
            )

            for gripper_index in (6, 13):
                value = float(
                    bounded[gripper_index]
                )

                if not -0.05 <= value <= 1.05:
                    raise RuntimeError(
                        f"ACT gripper {gripper_index} "
                        f"prediction {value:.6f} "
                        "outside [-0.05,1.05]"
                    )

                clipped = float(
                    np.clip(value, 0.0, 1.0)
                )

                if clipped != value:
                    gripper_clips += 1

                bounded[gripper_index] = clipped

            # Channel 6 is the demonstrated holding gripper.
            if bounded[6] < 0.50:
                raise RuntimeError(
                    "ACT attempted to open "
                    "the demonstrated holding gripper "
                    f"(channel 6={bounded[6]:.4f})"
                )

            safe = previous.copy()

            arm_delta = (
                bounded[ARM_INDICES]
                - previous[ARM_INDICES]
            )

            safe[ARM_INDICES] = (
                previous[ARM_INDICES]
                + np.clip(
                    arm_delta,
                    -self.args.max_step,
                    self.args.max_step,
                )
            )

            for gripper_index in (6, 13):
                delta = (
                    bounded[gripper_index]
                    - previous[gripper_index]
                )

                safe[gripper_index] = (
                    previous[gripper_index]
                    + float(
                        np.clip(
                            delta,
                            -self.args.max_gripper_step,
                            self.args.max_gripper_step,
                        )
                    )
                )

                safe[gripper_index] = float(
                    np.clip(
                        safe[gripper_index],
                        0.0,
                        1.0,
                    )
                )

            safe_chunk.append(safe)
            previous = safe

        return (
            raw_chunk,
            np.asarray(
                safe_chunk,
                dtype=np.float64,
            ),
            maximum_raw_arm_jump,
            arm_envelope_clips,
            gripper_clips,
        )

    def build_goal(self, target_chunk):
        goal = FollowJointTrajectory.Goal()

        goal.trajectory.joint_names = (
            LEFT_COMMAND_NAMES
            + RIGHT_COMMAND_NAMES
        )

        for index, target in enumerate(
            target_chunk
        ):
            # Proven mapping used by ManiFlow:
            # model robot2 group first in command parser,
            # then model robot1 group.
            command_positions = (
                target[7:13].tolist()
                + [float(target[13])]
                + target[0:6].tolist()
                + [float(target[6])]
            )

            point = JointTrajectoryPoint()
            point.positions = command_positions

            sec, nsec = duration_parts(
                (index + 1)
                * self.args.point_period
            )

            point.time_from_start.sec = sec
            point.time_from_start.nanosec = nsec

            goal.trajectory.points.append(
                point
            )

        return goal

    def send_chunk(self, target_chunk):
        if not self.action_client.server_is_ready():
            raise RuntimeError(
                "FollowJointTrajectory server unavailable"
            )

        goal = self.build_goal(
            target_chunk
        )

        self.goal_in_flight = True
        self.goals_sent += 1

        future = self.action_client.send_goal_async(
            goal
        )

        future.add_done_callback(
            self.goal_response_callback
        )

    def goal_response_callback(self, future):
        goal_handle = future.result()

        if not goal_handle.accepted:
            self.goal_in_flight = False
            self.finish(
                20,
                "Trajectory goal was rejected",
            )
            return

        self.goal_handle = goal_handle

        result_future = (
            goal_handle.get_result_async()
        )

        result_future.add_done_callback(
            self.goal_result_callback
        )

    def goal_result_callback(self, future):
        wrapped = future.result()

        self.goal_in_flight = False
        self.goal_handle = None

        if (
            wrapped.status
            != GoalStatus.STATUS_SUCCEEDED
        ):
            self.finish(
                21,
                "Trajectory execution failed with "
                f"status {wrapped.status}",
            )
            return

        self.goals_completed += 1
        self.awaiting_idle = True

    def process(self):
        if self.done:
            return

        if self.goal_in_flight:
            return

        if self.run_start_wall is not None:
            elapsed = (
                time.monotonic()
                - self.run_start_wall
            )

            duration_done = (
                elapsed >= self.args.duration
            )

            cycles_done = (
                self.args.max_cycles > 0
                and self.cycles
                >= self.args.max_cycles
            )

            if duration_done or cycles_done:
                self.finish(0)
                return

        now = time.monotonic()

        if (
            self.last_inference_wall is not None
            and (
                now - self.last_inference_wall
                < 1.0 / self.args.rate_hz
            )
        ):
            return

        try:
            observation = (
                self.current_observation()
            )

            if observation is None:
                return

            (
                rgb,
                physical_state,
                model_state,
                max_sync,
                system_state,
            ) = observation

            if (
                self.args.send
                and not self.home_verified
            ):
                self.verify_home(
                    physical_state
                )

            inference_start = (
                time.perf_counter()
            )

            prediction = self.runtime.predict(
                rgb,
                model_state.astype(
                    np.float32
                ),
            )

            inference_time = (
                time.perf_counter()
                - inference_start
            )

            (
                raw_chunk,
                safe_chunk,
                raw_jump,
                envelope_clips,
                gripper_clips,
            ) = self.safety_shape_chunk(
                prediction,
                physical_state,
            )

            self.cycles += 1
            self.last_inference_wall = now

            if self.run_start_wall is None:
                self.run_start_wall = now

            applied_arm_step = float(
                np.max(
                    np.abs(
                        safe_chunk[0, ARM_INDICES]
                        - physical_state[
                            ARM_INDICES
                        ]
                    )
                )
            )

            print(
                f"[{self.cycles:03d}] "
                f"inference={inference_time:.4f}s | "
                f"sync={max_sync/1e6:.2f}ms | "
                f"raw_arm_jump={raw_jump:.5f} | "
                f"safe_first_arm={applied_arm_step:.5f} | "
                f"g1 {physical_state[6]:.3f}"
                f"->{safe_chunk[-1,6]:.3f} | "
                f"g2 {physical_state[13]:.3f}"
                f"->{safe_chunk[-1,13]:.3f} | "
                f"arm_clips={envelope_clips} | "
                f"grip_clips={gripper_clips} | "
                f"{system_state}",
                flush=True,
            )

            if self.args.send:
                self.send_chunk(
                    safe_chunk
                )

        except Exception as error:
            self.finish(
                30,
                f"{type(error).__name__}: {error}",
            )

    def print_summary(self):
        print()
        print("=" * 72)
        print("ACT RGB1 ABSOLUTE DEPLOYMENT SUMMARY")
        print("=" * 72)
        print(
            "Mode:",
            "SEND — ROBOT MOTION"
            if self.args.send
            else "DRY RUN",
        )
        print("Inference cycles:", self.cycles)
        print("Goals sent:", self.goals_sent)
        print(
            "Goals completed:",
            self.goals_completed,
        )

        if self.error_message:
            print(
                "Final error:",
                self.error_message,
            )

        print("Exit code:", self.exit_code)
        print("=" * 72)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT_DEFAULT,
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=15.0,
    )

    parser.add_argument(
        "--max-cycles",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--rate-hz",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--chunk-steps",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--point-period",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--max-step",
        type=float,
        default=0.005,
    )

    parser.add_argument(
        "--max-gripper-step",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--max-raw-jump",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--home-tolerance",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--send",
        action="store_true",
    )

    parser.add_argument(
        "--confirm",
        type=str,
        default="",
    )

    args = parser.parse_args()

    if args.send:
        if args.confirm != "SEND_FULL_ACT_14D":
            parser.error(
                "--send requires "
                "--confirm SEND_FULL_ACT_14D"
            )

    if not 1 <= args.chunk_steps <= 60:
        parser.error(
            "--chunk-steps must be 1..60"
        )

    if args.rate_hz <= 0:
        parser.error(
            "--rate-hz must be positive"
        )

    return args


def main():
    args = parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            args.checkpoint
        )

    print("=" * 72)
    print("ACT RGB1 ABSOLUTE — CABLE DEPLOYMENT V1")
    print("=" * 72)
    print(
        "Mode:",
        "SEND — FULL 14-D ROBOT MOTION"
        if args.send
        else "DRY RUN",
    )
    print("Checkpoint:", args.checkpoint)
    print("Chunk:", args.chunk_steps)
    print("Point period:", args.point_period)
    print("Maximum arm step:", args.max_step)
    print(
        "Maximum gripper step:",
        args.max_gripper_step,
    )
    print(
        "Control style: receding-horizon ACT chunks"
    )
    print("=" * 72)

    runtime = ACTCablePolicyRuntime(
        training_contract_path=(
            TRAINING_CONTRACT
        ),
        policy_config_path=(
            POLICY_CONFIG
        ),
        checkpoint_path=args.checkpoint,
        device="cuda:0",
        load_now=True,
    )

    gate = AbsoluteActionSafetyGate(
        SAFETY_CONFIG
    )

    rclpy.init()

    node = ACTDeployNode(
        runtime,
        gate,
        args,
    )

    if args.send:
        print(
            "Waiting for bimanual action server...",
            flush=True,
        )

        if not node.action_client.wait_for_server(
            timeout_sec=10.0
        ):
            node.destroy_node()
            rclpy.shutdown()

            raise RuntimeError(
                "Bimanual FollowJointTrajectory "
                "server was not found"
            )

        print(
            "Action server available.",
            flush=True,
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
                timeout_sec=0.10
            )

    except KeyboardInterrupt:
        print(
            "\nKeyboard interrupt — stopping.",
            flush=True,
        )

        if node.goal_handle is not None:
            node.goal_handle.cancel_goal_async()

        node.finish(
            130,
            "Keyboard interrupt",
        )

    finally:
        node.print_summary()

        executor.remove_node(node)
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    raise SystemExit(
        node.exit_code
    )


if __name__ == "__main__":
    main()
