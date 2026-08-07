#!/usr/bin/env python3
"""
Corrected no-op trajectory test for the bimanual UR10e server.

Safety properties:
- Uses the server's exact command names: left_* and right_*.
- Maps robot2/gripper2 -> LEFT and robot1/gripper1 -> RIGHT.
- Includes both grippers, preserving their current measured values.
- Default is DRY RUN: sends nothing.
- With --send --confirm SEND_CORRECTED_NOOP, sends one action goal whose
  target is exactly the current measured 14-DoF arm/gripper state.
- Does not load ManiFlow or use model predictions.
"""

import os

os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
os.environ.setdefault("ROS_DOMAIN_ID", "3")

import argparse
import math
import sys
import time
from typing import Dict, List, Optional, Tuple

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint


ACTION_NAME = "/bimanual_teleop/follow_joint_trajectory"

ROBOT1_TOPIC = "/robot1/joint_states"
ROBOT2_TOPIC = "/robot2/joint_states"
GRIPPER1_TOPIC = "/gripper1/joint_states"
GRIPPER2_TOPIC = "/gripper2/joint_states"

ROBOT1_FEEDBACK_NAMES = [
    "robot1_shoulder_pan_joint",
    "robot1_shoulder_lift_joint",
    "robot1_elbow_joint",
    "robot1_wrist_1_joint",
    "robot1_wrist_2_joint",
    "robot1_wrist_3_joint",
]
ROBOT2_FEEDBACK_NAMES = [
    "robot2_shoulder_pan_joint",
    "robot2_shoulder_lift_joint",
    "robot2_elbow_joint",
    "robot2_wrist_1_joint",
    "robot2_wrist_2_joint",
    "robot2_wrist_3_joint",
]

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


def extract_ordered(msg: JointState, expected: List[str]) -> List[float]:
    mapping = {
        name: float(position)
        for name, position in zip(msg.name, msg.position)
    }
    missing = [name for name in expected if name not in mapping]
    if missing:
        raise RuntimeError(
            f"Missing joints {missing}; available names={list(msg.name)}"
        )
    values = [mapping[name] for name in expected]
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("A joint value is NaN or infinity.")
    return values


def extract_gripper(msg: JointState) -> float:
    if not msg.position:
        raise RuntimeError("Gripper JointState has no position value.")
    value = float(msg.position[0])
    if not math.isfinite(value):
        raise RuntimeError("Gripper value is NaN or infinity.")
    if value < -0.05 or value > 1.05:
        raise RuntimeError(
            f"Gripper value {value:.6f} is outside the expected range."
        )
    return value


class CorrectedNoOpNode(Node):
    def __init__(self, send_enabled: bool):
        super().__init__("corrected_noop_trajectory_test")
        self.send_enabled = send_enabled
        self.messages: Dict[str, Tuple[JointState, float]] = {}
        self.done = False
        self.exit_code = 1
        self.started = time.monotonic()
        self.goal_started: Optional[float] = None

        self.action_client = ActionClient(
            self, FollowJointTrajectory, ACTION_NAME
        )

        self.create_subscription(
            JointState, ROBOT1_TOPIC,
            lambda msg: self.store("robot1", msg), 10
        )
        self.create_subscription(
            JointState, ROBOT2_TOPIC,
            lambda msg: self.store("robot2", msg), 10
        )
        self.create_subscription(
            JointState, GRIPPER1_TOPIC,
            lambda msg: self.store("gripper1", msg), 10
        )
        self.create_subscription(
            JointState, GRIPPER2_TOPIC,
            lambda msg: self.store("gripper2", msg), 10
        )

        self.timer = self.create_timer(0.05, self.step)

    def store(self, key: str, msg: JointState) -> None:
        self.messages[key] = (msg, time.monotonic())

    def finish(self, code: int) -> None:
        self.exit_code = code
        self.done = True

    def step(self) -> None:
        if self.done:
            return

        now = time.monotonic()

        if self.goal_started is not None:
            if now - self.goal_started > 20.0:
                self.get_logger().error(
                    "Timed out waiting for the action result."
                )
                self.finish(9)
            return

        if now - self.started > 15.0:
            self.get_logger().error(
                "Timed out waiting for all four live state topics."
            )
            self.finish(2)
            return

        required = {"robot1", "robot2", "gripper1", "gripper2"}
        if not required.issubset(self.messages):
            return

        ages = {
            key: now - self.messages[key][1]
            for key in required
        }
        if any(age > 0.25 for age in ages.values()):
            return

        try:
            right_arm = extract_ordered(
                self.messages["robot1"][0],
                ROBOT1_FEEDBACK_NAMES,
            )
            left_arm = extract_ordered(
                self.messages["robot2"][0],
                ROBOT2_FEEDBACK_NAMES,
            )
            right_gripper = extract_gripper(
                self.messages["gripper1"][0]
            )
            left_gripper = extract_gripper(
                self.messages["gripper2"][0]
            )
        except Exception as exc:
            self.get_logger().error(str(exc))
            self.finish(3)
            return

        names = LEFT_COMMAND_NAMES + RIGHT_COMMAND_NAMES
        positions = (
            left_arm + [left_gripper]
            + right_arm + [right_gripper]
        )

        print("\n" + "=" * 82)
        print("CORRECTED 14-D NO-OP TRAJECTORY")
        print("=" * 82)
        print("Host RMW:", os.environ["RMW_IMPLEMENTATION"])
        print("ROS domain:", os.environ["ROS_DOMAIN_ID"])
        print("Action server:", ACTION_NAME)
        print("LEFT source:  robot2 + gripper2")
        print("RIGHT source: robot1 + gripper1")
        print("Target equals current measured state: YES")
        print("Maximum constructed target-current difference: 0.0")
        print()
        for name, value in zip(names, positions):
            print(f"{name:<30} {value: .9f}")
        print("=" * 82)

        if not self.send_enabled:
            print("DRY RUN COMPLETE: nothing was sent.")
            self.finish(0)
            return

        if not self.action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(
                f"Action server unavailable: {ACTION_NAME}"
            )
            self.finish(4)
            return

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = names

        point = JointTrajectoryPoint()
        point.positions = positions
        point.time_from_start.sec = 3
        point.time_from_start.nanosec = 0
        goal.trajectory.points = [point]

        print("\nSending corrected exact-current-state no-op goal...")
        self.goal_started = time.monotonic()
        future = self.action_client.send_goal_async(goal)
        future.add_done_callback(self.goal_response_callback)
        self.timer.cancel()

    def goal_response_callback(self, future) -> None:
        try:
            handle = future.result()
        except Exception as exc:
            self.get_logger().error(f"Goal request failed: {exc}")
            self.finish(5)
            return

        if not handle.accepted:
            print("Goal was REJECTED. No trajectory was executed.")
            self.finish(6)
            return

        print("Goal was ACCEPTED.")
        print("Expected physical behavior: no intentional arm movement.")
        result_future = handle.get_result_async()
        result_future.add_done_callback(self.result_callback)

    def result_callback(self, future) -> None:
        try:
            wrapped = future.result()
            result = wrapped.result
            status = wrapped.status
        except Exception as exc:
            self.get_logger().error(f"Result retrieval failed: {exc}")
            self.finish(7)
            return

        print("\nAction finished.")
        print("Action status:", status)
        print("Controller error_code:", result.error_code)
        print("Controller error_string:", result.error_string or "<empty>")

        if result.error_code == FollowJointTrajectory.Result.SUCCESSFUL:
            print("CORRECTED NO-OP TEST PASSED.")
            self.finish(0)
        else:
            print("CORRECTED NO-OP TEST DID NOT PASS.")
            self.finish(8)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--send",
        action="store_true",
        help="Send the exact-current-state no-op goal.",
    )
    parser.add_argument(
        "--confirm",
        default="",
        help="Must equal SEND_CORRECTED_NOOP when --send is used.",
    )
    args = parser.parse_args()

    if args.send and args.confirm != "SEND_CORRECTED_NOOP":
        parser.error(
            "To send, use: --send --confirm SEND_CORRECTED_NOOP"
        )

    return args


def main():
    args = parse_args()

    print("This script does not load ManiFlow.")
    print("It uses the exact command names expected by the server.")
    print("It preserves both measured gripper positions.")
    print("Default mode is dry run.")

    rclpy.init()
    node = CorrectedNoOpNode(send_enabled=args.send)

    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        print("\nCancelled by user.")
        node.exit_code = 130
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()

    sys.exit(node.exit_code)


if __name__ == "__main__":
    main()
