#!/usr/bin/env python3
"""
Read-only diagnostic: compare the robot's current live arm pose with the
demonstration states in cable_disentangle.zarr.

This script sends no ROS commands and cannot move the robots.
Run it while the robot is stopped at the near-cable pose, before pressing Home.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
os.environ.setdefault("ROS_DOMAIN_ID", "3")

import numpy as np
import rclpy
import zarr
from rclpy.node import Node
from sensor_msgs.msg import JointState


R1_TOPIC = "/robot1/joint_states"    # GUI Right arm
R2_TOPIC = "/robot2/joint_states"    # GUI Left arm
G1_TOPIC = "/gripper1/joint_states"  # GUI Right gripper
G2_TOPIC = "/gripper2/joint_states"  # GUI Left gripper

ARM_SUFFIXES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

ARM_INDICES = np.array(
    [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12],
    dtype=np.int64,
)


def extract_arm(msg: JointState) -> np.ndarray:
    if len(msg.position) < 6:
        raise RuntimeError(
            f"JointState on live arm topic has only {len(msg.position)} positions"
        )

    if len(msg.name) == len(msg.position) and msg.name:
        result = []
        for suffix in ARM_SUFFIXES:
            matches = [
                float(position)
                for name, position in zip(msg.name, msg.position)
                if name.endswith(suffix)
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"Could not uniquely identify joint suffix {suffix!r}; "
                    f"names={list(msg.name)}"
                )
            result.append(matches[0])
        return np.asarray(result, dtype=np.float64)

    return np.asarray(msg.position[:6], dtype=np.float64)


def extract_gripper(msg: JointState) -> float:
    if not msg.position:
        raise RuntimeError("Gripper JointState has no position")
    return float(msg.position[0])


@dataclass
class LiveMessages:
    robot1: JointState | None = None
    robot2: JointState | None = None
    gripper1: JointState | None = None
    gripper2: JointState | None = None


class CaptureNode(Node):
    def __init__(self) -> None:
        super().__init__("maniflow_live_pose_training_audit")
        self.live = LiveMessages()
        self.create_subscription(
            JointState, R1_TOPIC, self._r1, 10
        )
        self.create_subscription(
            JointState, R2_TOPIC, self._r2, 10
        )
        self.create_subscription(
            JointState, G1_TOPIC, self._g1, 10
        )
        self.create_subscription(
            JointState, G2_TOPIC, self._g2, 10
        )

    def _r1(self, msg: JointState) -> None:
        self.live.robot1 = msg

    def _r2(self, msg: JointState) -> None:
        self.live.robot2 = msg

    def _g1(self, msg: JointState) -> None:
        self.live.gripper1 = msg

    def _g2(self, msg: JointState) -> None:
        self.live.gripper2 = msg

    def complete(self) -> bool:
        return all(
            value is not None
            for value in (
                self.live.robot1,
                self.live.robot2,
                self.live.gripper1,
                self.live.gripper2,
            )
        )


def episode_bounds(episode_ends: np.ndarray, index: int) -> tuple[int, int, int]:
    episode = int(np.searchsorted(episode_ends, index, side="right"))
    start = 0 if episode == 0 else int(episode_ends[episode - 1])
    end = int(episode_ends[episode])
    return episode, start, end


def future_crossing(
    values: np.ndarray,
    index: int,
    end: int,
    threshold: float = 0.5,
) -> int | None:
    future = np.flatnonzero(values[index:end] >= threshold)
    if len(future) == 0:
        return None
    return int(future[0])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zarr",
        type=Path,
        default=Path(
            "/home/cartin/ManiFlow_Policy/ManiFlow/"
            "data/cable_disentangle.zarr"
        ),
    )
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument(
        "--demo-rate-hz",
        type=float,
        default=29.339,
    )
    args = parser.parse_args()

    if args.neighbors < 1:
        raise ValueError("--neighbors must be positive")

    print("=" * 96)
    print("MANIFLOW LIVE POSE vs TRAINING AUDIT — READ ONLY")
    print("=" * 96)
    print("No commands will be sent. Capturing current robot/gripper states...")

    rclpy.init()
    node = CaptureNode()
    deadline = time.monotonic() + args.timeout

    try:
        while rclpy.ok() and not node.complete():
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Timed out waiting for all four robot/gripper topics"
                )
            rclpy.spin_once(node, timeout_sec=0.1)

        assert node.live.robot1 is not None
        assert node.live.robot2 is not None
        assert node.live.gripper1 is not None
        assert node.live.gripper2 is not None

        current = np.empty(14, dtype=np.float64)
        current[0:6] = extract_arm(node.live.robot1)
        current[6] = extract_gripper(node.live.gripper1)
        current[7:13] = extract_arm(node.live.robot2)
        current[13] = extract_gripper(node.live.gripper2)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    root = zarr.open(str(args.zarr), mode="r")
    states = np.asarray(root["data/state"][:], dtype=np.float64)
    actions = np.asarray(root["data/action"][:], dtype=np.float64)
    episode_ends = np.asarray(
        root["meta/episode_ends"][:], dtype=np.int64
    )

    if states.ndim != 2 or states.shape[1] != 14:
        raise RuntimeError(f"Unexpected state shape: {states.shape}")
    if actions.shape != states.shape:
        raise RuntimeError(
            f"Action shape {actions.shape} does not match state shape {states.shape}"
        )

    train_arms = states[:, ARM_INDICES]
    live_arms = current[ARM_INDICES]

    # Normalize each joint by its demonstrated range so one joint cannot dominate.
    ranges = np.ptp(train_arms, axis=0)
    ranges = np.maximum(ranges, 1e-3)
    normalized_error = (train_arms - live_arms[None, :]) / ranges[None, :]
    distances = np.sqrt(np.mean(normalized_error ** 2, axis=1))

    order = np.argsort(distances)
    k = min(args.neighbors, len(order))
    nearest = order[:k]

    left_state = states[:, 13]
    left_action = actions[:, 13]

    print()
    print("LIVE STATE")
    print("-" * 96)
    print(
        "GUI Right / robot1 arm: "
        + np.array2string(current[0:6], precision=6, separator=", ")
    )
    print(f"GUI Right gripper: {current[6]:.6f}")
    print(
        "GUI Left  / robot2 arm: "
        + np.array2string(current[7:13], precision=6, separator=", ")
    )
    print(f"GUI Left gripper:  {current[13]:.6f}")
    print()

    outside = (
        (live_arms < train_arms.min(axis=0))
        | (live_arms > train_arms.max(axis=0))
    )
    print(
        "Live arm joints outside demonstrated min/max: "
        f"{np.flatnonzero(outside).tolist()}"
    )
    print(
        f"Nearest normalized arm-pose distance: {distances[nearest[0]]:.6f}"
    )
    print()

    print("TOP NEAREST DEMONSTRATION STATES")
    print("-" * 96)
    print(
        f"{'rank':>4} {'episode':>7} {'frame':>7} {'time(s)':>8} "
        f"{'distance':>10} {'L state':>9} {'L action':>9} "
        f"{'close in':>10}"
    )
    print("-" * 96)

    close_delays: list[float] = []
    closed_now = 0
    future_within_05 = 0
    future_within_10 = 0
    future_within_20 = 0

    for rank, index in enumerate(nearest, start=1):
        episode, start, end = episode_bounds(episode_ends, int(index))
        frame = int(index) - start
        episode_time = frame / args.demo_rate_hz
        crossing = future_crossing(left_action, int(index), end)

        if left_action[index] >= 0.5:
            closed_now += 1

        if crossing is None:
            close_text = "never"
        else:
            delay = crossing / args.demo_rate_hz
            close_delays.append(delay)
            close_text = f"{delay:.3f}s"
            if delay <= 0.5:
                future_within_05 += 1
            if delay <= 1.0:
                future_within_10 += 1
            if delay <= 2.0:
                future_within_20 += 1

        print(
            f"{rank:4d} {episode:7d} {frame:7d} {episode_time:8.3f} "
            f"{distances[index]:10.6f} {left_state[index]:9.4f} "
            f"{left_action[index]:9.4f} {close_text:>10}"
        )

    print("-" * 96)
    print()
    print("SUMMARY")
    print("-" * 96)
    print(
        f"Nearest neighbors already commanding a closed left gripper: "
        f"{closed_now}/{k}"
    )
    print(
        f"Neighbors reaching left-gripper >= 0.5 within 0.5 s: "
        f"{future_within_05}/{k}"
    )
    print(
        f"Neighbors reaching left-gripper >= 0.5 within 1.0 s: "
        f"{future_within_10}/{k}"
    )
    print(
        f"Neighbors reaching left-gripper >= 0.5 within 2.0 s: "
        f"{future_within_20}/{k}"
    )

    if close_delays:
        delays = np.asarray(close_delays)
        print(
            "Future closure delay among neighbors that eventually close "
            f"(median/min/max): {np.median(delays):.3f} / "
            f"{delays.min():.3f} / {delays.max():.3f} s"
        )

    print()
    print("INTERPRETATION GUIDE")
    print("-" * 96)
    print(
        "• Mostly open neighbors with closure still far ahead: the deployed "
        "arms have not reached the demonstrated grasp phase yet."
    )
    print(
        "• Neighbors close immediately, but the checkpoint predicts ~0 live: "
        "the rollout is at a demonstrated grasp pose but the policy is failing "
        "to trigger the gripper under the live visual observation."
    )
    print(
        "• Large nearest-pose distance or out-of-range joints: the rollout has "
        "drifted away from the demonstrated state distribution."
    )
    print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
