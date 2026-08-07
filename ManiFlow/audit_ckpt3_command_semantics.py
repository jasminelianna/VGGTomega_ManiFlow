#!/usr/bin/env python3

import inspect

import numpy as np

import deploy_fps512_rgb_vggt_ckpt3 as deploy


EXPECTED_ARM_INDICES = [
    0, 1, 2, 3, 4, 5,
    7, 8, 9, 10, 11, 12,
]

EXPECTED_LEFT_NAMES = [
    "left_shoulder_pan",
    "left_shoulder_lift",
    "left_elbow",
    "left_wrist_1",
    "left_wrist_2",
    "left_wrist_3",
    "left_gripper",
]

EXPECTED_RIGHT_NAMES = [
    "right_shoulder_pan",
    "right_shoulder_lift",
    "right_elbow",
    "right_wrist_1",
    "right_wrist_2",
    "right_wrist_3",
    "right_gripper",
]


def compact(source: str) -> str:
    return "".join(source.split())


def require(condition: bool, message: str):
    if not condition:
        raise RuntimeError(message)


def main():
    print("========== CONSTANT MAPPING ==========")

    require(
        deploy.MODEL_ARM_INDICES.tolist() == EXPECTED_ARM_INDICES,
        f"Wrong MODEL_ARM_INDICES: {deploy.MODEL_ARM_INDICES.tolist()}",
    )
    require(
        deploy.LEFT_COMMAND_NAMES == EXPECTED_LEFT_NAMES,
        "Left command names do not match",
    )
    require(
        deploy.RIGHT_COMMAND_NAMES == EXPECTED_RIGHT_NAMES,
        "Right command names do not match",
    )

    print("PASS: model arm indices")
    print("PASS: left command names")
    print("PASS: right command names")

    print()
    print("========== LIVE STATE ORDER ==========")

    collect_source = compact(
        inspect.getsource(
            deploy.ManiFlowDeployNode.collect_latest_observation
        )
    )

    require(
        "state=np.concatenate([right_arm,[right_gripper],"
        "left_arm,[left_gripper]" in collect_source,
        "Live state is not assembled as "
        "[right arm, right gripper, left arm, left gripper]",
    )

    print(
        "PASS: live state order is "
        "[right arm, right gripper, left arm, left gripper]"
    )

    print()
    print("========== ABSOLUTE ACTION SEMANTICS ==========")

    inference_source = compact(
        inspect.getsource(
            deploy.ManiFlowDeployNode.run_inference_worker
        )
    )

    direct_absolute = (
        "raw_arm_step="
        "model_target[MODEL_ARM_INDICES]-"
        "raw_previous[MODEL_ARM_INDICES]"
        in inference_source
    )

    staged_absolute = (
        "raw_step=model_target-raw_previous"
        in inference_source
        and
        "raw_arm_step=raw_step[MODEL_ARM_INDICES]"
        in inference_source
    )

    require(
        direct_absolute or staged_absolute,
        "Arm actions are not implemented as differences between "
        "successive absolute targets",
    )

    require(
        "proposed_right_gripper=float("
        "np.clip(model_right,0.0,1.0))"
        in inference_source,
        "Right gripper is not treated as an absolute target",
    )

    require(
        "proposed_left_gripper=float("
        "np.clip(model_left,0.0,1.0))"
        in inference_source,
        "Left gripper is not treated as an absolute target",
    )

    require(
        "raw_previous=model_target.copy()"
        in inference_source,
        "Previous absolute target is not updated correctly",
    )

    forbidden = [
        "safe_previous[6]+model_right",
        "safe_previous[13]+model_left",
        "raw_previous=raw_previous+model_target",
    ]

    remaining = [
        item for item in forbidden
        if item in inference_source
    ]

    require(
        not remaining,
        "Old delta-action logic remains: " + ", ".join(remaining),
    )

    print(
        "PASS: absolute arm implementation:",
        "direct" if direct_absolute else "staged raw_step",
    )
    print("PASS: right gripper is an absolute target")
    print("PASS: left gripper is an absolute target")
    print("PASS: old checkpoint #2 delta accumulation is absent")

    print()
    print("========== 14-D COMMAND ORDER ==========")

    # Build a synthetic trajectory without constructing a ROS node,
    # loading a neural network, using CUDA, or contacting the robots.
    node = object.__new__(deploy.ManiFlowDeployNode)
    node.point_period_s = 0.10

    target_chunk = np.stack(
        [
            np.arange(14, dtype=np.float32) + 100.0 * index
            for index in range(3)
        ],
        axis=0,
    )

    goal, metadata = deploy.ManiFlowDeployNode.build_goal(
        node,
        target_chunk=target_chunk,
        source_state=np.zeros(14, dtype=np.float32),
        cycle=1,
        inference_s=0.0,
    )

    expected_names = EXPECTED_LEFT_NAMES + EXPECTED_RIGHT_NAMES

    require(
        list(goal.trajectory.joint_names) == expected_names,
        "Trajectory joint-name order is wrong",
    )

    for index, target in enumerate(target_chunk):
        expected_positions = np.concatenate(
            [
                target[7:13],
                target[13:14],
                target[0:6],
                target[6:7],
            ]
        )

        actual_positions = np.asarray(
            goal.trajectory.points[index].positions,
            dtype=np.float32,
        )

        require(
            np.array_equal(actual_positions, expected_positions),
            f"Trajectory point {index + 1} has incorrect 14-D mapping",
        )

        duration = goal.trajectory.points[index].time_from_start
        actual_time = duration.sec + duration.nanosec / 1e9
        expected_time = (index + 1) * 0.10

        require(
            abs(actual_time - expected_time) < 1e-9,
            f"Trajectory point {index + 1} timestamp is wrong",
        )

    require(
        metadata["chunk_steps"] == 3,
        "Chunk metadata length is wrong",
    )

    print("PASS: action-server order is left group then right group")
    print("PASS: all 14 model dimensions map correctly")
    print("PASS: trajectory timestamps are 0.1, 0.2 and 0.3 seconds")

    print()
    print("=" * 76)
    print("CKPT3 ABSOLUTE-ACTION AND COMMAND-MAPPING AUDIT PASSED")
    print("=" * 76)


if __name__ == "__main__":
    main()
