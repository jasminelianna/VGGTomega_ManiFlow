#!/usr/bin/env python3
"""
Offline visual-sensitivity diagnostic for the trained ManiFlow cable policy.

For held-out windows, run three predictions with the SAME flow/noise seed:
  1) baseline: correct point cloud + correct robot state
  2) visual swap: unrelated point cloud + original robot state
  3) state swap: original point cloud + unrelated robot state

If visual-swap predictions barely change while state-swap predictions change a
lot, the policy is probably relying mainly on proprioception rather than vision.

This script is offline only and creates no ROS publishers or robot commands.
"""

import importlib
import inspect
import time
from pathlib import Path

import dill
import numpy as np
import torch
import zarr

from maniflow.common.sampler import get_val_mask


CHECKPOINT = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/outputs/"
    "cable_train_fixed/checkpoints/epoch99_final.ckpt"
)
ZARR_PATH = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/cable_disentangle.zarr"
)
WINDOWS_PER_EPISODE = 8
ARM_INDICES = np.asarray(
    [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12],
    dtype=np.int64,
)
GRIPPER_INDICES = np.asarray([6, 13], dtype=np.int64)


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
            "Expected one workspace class, found "
            f"{[candidate.__name__ for candidate in candidates]}"
        )
    return candidates[0]


def load_policy(device):
    payload = torch.load(
        CHECKPOINT,
        pickle_module=dill,
        map_location="cpu",
    )
    workspace_class = find_workspace_class()
    workspace = workspace_class(payload["cfg"])

    excluded = tuple(
        key
        for key in payload["state_dicts"]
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
    return workspace, policy


def predict(policy, point_cloud, state, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()

    observation = {
        "point_cloud": torch.from_numpy(point_cloud[None]).to(device),
        "agent_pos": torch.from_numpy(state[None]).to(device),
    }

    start = time.perf_counter()
    with torch.inference_mode():
        result = policy.predict_action(observation)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    action = result["action"][0].detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(action).all():
        raise RuntimeError("Prediction contains NaN or infinity.")
    return action, elapsed


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)
    if not ZARR_PATH.exists():
        raise FileNotFoundError(ZARR_PATH)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("=" * 78)
    print("MANIFLOW VISUAL-SENSITIVITY TEST")
    print("Offline only: no ROS publishers and no robot commands.")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("=" * 78)

    workspace, policy = load_policy(device)
    print("Using EMA:", getattr(workspace, "ema_model", None) is not None)

    root = zarr.open(str(ZARR_PATH), mode="r")
    point_cloud = root["data/point_cloud"]
    state = root["data/state"]
    episode_ends = np.asarray(root["meta/episode_ends"][:], dtype=np.int64)
    episode_starts = np.concatenate(([0], episode_ends[:-1]))

    val_mask = get_val_mask(
        n_episodes=len(episode_ends),
        val_ratio=0.02,
        seed=0,
    )
    val_episodes = np.flatnonzero(val_mask)
    print("Validation episodes:", val_episodes.tolist())

    rng = np.random.default_rng(2026)

    visual_full = []
    visual_first = []
    visual_arm_first = []
    visual_gripper_first = []

    state_full = []
    state_first = []
    state_arm_first = []
    state_gripper_first = []

    repeat_full = []
    inference_times = []
    tested = 0

    for episode in val_episodes:
        episode_start = int(episode_starts[episode])
        episode_end = int(episode_ends[episode])
        last_start = episode_end - 16

        starts = np.unique(
            np.linspace(
                episode_start,
                last_start,
                num=WINDOWS_PER_EPISODE,
                dtype=np.int64,
            )
        )

        for start in starts:
            pc_original = np.asarray(
                point_cloud[start:start + 2],
                dtype=np.float32,
            )
            state_original = np.asarray(
                state[start:start + 2],
                dtype=np.float32,
            )

            # Choose an unrelated window from a different episode.
            candidate_episodes = [
                index
                for index in range(len(episode_ends))
                if index != episode
                and int(episode_ends[index] - episode_starts[index]) >= 16
            ]
            swap_episode = int(rng.choice(candidate_episodes))
            swap_start_min = int(episode_starts[swap_episode])
            swap_start_max = int(episode_ends[swap_episode]) - 2
            swap_start = int(rng.integers(swap_start_min, swap_start_max + 1))

            pc_swapped = np.asarray(
                point_cloud[swap_start:swap_start + 2],
                dtype=np.float32,
            )
            state_swapped = np.asarray(
                state[swap_start:swap_start + 2],
                dtype=np.float32,
            )

            seed = 50000 + tested
            baseline, t0 = predict(
                policy, pc_original, state_original, seed, device
            )
            repeat, t1 = predict(
                policy, pc_original, state_original, seed, device
            )
            visual_swap, t2 = predict(
                policy, pc_swapped, state_original, seed, device
            )
            state_swap, t3 = predict(
                policy, pc_original, state_swapped, seed, device
            )
            inference_times.extend([t0, t1, t2, t3])

            repeat_delta = np.abs(baseline - repeat)
            visual_delta = np.abs(baseline - visual_swap)
            state_delta = np.abs(baseline - state_swap)

            repeat_full.append(float(repeat_delta.mean()))

            visual_full.append(float(visual_delta.mean()))
            visual_first.append(float(visual_delta[0].mean()))
            visual_arm_first.append(
                float(visual_delta[0, ARM_INDICES].mean())
            )
            visual_gripper_first.append(
                float(visual_delta[0, GRIPPER_INDICES].mean())
            )

            state_full.append(float(state_delta.mean()))
            state_first.append(float(state_delta[0].mean()))
            state_arm_first.append(
                float(state_delta[0, ARM_INDICES].mean())
            )
            state_gripper_first.append(
                float(state_delta[0, GRIPPER_INDICES].mean())
            )

            tested += 1
            print(
                f"window {tested:02d}: "
                f"visual-swap first-arm delta="
                f"{visual_arm_first[-1]:.6f}, "
                f"state-swap first-arm delta="
                f"{state_arm_first[-1]:.6f}"
            )

    visual_full_mean = float(np.mean(visual_full))
    state_full_mean = float(np.mean(state_full))
    visual_first_mean = float(np.mean(visual_first))
    state_first_mean = float(np.mean(state_first))

    ratio_full = visual_full_mean / max(state_full_mean, 1e-12)
    ratio_first = visual_first_mean / max(state_first_mean, 1e-12)

    print("\n" + "=" * 78)
    print("VISUAL-SENSITIVITY SUMMARY")
    print("=" * 78)
    print("Windows tested:", tested)
    print("Repeatability check MAE (same input, same seed):", np.mean(repeat_full))
    print("\nCorrect state, unrelated point cloud:")
    print("  Full action-sequence MAE vs baseline:", visual_full_mean)
    print("  First-action MAE vs baseline:", visual_first_mean)
    print("  First-action arm MAE:", float(np.mean(visual_arm_first)))
    print("  First-action gripper MAE:", float(np.mean(visual_gripper_first)))

    print("\nCorrect point cloud, unrelated state:")
    print("  Full action-sequence MAE vs baseline:", state_full_mean)
    print("  First-action MAE vs baseline:", state_first_mean)
    print("  First-action arm MAE:", float(np.mean(state_arm_first)))
    print("  First-action gripper MAE:", float(np.mean(state_gripper_first)))

    print("\nVisual/state sensitivity ratio:")
    print("  Full sequence ratio:", ratio_full)
    print("  First action ratio:", ratio_first)

    print("\nMedian inference time:", float(np.median(inference_times)), "seconds")

    if ratio_first < 0.10:
        conclusion = (
            "STRONG WARNING: predictions changed much less for vision swaps "
            "than for state swaps. The policy may be relying mainly on "
            "proprioception. Do not enable autonomous robot commands yet."
        )
    elif ratio_first < 0.30:
        conclusion = (
            "CAUTION: the policy responds to vision, but considerably less "
            "than to robot state. Proceed only with guarded baseline tests."
        )
    else:
        conclusion = (
            "ENCOURAGING: the policy shows measurable sensitivity to visual "
            "input. This still does not prove task success or safety."
        )

    print("\nInterpretation:")
    print(conclusion)
    print("\nNo robot commands were sent.")


if __name__ == "__main__":
    main()
