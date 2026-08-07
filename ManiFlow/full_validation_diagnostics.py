#!/usr/bin/env python3
"""
Run ManiFlow inference over every usable window in the two held-out
validation episodes and report per-dimension errors and worst cases.

No robot commands are created or published.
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
OUTPUT_CSV = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/outputs/"
    "cable_train_fixed/validation_worst_errors.csv"
)

LABELS = [
    "robot1_shoulder_pan",
    "robot1_shoulder_lift",
    "robot1_elbow",
    "robot1_wrist_1",
    "robot1_wrist_2",
    "robot1_wrist_3",
    "gripper1",
    "robot2_shoulder_pan",
    "robot2_shoulder_lift",
    "robot2_elbow",
    "robot2_wrist_1",
    "robot2_wrist_2",
    "robot2_wrist_3",
    "gripper2",
]

ARM_INDICES = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER_INDICES = [6, 13]


def find_workspace_class():
    module = importlib.import_module(
        "maniflow.workspace.train_maniflow_robotwin_workspace"
    )
    candidates = [
        obj for obj in vars(module).values()
        if inspect.isclass(obj)
        and obj.__module__ == module.__name__
        and hasattr(obj, "load_payload")
        and hasattr(obj, "create_from_checkpoint")
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one workspace class, found "
            f"{[c.__name__ for c in candidates]}"
        )
    return candidates[0]


def load_policy(device):
    payload = torch.load(
        CHECKPOINT,
        pickle_module=dill,
        map_location="cpu",
    )
    workspace_cls = find_workspace_class()
    workspace = workspace_cls(payload["cfg"])
    excluded = tuple(
        key for key in payload["state_dicts"]
        if key not in {"model", "ema_model"}
    )
    workspace.load_payload(
        payload,
        exclude_keys=excluded,
        include_keys=(),
    )
    policy = (
        workspace.ema_model
        if workspace.ema_model is not None
        else workspace.model
    )
    policy.to(device)
    policy.eval()
    return policy


def main():
    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Loading policy...")
    policy = load_policy(device)

    root = zarr.open(str(ZARR_PATH), mode="r")
    pc = root["data/point_cloud"]
    state = root["data/state"]
    action = root["data/action"]

    episode_ends = np.asarray(
        root["meta/episode_ends"][:],
        dtype=np.int64,
    )
    episode_starts = np.concatenate(([0], episode_ends[:-1]))

    val_mask = get_val_mask(
        n_episodes=len(episode_ends),
        val_ratio=0.02,
        seed=0,
    )
    val_episodes = np.flatnonzero(val_mask)
    print("Validation episodes:", val_episodes.tolist())

    all_dataset_actions = np.asarray(action[:], dtype=np.float32)
    demonstrated_min = all_dataset_actions.min(axis=0)
    demonstrated_max = all_dataset_actions.max(axis=0)

    per_dim_abs_errors = [[] for _ in range(14)]
    per_dim_first_jumps = [[] for _ in range(14)]
    per_dim_consecutive = [[] for _ in range(14)]
    per_dim_range_violations = [[] for _ in range(14)]

    worst_rows = []
    inference_times = []
    window_count = 0
    prediction_value_count = 0

    total_windows = sum(
        max(0, int(episode_ends[e] - episode_starts[e] - 15))
        for e in val_episodes
    )
    print("Total usable windows:", total_windows)

    for episode in val_episodes:
        episode_start = int(episode_starts[episode])
        episode_end = int(episode_ends[episode])
        last_start = episode_end - 16

        for start in range(episode_start, last_start + 1):
            pc_np = np.asarray(
                pc[start:start + 2],
                dtype=np.float32,
            )[None, ...]
            state_np = np.asarray(
                state[start:start + 2],
                dtype=np.float32,
            )[None, ...]

            obs = {
                "point_cloud": torch.from_numpy(pc_np).to(device),
                "agent_pos": torch.from_numpy(state_np).to(device),
            }

            seed = 100000 + window_count
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            with torch.inference_mode():
                result = policy.predict_action(obs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inference_times.append(time.perf_counter() - t0)

            prediction = (
                result["action"][0]
                .detach()
                .cpu()
                .numpy()
            )
            target = np.asarray(
                action[start + 1:start + 1 + prediction.shape[0]],
                dtype=np.float32,
            )

            if prediction.shape != target.shape:
                raise RuntimeError(
                    f"Shape mismatch at frame {start}: "
                    f"{prediction.shape} vs {target.shape}"
                )
            if not np.isfinite(prediction).all():
                raise RuntimeError(
                    f"Non-finite prediction at frame {start}"
                )

            abs_error = np.abs(prediction - target)
            first_jump = np.abs(prediction[0] - state_np[0, -1])
            consecutive = np.abs(np.diff(prediction, axis=0))

            below = np.maximum(
                demonstrated_min[None, :] - prediction,
                0.0,
            )
            above = np.maximum(
                prediction - demonstrated_max[None, :],
                0.0,
            )
            violations = np.maximum(below, above)

            for dim in range(14):
                per_dim_abs_errors[dim].append(
                    abs_error[:, dim]
                )
                per_dim_first_jumps[dim].append(
                    np.asarray([first_jump[dim]])
                )
                per_dim_consecutive[dim].append(
                    consecutive[:, dim]
                )
                per_dim_range_violations[dim].append(
                    violations[:, dim]
                )

            flat_indices = np.argpartition(
                abs_error.reshape(-1),
                -3,
            )[-3:]
            for flat_index in flat_indices:
                step, dim = np.unravel_index(
                    flat_index,
                    abs_error.shape,
                )
                worst_rows.append({
                    "episode": int(episode),
                    "observation_start_frame": int(start),
                    "prediction_step": int(step),
                    "dimension": int(dim),
                    "label": LABELS[dim],
                    "prediction": float(prediction[step, dim]),
                    "target": float(target[step, dim]),
                    "absolute_error": float(abs_error[step, dim]),
                })

            prediction_value_count += prediction.size
            window_count += 1

            if window_count % 50 == 0 or window_count == total_windows:
                print(
                    f"Processed {window_count}/{total_windows} windows"
                )

    worst_rows.sort(
        key=lambda row: row["absolute_error"],
        reverse=True,
    )
    worst_rows = worst_rows[:20]

    print("\n" + "=" * 112)
    print("PER-DIMENSION SUMMARY")
    print("=" * 112)
    print(
        f"{'dim':>3}  {'label':<24} "
        f"{'MAE':>10} {'max_err':>10} "
        f"{'max_1st_jump':>13} {'max_step_change':>15} "
        f"{'range_count':>12} {'max_range_over':>14}"
    )

    all_errors = []
    all_jumps = []
    all_changes = []
    all_violations = []

    for dim in range(14):
        errors = np.concatenate(per_dim_abs_errors[dim])
        jumps = np.concatenate(per_dim_first_jumps[dim])
        changes = np.concatenate(per_dim_consecutive[dim])
        violations = np.concatenate(
            per_dim_range_violations[dim]
        )

        all_errors.append(errors)
        all_jumps.append(jumps)
        all_changes.append(changes)
        all_violations.append(violations)

        print(
            f"{dim:3d}  {LABELS[dim]:<24} "
            f"{errors.mean():10.6f} {errors.max():10.6f} "
            f"{jumps.max():13.6f} {changes.max():15.6f} "
            f"{np.count_nonzero(violations):12d} "
            f"{violations.max():14.6f}"
        )

    all_errors_matrix = np.stack(all_errors, axis=1)
    all_jumps_matrix = np.stack(all_jumps, axis=1)
    all_changes_matrix = np.stack(all_changes, axis=1)
    all_violations_matrix = np.stack(all_violations, axis=1)

    arm_errors = all_errors_matrix[:, ARM_INDICES]
    gripper_errors = all_errors_matrix[:, GRIPPER_INDICES]

    print("\n" + "=" * 112)
    print("GLOBAL SUMMARY")
    print("=" * 112)
    print("Windows tested:", window_count)
    print("Prediction values tested:", prediction_value_count)
    print("All predictions finite: True")
    print("Overall MAE:", float(all_errors_matrix.mean()))
    print("Arm-joint MAE:", float(arm_errors.mean()))
    print("Gripper MAE:", float(gripper_errors.mean()))
    print(
        "Maximum absolute error:",
        float(all_errors_matrix.max()),
    )
    print(
        "Mean absolute first-action jump:",
        float(all_jumps_matrix.mean()),
    )
    print(
        "Maximum absolute first-action jump:",
        float(all_jumps_matrix.max()),
    )
    print(
        "Mean consecutive-action change:",
        float(all_changes_matrix.mean()),
    )
    print(
        "Maximum consecutive-action change:",
        float(all_changes_matrix.max()),
    )
    print(
        "Range violations:",
        int(np.count_nonzero(all_violations_matrix)),
        "/",
        int(all_violations_matrix.size),
    )
    print(
        "Largest range violation:",
        float(all_violations_matrix.max()),
    )
    print(
        "Mean inference time:",
        float(np.mean(inference_times)),
        "seconds",
    )
    print(
        "Median inference time:",
        float(np.median(inference_times)),
        "seconds",
    )

    print("\nTOP 20 ABSOLUTE ERRORS")
    for row in worst_rows:
        print(
            f"episode={row['episode']:2d}, "
            f"frame={row['observation_start_frame']:5d}, "
            f"step={row['prediction_step']:2d}, "
            f"dim={row['dimension']:2d} "
            f"({row['label']}), "
            f"pred={row['prediction']:.6f}, "
            f"target={row['target']:.6f}, "
            f"error={row['absolute_error']:.6f}"
        )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w") as f:
        f.write(
            "rank,episode,observation_start_frame,"
            "prediction_step,dimension,label,prediction,"
            "target,absolute_error\n"
        )
        for rank, row in enumerate(worst_rows, start=1):
            f.write(
                f"{rank},{row['episode']},"
                f"{row['observation_start_frame']},"
                f"{row['prediction_step']},"
                f"{row['dimension']},{row['label']},"
                f"{row['prediction']},{row['target']},"
                f"{row['absolute_error']}\n"
            )

    print("\nSaved worst-error table to:")
    print(OUTPUT_CSV)
    print("\nNo robot commands were sent.")


if __name__ == "__main__":
    main()
