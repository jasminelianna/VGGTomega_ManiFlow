#!/usr/bin/env python3
"""
Audit ManiFlow gripper training data before enabling autonomous gripper commands.

Expected state/action order:
  0:6   robot1 / GUI Right arm
  6     gripper1 / GUI Right gripper
  7:13  robot2 / GUI Left arm
  13    gripper2 / GUI Left gripper

This script is READ-ONLY. It does not use ROS and cannot move the robots.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import zarr


RIGHT_GRIPPER_INDEX = 6
LEFT_GRIPPER_INDEX = 13

GRIPPERS = {
    "GUI Right / gripper1": RIGHT_GRIPPER_INDEX,
    "GUI Left / gripper2": LEFT_GRIPPER_INDEX,
}


def get_array(root, path: str) -> np.ndarray:
    try:
        return np.asarray(root[path][:], dtype=np.float64)
    except Exception as exc:
        raise RuntimeError(f"Could not read Zarr array {path!r}: {exc}") from exc


def episode_slices(episode_ends: np.ndarray, total: int):
    start = 0
    for episode_id, raw_end in enumerate(episode_ends):
        end = int(raw_end)
        if not (start < end <= total):
            raise RuntimeError(
                f"Invalid episode end {end} for episode {episode_id}; "
                f"previous end={start}, total={total}"
            )
        yield episode_id, slice(start, end)
        start = end

    if start != total:
        raise RuntimeError(
            f"Final episode end is {start}, but dataset length is {total}"
        )


def fmt_quantiles(values: np.ndarray) -> str:
    qs = np.quantile(values, [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0])
    labels = ["min", "p01", "p05", "p50", "p95", "p99", "max"]
    return "\n".join(
        f"    {label:>3}: {value:.8f}"
        for label, value in zip(labels, qs)
    )


def classify_signal(values: np.ndarray) -> str:
    rounded_3 = np.unique(np.round(values, 3))
    near_zero = np.mean(np.abs(values) <= 0.05)
    near_one = np.mean(np.abs(values - 1.0) <= 0.05)
    middle = 1.0 - near_zero - near_one

    if len(rounded_3) <= 5 and middle < 0.02:
        return "mostly discrete/binary"
    if middle < 0.10:
        return "mostly endpoint-valued with short transitions"
    return "continuous/analog"


def threshold_transitions(values: np.ndarray, threshold: float = 0.5):
    high = values >= threshold
    rising = np.flatnonzero((~high[:-1]) & high[1:]) + 1
    falling = np.flatnonzero(high[:-1] & (~high[1:])) + 1
    return rising, falling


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
    parser.add_argument(
        "--rate-hz",
        type=float,
        default=29.339,
        help="Approximate accepted demonstration rate for timing estimates.",
    )
    args = parser.parse_args()

    if not args.zarr.exists():
        raise FileNotFoundError(args.zarr)

    if args.rate_hz <= 0:
        raise ValueError("--rate-hz must be positive")

    root = zarr.open(str(args.zarr), mode="r")
    state = get_array(root, "data/state")
    action = get_array(root, "data/action")
    episode_ends = get_array(root, "meta/episode_ends").astype(np.int64)

    if state.ndim != 2 or state.shape[1] != 14:
        raise RuntimeError(f"Expected state shape (N, 14), got {state.shape}")
    if action.shape != state.shape:
        raise RuntimeError(
            f"Expected action shape {state.shape}, got {action.shape}"
        )
    if len(episode_ends) == 0:
        raise RuntimeError("No episodes found")

    print("=" * 88)
    print("MANIFLOW GRIPPER TRAINING-DATA AUDIT — READ ONLY")
    print("=" * 88)
    print(f"Zarr: {args.zarr}")
    print(f"State shape: {state.shape}")
    print(f"Action shape: {action.shape}")
    print(f"Episodes: {len(episode_ends)}")
    print(f"Timing estimate: {args.rate_hz:.3f} Hz")
    print()
    print("Expected encoding:")
    print("  index  6 = GUI Right / gripper1")
    print("  index 13 = GUI Left  / gripper2")
    print()

    all_ok = True

    # Validate the converter's action[t] = next measured state convention.
    prediction_errors = {name: [] for name in GRIPPERS}
    for _, slc in episode_slices(episode_ends, len(state)):
        start, end = slc.start, slc.stop
        if end - start >= 2:
            for name, idx in GRIPPERS.items():
                prediction_errors[name].append(
                    np.abs(action[start:end - 1, idx] - state[start + 1:end, idx])
                )

    print("NEXT-STATE ACTION ALIGNMENT")
    print("-" * 88)
    for name, pieces in prediction_errors.items():
        if pieces:
            errors = np.concatenate(pieces)
            print(
                f"{name}: mean |action[t]-state[t+1]|="
                f"{errors.mean():.10f}, max={errors.max():.10f}"
            )
            if errors.max() > 1e-4:
                all_ok = False
                print("  WARNING: alignment error is larger than expected.")
    print()

    for name, idx in GRIPPERS.items():
        s = state[:, idx]
        a = action[:, idx]
        delta = a - s

        print("=" * 88)
        print(name)
        print("=" * 88)
        print(f"Signal classification: {classify_signal(a)}")
        print()
        print("STATE distribution:")
        print(fmt_quantiles(s))
        print()
        print("ACTION distribution:")
        print(fmt_quantiles(a))
        print()
        print("Per-sample action minus current-state distribution:")
        print(fmt_quantiles(delta))
        print()
        print("Absolute per-sample delta:")
        print(fmt_quantiles(np.abs(delta)))

        out_of_unit = np.flatnonzero((a < -0.05) | (a > 1.05))
        print()
        print(
            f"Actions outside loose physical range [-0.05, 1.05]: "
            f"{len(out_of_unit)} / {len(a)}"
        )

        rounded = np.unique(np.round(a, 3))
        print(f"Unique action values after rounding to 0.001: {len(rounded)}")
        if len(rounded) <= 30:
            print("Rounded values:", rounded.tolist())
        else:
            print(
                "First/last rounded values:",
                rounded[:10].tolist(),
                "...",
                rounded[-10:].tolist(),
            )

        episode_initial = []
        episode_final = []
        rising_episodes = []
        falling_episodes = []
        first_rising_times = []
        first_falling_times = []
        max_episode_step = []

        for episode_id, slc in episode_slices(episode_ends, len(action)):
            values = action[slc, idx]
            episode_initial.append(values[0])
            episode_final.append(values[-1])

            rising, falling = threshold_transitions(values)
            if len(rising):
                rising_episodes.append(episode_id)
                first_rising_times.append(rising[0] / args.rate_hz)
            if len(falling):
                falling_episodes.append(episode_id)
                first_falling_times.append(falling[0] / args.rate_hz)

            if len(values) >= 2:
                max_episode_step.append(np.max(np.abs(np.diff(values))))

        episode_initial = np.asarray(episode_initial)
        episode_final = np.asarray(episode_final)

        print()
        print("EPISODE-LEVEL BEHAVIOR")
        print("-" * 88)
        print(
            f"Initial value median/min/max: "
            f"{np.median(episode_initial):.6f} / "
            f"{episode_initial.min():.6f} / {episode_initial.max():.6f}"
        )
        print(
            f"Final value median/min/max:   "
            f"{np.median(episode_final):.6f} / "
            f"{episode_final.min():.6f} / {episode_final.max():.6f}"
        )
        print(
            f"Episodes with low→high crossing of 0.5: "
            f"{len(rising_episodes)} / {len(episode_ends)}"
        )
        print(
            f"Episodes with high→low crossing of 0.5: "
            f"{len(falling_episodes)} / {len(episode_ends)}"
        )

        if first_rising_times:
            times = np.asarray(first_rising_times)
            print(
                "First low→high crossing time median/min/max: "
                f"{np.median(times):.3f} / "
                f"{times.min():.3f} / {times.max():.3f} s"
            )

        if first_falling_times:
            times = np.asarray(first_falling_times)
            print(
                "First high→low crossing time median/min/max: "
                f"{np.median(times):.3f} / "
                f"{times.min():.3f} / {times.max():.3f} s"
            )

        if max_episode_step:
            values = np.asarray(max_episode_step)
            print(
                "Maximum within-episode one-sample step "
                "median/p95/max: "
                f"{np.median(values):.6f} / "
                f"{np.quantile(values, 0.95):.6f} / "
                f"{values.max():.6f}"
            )

        print()

    print("=" * 88)
    print("AUDIT INTERPRETATION")
    print("=" * 88)
    if all_ok:
        print("PASS: action columns follow the expected next-state convention.")
    else:
        print("WARNING: action/state alignment needs investigation.")

    print(
        "This audit does not command the robots. Use its ranges and transition "
        "statistics to configure the Phase V5 controller without hard-coding "
        "when the gripper should close."
    )
    print("=" * 88)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
