from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from act_cable_safety import AbsoluteActionSafetyGate
from act_cable_temporal_aggregation import TemporalActionAggregator


EPISODE = Path(
    "/media/cartin/T7 Shield/act_cable_hdf5_abs/"
    "episode_0.hdf5"
)

SAFETY_CONFIG = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "act_deployment_safety_config.json"
)

REPORT = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "phase8e_offline_shadow_audit.json"
)

LOG = Path(
    "/home/cartin/workspaces/ACT_Cable/pilot/"
    "phase8e_episode0_shadow.npz"
)

CHUNK_SIZE = 60


with h5py.File(EPISODE, "r") as file:
    qpos = np.asarray(
        file["observations/qpos"][:],
        dtype=np.float64,
    )
    actions = np.asarray(
        file["action"][:],
        dtype=np.float64,
    )
    timestamps = np.asarray(
        file["timestamp_ns"][:],
        dtype=np.int64,
    )

if qpos.shape != actions.shape:
    raise RuntimeError(
        f"qpos/action mismatch: {qpos.shape} vs {actions.shape}"
    )

if qpos.shape[1] != 14:
    raise RuntimeError(f"Expected 14 dimensions, got {qpos.shape}")

if np.any(np.diff(timestamps) <= 0):
    raise RuntimeError("Timestamps are not increasing")

aggregator = TemporalActionAggregator(
    chunk_size=CHUNK_SIZE,
    action_dim=14,
    decay=0.01,
)

gate = AbsoluteActionSafetyGate(SAFETY_CONFIG)

aggregated_targets = []
safe_targets = []
prediction_counts = []
step_clipped_counts = []
envelope_clipped_counts = []

maximum_aggregation_error = 0.0
maximum_requested_step = 0.0
maximum_applied_step = 0.0

episode_length = len(actions)

for timestep in range(episode_length):
    valid_length = min(
        CHUNK_SIZE,
        episode_length - timestep,
    )

    chunk = np.empty(
        (CHUNK_SIZE, 14),
        dtype=np.float32,
    )

    chunk[:valid_length] = actions[
        timestep:timestep + valid_length
    ]

    # Padding is never selected for a valid current timestep,
    # but repeat the final action to keep the chunk finite.
    chunk[valid_length:] = actions[-1]

    aggregator.add_chunk(
        query_step=timestep,
        actions=chunk,
    )

    aggregated, temporal_metadata = (
        aggregator.action_for_step(timestep)
    )

    aggregation_error = float(
        np.max(
            np.abs(
                aggregated.astype(np.float64)
                - actions[timestep]
            )
        )
    )

    maximum_aggregation_error = max(
        maximum_aggregation_error,
        aggregation_error,
    )

    safe_target, safety_metadata = gate.filter(
        qpos[timestep],
        aggregated,
    )

    aggregated_targets.append(aggregated)
    safe_targets.append(safe_target)

    prediction_counts.append(
        temporal_metadata["prediction_count"]
    )

    step_clipped_counts.append(
        len(
            safety_metadata[
                "step_clipped_dimensions"
            ]
        )
    )

    envelope_clipped_counts.append(
        len(
            safety_metadata[
                "envelope_clipped_dimensions"
            ]
        )
    )

    maximum_requested_step = max(
        maximum_requested_step,
        safety_metadata["maximum_requested_step"],
    )

    maximum_applied_step = max(
        maximum_applied_step,
        safety_metadata["maximum_applied_step"],
    )

aggregated_targets = np.asarray(
    aggregated_targets,
    dtype=np.float64,
)

safe_targets = np.asarray(
    safe_targets,
    dtype=np.float64,
)

if maximum_aggregation_error > 1e-6:
    raise RuntimeError(
        f"Temporal aggregation mismatch: "
        f"{maximum_aggregation_error}"
    )

if not np.isfinite(safe_targets).all():
    raise RuntimeError("Safe targets contain NaN or Inf")

if sum(envelope_clipped_counts) != 0:
    raise RuntimeError(
        "Recorded actions unexpectedly exceeded the task envelope"
    )

applied_steps = np.abs(safe_targets - qpos)

if np.any(applied_steps > gate.max_step + 1e-12):
    raise RuntimeError("Safety step limit was exceeded")

LOG.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    LOG,
    timestamp_ns=timestamps,
    qpos=qpos,
    recorded_action=actions,
    aggregated_target=aggregated_targets,
    safe_target=safe_targets,
    prediction_count=np.asarray(prediction_counts),
)

report = {
    "status": "passed",
    "episode": 0,
    "sample_count": episode_length,
    "chunk_size": CHUNK_SIZE,
    "maximum_temporal_aggregation_error": (
        maximum_aggregation_error
    ),
    "maximum_overlapping_predictions": int(
        max(prediction_counts)
    ),
    "timesteps_with_step_clipping": int(
        np.count_nonzero(step_clipped_counts)
    ),
    "envelope_clipped_dimensions_total": int(
        sum(envelope_clipped_counts)
    ),
    "maximum_requested_step": (
        maximum_requested_step
    ),
    "maximum_applied_step": maximum_applied_step,
    "commands_enabled": False,
    "checkpoint_loaded": False,
    "gpu_used": False,
    "log_path": str(LOG),
}

REPORT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print()
print("========== PHASE 8E OFFLINE SHADOW PASSED ==========")
print(f"Episode samples:             {episode_length}")
print(f"Chunk size:                  {CHUNK_SIZE}")
print(
    f"Max aggregation error:       "
    f"{maximum_aggregation_error:.3e}"
)
print(
    f"Max overlapping predictions: "
    f"{max(prediction_counts)}"
)
print(
    f"Timesteps step-limited:      "
    f"{np.count_nonzero(step_clipped_counts)}"
)
print(
    f"Envelope clips:              "
    f"{sum(envelope_clipped_counts)}"
)
print(
    f"Maximum requested step:      "
    f"{maximum_requested_step:.6f}"
)
print(
    f"Maximum applied step:        "
    f"{maximum_applied_step:.6f}"
)
print("Checkpoint loaded:           no")
print("Robot commands enabled:      no")
print("GPU used:                    no")
print(f"Replay log:                  {LOG}")
print(f"Report:                      {REPORT}")
