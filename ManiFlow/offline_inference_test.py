#!/usr/bin/env python3

import importlib
import inspect
import time
from pathlib import Path

import dill
import numpy as np
import torch
import zarr


CHECKPOINT_PATH = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/outputs/"
    "cable_train_fixed/checkpoints/epoch99_final.ckpt"
)

ZARR_PATH = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/"
    "cable_disentangle.zarr"
)

OUTPUT_PATH = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/outputs/"
    "cable_train_fixed/offline_prediction_test.npz"
)

# Use two observations from the first demonstration.
# The first episode has 155 frames, so frames 100 and 101
# are safely inside the same episode.
START_FRAME = 100
OBSERVATION_STEPS = 2


def find_workspace_class():
    """Find the workspace class defined in the training module."""
    module = importlib.import_module(
        "maniflow.workspace.train_maniflow_robotwin_workspace"
    )

    candidates = []

    for _, obj in vars(module).items():
        if (
            inspect.isclass(obj)
            and obj.__module__ == module.__name__
            and hasattr(obj, "create_from_checkpoint")
            and hasattr(obj, "load_payload")
        ):
            candidates.append(obj)

    if len(candidates) != 1:
        names = [candidate.__name__ for candidate in candidates]
        raise RuntimeError(
            f"Expected one workspace class, found: {names}"
        )

    return candidates[0]


def main():
    print("=" * 70)
    print("ManiFlow offline inference test")
    print("=" * 70)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {CHECKPOINT_PATH}"
        )

    if not ZARR_PATH.exists():
        raise FileNotFoundError(
            f"Zarr dataset does not exist: {ZARR_PATH}"
        )

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    print("Checkpoint:", CHECKPOINT_PATH)
    print("Dataset:", ZARR_PATH)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Make the test reproducible.
    np.random.seed(0)
    torch.manual_seed(0)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    print("\nLoading checkpoint...")
    load_start = time.perf_counter()

    # Load on CPU first to avoid unnecessary GPU memory usage.
    payload = torch.load(
        CHECKPOINT_PATH,
        pickle_module=dill,
        map_location="cpu",
    )

    print("Checkpoint keys:", list(payload.keys()))

    if "cfg" not in payload:
        raise KeyError("Checkpoint does not contain 'cfg'")

    if "state_dicts" not in payload:
        raise KeyError("Checkpoint does not contain 'state_dicts'")

    print(
        "Checkpoint state dictionaries:",
        list(payload["state_dicts"].keys()),
    )

    workspace_class = find_workspace_class()
    print("Workspace class:", workspace_class.__name__)

    # Construct the same workspace/model architecture used for training.
    workspace = workspace_class(payload["cfg"])

    # For inference we only need model weights and EMA weights.
    # We do not need optimizer or scheduler state.
    keep_state_keys = {"model", "ema_model"}

    exclude_state_keys = tuple(
        key
        for key in payload["state_dicts"].keys()
        if key not in keep_state_keys
    )

    print("Not loading inference-unnecessary state:", exclude_state_keys)

    workspace.load_payload(
        payload,
        exclude_keys=exclude_state_keys,
        include_keys=(),
    )

    del payload

    load_seconds = time.perf_counter() - load_start
    print(f"Checkpoint loaded in {load_seconds:.2f} seconds")

    # The repository uses the EMA policy for evaluation/inference.
    ema_model = getattr(workspace, "ema_model", None)

    if ema_model is not None:
        policy = ema_model
        print("Policy selected: EMA model")
    else:
        policy = workspace.model
        print("Policy selected: regular model")

    policy.to(device)
    policy.eval()

    print("Policy class:", type(policy).__name__)
    print("Policy use_pc_color:", getattr(policy, "use_pc_color", None))
    print("Policy horizon:", getattr(policy, "horizon", None))
    print("Policy observation steps:", getattr(policy, "n_obs_steps", None))
    print("Policy action steps:", getattr(policy, "n_action_steps", None))

    print("\nOpening Zarr dataset...")
    root = zarr.open(str(ZARR_PATH), mode="r")

    point_cloud_array = root["data/point_cloud"]
    state_array = root["data/state"]
    action_array = root["data/action"]
    episode_ends = np.asarray(root["meta/episode_ends"][:])

    print("Dataset point_cloud:", point_cloud_array.shape)
    print("Dataset state:", state_array.shape)
    print("Dataset action:", action_array.shape)
    print("Number of episodes:", len(episode_ends))
    print("First episode ends at frame:", int(episode_ends[0]))

    end_frame = START_FRAME + OBSERVATION_STEPS

    if end_frame > int(episode_ends[0]):
        raise ValueError(
            "Selected observations cross an episode boundary"
        )

    # Input shapes expected by predict_action:
    #
    # point_cloud: [batch, observation_time, points, channels]
    # agent_pos:   [batch, observation_time, state_dimensions]
    point_cloud_np = np.asarray(
        point_cloud_array[START_FRAME:end_frame],
        dtype=np.float32,
    )[None, ...]

    agent_pos_np = np.asarray(
        state_array[START_FRAME:end_frame],
        dtype=np.float32,
    )[None, ...]

    print("\nObservation point-cloud shape:", point_cloud_np.shape)
    print("Observation agent-position shape:", agent_pos_np.shape)

    if point_cloud_np.shape != (1, 2, 1024, 6):
        raise ValueError(
            f"Unexpected point-cloud input shape: {point_cloud_np.shape}"
        )

    if agent_pos_np.shape != (1, 2, 14):
        raise ValueError(
            f"Unexpected robot-state input shape: {agent_pos_np.shape}"
        )

    if not np.isfinite(point_cloud_np).all():
        raise ValueError("Point-cloud input contains NaN or infinity")

    if not np.isfinite(agent_pos_np).all():
        raise ValueError("Robot-state input contains NaN or infinity")

    observation = {
        "point_cloud": torch.from_numpy(point_cloud_np).to(device),
        "agent_pos": torch.from_numpy(agent_pos_np).to(device),
    }

    print("\nRunning ManiFlow inference...")

    if device.type == "cuda":
        torch.cuda.synchronize()

    inference_start = time.perf_counter()

    with torch.inference_mode():
        result = policy.predict_action(observation)

    if device.type == "cuda":
        torch.cuda.synchronize()

    inference_seconds = time.perf_counter() - inference_start

    if not isinstance(result, dict):
        raise TypeError(
            f"predict_action returned {type(result)}, expected a dictionary"
        )

    print(f"Inference completed in {inference_seconds:.4f} seconds")
    print("Output keys:", list(result.keys()))

    for key, value in result.items():
        if torch.is_tensor(value):
            print(
                f"  {key}: shape={tuple(value.shape)}, "
                f"dtype={value.dtype}, device={value.device}"
            )
        else:
            print(f"  {key}: type={type(value)}")

    if "action" in result:
        predicted_action_tensor = result["action"]
        selected_key = "action"
    elif "action_pred" in result:
        predicted_action_tensor = result["action_pred"]
        selected_key = "action_pred"
    else:
        raise KeyError(
            "Prediction result contains neither 'action' nor 'action_pred'"
        )

    predicted_action = (
        predicted_action_tensor.detach().cpu().numpy()
    )

    print("\nSelected output key:", selected_key)
    print("Predicted action shape:", predicted_action.shape)
    print("Predictions finite:", np.isfinite(predicted_action).all())
    print("Predicted minimum:", float(predicted_action.min()))
    print("Predicted maximum:", float(predicted_action.max()))

    if predicted_action.ndim != 3:
        raise ValueError(
            "Expected action shape [batch, time, 14], "
            f"received {predicted_action.shape}"
        )

    if predicted_action.shape[0] != 1:
        raise ValueError(
            f"Expected batch size 1, received {predicted_action.shape[0]}"
        )

    if predicted_action.shape[-1] != 14:
        raise ValueError(
            "Expected 14 action dimensions, "
            f"received {predicted_action.shape[-1]}"
        )

    if not np.isfinite(predicted_action).all():
        raise ValueError("Prediction contains NaN or infinity")

    prediction = predicted_action[0]

    # Demonstrated action limits across all 100 demonstrations.
    dataset_actions = np.asarray(action_array[:], dtype=np.float32)
    demonstrated_min = dataset_actions.min(axis=0)
    demonstrated_max = dataset_actions.max(axis=0)

    below_demonstrated = prediction < (
        demonstrated_min[None, :] - 1e-3
    )
    above_demonstrated = prediction > (
        demonstrated_max[None, :] + 1e-3
    )
    outside_demonstrated = below_demonstrated | above_demonstrated

    current_state = agent_pos_np[0, -1]
    first_prediction = prediction[0]

    first_jump = first_prediction - current_state

    if len(prediction) > 1:
        consecutive_deltas = np.diff(prediction, axis=0)
        largest_step_change = float(
            np.max(np.abs(consecutive_deltas))
        )
        mean_step_change = float(
            np.mean(np.abs(consecutive_deltas))
        )
    else:
        largest_step_change = float("nan")
        mean_step_change = float("nan")

    np.set_printoptions(
        precision=5,
        suppress=True,
        linewidth=180,
    )

    print("\nCurrent 14D state:")
    print(current_state)

    print("\nFirst predicted 14D action:")
    print(first_prediction)

    print("\nFirst predicted action minus current state:")
    print(first_jump)

    print(
        "\nLargest absolute first-action jump:",
        float(np.max(np.abs(first_jump))),
    )

    print(
        "Mean absolute first-action jump:",
        float(np.mean(np.abs(first_jump))),
    )

    print(
        "Largest change between consecutive predicted actions:",
        largest_step_change,
    )

    print(
        "Mean change between consecutive predicted actions:",
        mean_step_change,
    )

    print(
        "Number of predicted values outside demonstrated ranges:",
        int(outside_demonstrated.sum()),
        "/",
        int(outside_demonstrated.size),
    )

    print("\nDemonstrated minimum per action dimension:")
    print(demonstrated_min)

    print("\nDemonstrated maximum per action dimension:")
    print(demonstrated_max)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        OUTPUT_PATH,
        start_frame=np.int64(START_FRAME),
        point_cloud=point_cloud_np,
        agent_pos=agent_pos_np,
        predicted_action=predicted_action,
        current_state=current_state,
        demonstrated_min=demonstrated_min,
        demonstrated_max=demonstrated_max,
        outside_demonstrated=outside_demonstrated,
    )

    print("\nSaved offline result to:")
    print(OUTPUT_PATH)

    print("\n" + "=" * 70)
    print("OFFLINE INFERENCE TEST COMPLETED")
    print("No commands were sent to either robot.")
    print("=" * 70)


if __name__ == "__main__":
    main()
