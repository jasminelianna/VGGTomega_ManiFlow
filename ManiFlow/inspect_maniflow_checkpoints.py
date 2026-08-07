#!/usr/bin/env python3
from __future__ import annotations

import gc
import hashlib
import os
from pathlib import Path
from typing import Any

import dill
import torch

try:
    from omegaconf import OmegaConf
except Exception:
    OmegaConf = None


ROOT = Path.home() / "ManiFlow_Policy" / "ManiFlow"

CHECKPOINTS = [
    (
        "VGGT best validation",
        ROOT / "data/outputs/cable_vggt_selected/best_validation_epoch25.ckpt",
    ),
    (
        "VGGT last saved",
        ROOT / "data/outputs/cable_vggt_selected/last_saved_checkpoint.ckpt",
    ),
    (
        "Vanilla ManiFlow",
        ROOT / "data/outputs/cable_train_fixed/checkpoints/epoch99_final.ckpt",
    ),
]


def sha256(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def safe_get(container: Any, dotted_key: str) -> Any:
    current = container
    for key in dotted_key.split("."):
        try:
            if OmegaConf is not None and OmegaConf.is_config(current):
                current = current[key]
            elif isinstance(current, dict):
                current = current[key]
            else:
                current = getattr(current, key)
        except Exception:
            return None
    return current


def decode_pickle(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        try:
            return dill.loads(value)
        except Exception:
            return "<could not decode dill payload>"
    return value


def load_checkpoint(path: Path) -> dict:
    kwargs = {
        "map_location": "cpu",
        "pickle_module": dill,
    }
    try:
        return torch.load(path, weights_only=False, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)


def inspect_checkpoint(label: str, path: Path) -> None:
    print("\n" + "=" * 78)
    print(label)
    print("=" * 78)
    print(f"path: {path}")

    if not path.is_file():
        print("status: MISSING")
        return

    size_gib = path.stat().st_size / (1024 ** 3)
    print(f"size: {size_gib:.3f} GiB")
    print(f"sha256: {sha256(path)}")

    print("loading on CPU...")
    payload = load_checkpoint(path)

    if not isinstance(payload, dict):
        print(f"unexpected checkpoint type: {type(payload).__name__}")
        del payload
        gc.collect()
        return

    print(f"top-level keys: {sorted(payload.keys())}")

    cfg = payload.get("cfg")
    pickles = payload.get("pickles", {})
    state_dicts = payload.get("state_dicts", {})

    epoch = decode_pickle(pickles.get("epoch")) if isinstance(pickles, dict) else None
    global_step = (
        decode_pickle(pickles.get("global_step"))
        if isinstance(pickles, dict)
        else None
    )

    # Some checkpoints may store metadata directly at top level.
    if epoch is None and "epoch" in payload:
        epoch = decode_pickle(payload["epoch"])
    if global_step is None and "global_step" in payload:
        global_step = decode_pickle(payload["global_step"])

    print(f"saved epoch metadata: {epoch}")
    print(f"saved global_step metadata: {global_step}")

    if cfg is not None:
        print("config summary:")
        fields = [
            ("task name", "robotwin_task.name"),
            ("dataset path", "robotwin_task.dataset.zarr_path"),
            ("use_vggt_tokens", "robotwin_task.dataset.use_vggt_tokens"),
            ("visual_cond_len", "policy.visual_cond_len"),
            ("point num_points", "policy.pointcloud_encoder_cfg.num_points"),
            ("n_obs_steps", "n_obs_steps"),
            ("num_epochs", "training.num_epochs"),
            ("checkpoint_every", "training.checkpoint_every"),
            ("val_every", "training.val_every"),
        ]
        for display_name, key in fields:
            print(f"  {display_name}: {safe_get(cfg, key)}")
    else:
        print("config summary: no cfg object found")

    if isinstance(state_dicts, dict):
        print(f"state objects: {sorted(state_dicts.keys())}")

        model_state = state_dicts.get("model")
        ema_state = state_dicts.get("ema_model")

        for state_name, state in [
            ("model", model_state),
            ("ema_model", ema_state),
        ]:
            if isinstance(state, dict):
                keys = list(state.keys())
                has_vggt_adapter = any(
                    "vggt_adapter" in key for key in keys
                )
                print(
                    f"{state_name}: tensors={len(keys)}, "
                    f"contains_vggt_adapter={has_vggt_adapter}"
                )
            else:
                print(f"{state_name}: not present or not a state dict")
    else:
        print("state_dicts: missing or unexpected format")

    del payload
    gc.collect()


def main() -> None:
    print("READ-ONLY CHECKPOINT INSPECTION")
    print("No checkpoint will be modified.")
    print(f"Python PID: {os.getpid()}")

    for label, path in CHECKPOINTS:
        inspect_checkpoint(label, path)

    print("\n" + "=" * 78)
    print("CHECKPOINT INSPECTION COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    main()
