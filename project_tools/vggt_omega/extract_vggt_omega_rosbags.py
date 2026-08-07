#!/usr/bin/env python3
"""
Offline VGGT-Omega scene-token extraction directly from ROS 2 rosbags.

Designed for the cable-disentanglement project:
- reads raw RGB frames from each rosbag episode;
- builds causal windows ending at each selected frame (no future-frame leakage);
- runs VGGT-Omega in batches;
- saves current-frame scene/register tokens, camera token, pose encoding,
  timestamps, and frame indices;
- saves only a small depth diagnostic from the first processed batch;
- resumes safely by skipping completed episode files.

Example:
python extract_vggt_omega_rosbags.py \
  --bags-root "/media/cartin/T7 Shield/maniflow-dataset" \
  --checkpoint "/path/to/VGGT-Omega-1B-512/model.pt" \
  --output-root "/media/cartin/T7 Shield/vggt_omega_outputs" \
  --window-size 8 \
  --batch-size 4 \
  --stride 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image

RGB_TOPIC_DEFAULT = "/zed/zed_node/rgb/color/rect/image"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract causal VGGT-Omega scene tokens from ROS 2 bag RGB sequences."
    )
    parser.add_argument("--bags-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rgb-topic", default=RGB_TOPIC_DEFAULT)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Process every Nth raw RGB frame. Use 1 for every frame.",
    )
    parser.add_argument(
        "--image-resolution",
        type=int,
        default=512,
        help="Use 512 with VGGT-Omega-1B-512.",
    )
    parser.add_argument(
        "--resize-mode",
        choices=("max_size", "balanced"),
        default="max_size",
        help="'max_size' reduces memory; 'balanced' follows the default official loader.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="0 means all episodes.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute completed episode outputs.",
    )
    parser.add_argument(
        "--no-depth-diagnostic",
        action="store_true",
        help="Do not save the first-batch depth/confidence diagnostic.",
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(message, flush=True)


def require_paths(args: argparse.Namespace) -> None:
    if not args.bags_root.exists():
        raise FileNotFoundError(f"Bag root does not exist: {args.bags_root}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.checkpoint}")
    if args.window_size < 1:
        raise ValueError("--window-size must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if args.image_resolution < 16 or args.image_resolution % 16 != 0:
        raise ValueError("--image-resolution must be >=16 and divisible by 16")


def discover_bags(root: Path) -> list[Path]:
    """Return ROS 2 bag directories in deterministic order."""
    metadata_dirs = sorted({p.parent.resolve() for p in root.rglob("metadata.yaml")})
    if metadata_dirs:
        return metadata_dirs

    db3_dirs = sorted({p.parent.resolve() for p in root.rglob("*.db3")})
    if db3_dirs:
        log(
            "WARNING: no metadata.yaml files found; trying parent directories of .db3 files. "
            "rosbags normally expects intact ROS 2 bag directories."
        )
        return db3_dirs

    raise FileNotFoundError(f"No ROS 2 bags found under {root}")


def load_checkpoint(model: torch.nn.Module, checkpoint: Path) -> None:
    if checkpoint.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state: Any = load_file(str(checkpoint), device="cpu")
    else:
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(checkpoint, map_location="cpu")

    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            nested = state.get(key)
            if isinstance(nested, dict):
                state = nested
                break

    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint object: {type(state)!r}")

    if state and all(isinstance(k, str) and k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}

    model.load_state_dict(state, strict=True)


def _as_uint8_buffer(data: Any) -> np.ndarray:
    if isinstance(data, (bytes, bytearray, memoryview)):
        return np.frombuffer(data, dtype=np.uint8)
    return np.asarray(data, dtype=np.uint8).reshape(-1)


def decode_ros_image(msg: Any) -> np.ndarray:
    """Decode common 8-bit sensor_msgs/Image encodings into RGB uint8."""
    height = int(msg.height)
    width = int(msg.width)
    step = int(msg.step)
    encoding = str(msg.encoding).lower()
    raw = _as_uint8_buffer(msg.data)

    expected = height * step
    if raw.size < expected:
        raise ValueError(
            f"Image buffer is too short: got {raw.size}, expected at least {expected}"
        )

    rows = raw[:expected].reshape(height, step)

    if encoding in {"rgb8", "8uc3"}:
        rgb = rows[:, : width * 3].reshape(height, width, 3)
    elif encoding == "bgr8":
        bgr = rows[:, : width * 3].reshape(height, width, 3)
        rgb = bgr[..., ::-1]
    elif encoding == "rgba8":
        rgba = rows[:, : width * 4].reshape(height, width, 4)
        rgb = rgba[..., :3]
    elif encoding in {"bgra8", "8uc4"}:
        bgra = rows[:, : width * 4].reshape(height, width, 4)
        rgb = bgra[..., [2, 1, 0]]
    elif encoding in {"mono8", "8uc1"}:
        mono = rows[:, :width].reshape(height, width)
        rgb = np.repeat(mono[..., None], 3, axis=-1)
    else:
        raise ValueError(
            f"Unsupported RGB topic encoding {msg.encoding!r}. "
            "Supported: rgb8, bgr8, rgba8, bgra8, mono8, 8UC1/3/4."
        )

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def round_to_patch_multiple(value: float, patch_size: int = 16) -> int:
    return max(patch_size, int(round(float(value) / patch_size)) * patch_size)


def crop_supported_aspect(image: Image.Image) -> Image.Image:
    min_aspect_ratio = 0.5
    max_aspect_ratio = 2.0
    width, height = image.size
    aspect_ratio = height / max(width, 1)

    if aspect_ratio < min_aspect_ratio:
        crop_width = min(width, max(1, int(round(height / min_aspect_ratio))))
        left = max((width - crop_width) // 2, 0)
        return image.crop((left, 0, left + crop_width, height))

    if aspect_ratio > max_aspect_ratio:
        crop_height = min(height, max(1, int(round(width * max_aspect_ratio))))
        top = max((height - crop_height) // 2, 0)
        return image.crop((0, top, width, top + crop_height))

    return image


def preprocess_rgb(
    rgb: np.ndarray,
    *,
    mode: str,
    image_resolution: int,
    patch_size: int = 16,
) -> torch.Tensor:
    """Match the released VGGT-Omega loader for a single image."""
    image = crop_supported_aspect(Image.fromarray(rgb, mode="RGB"))
    width, height = image.size
    aspect_ratio = height / max(width, 1)

    if mode == "balanced":
        token_number = (image_resolution // patch_size) ** 2
        w_patches = math.sqrt(token_number / aspect_ratio)
        h_patches = token_number / w_patches
        target_w = max(1, int(round(w_patches))) * patch_size
        target_h = max(1, int(round(h_patches))) * patch_size
    else:
        if aspect_ratio >= 1.0:
            target_h = image_resolution
            target_w = round_to_patch_multiple(
                image_resolution / aspect_ratio, patch_size
            )
        else:
            target_w = image_resolution
            target_h = round_to_patch_multiple(
                image_resolution * aspect_ratio, patch_size
            )

    image = image.resize((target_w, target_h), Image.Resampling.BICUBIC)
    array = np.asarray(image, dtype=np.uint8).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)
    return tensor


def read_episode_images(
    bag_path: Path,
    rgb_topic: str,
    *,
    resize_mode: str,
    image_resolution: int,
) -> tuple[torch.Tensor, np.ndarray, str]:
    try:
        from rosbags.highlevel import AnyReader
        from rosbags.typesys import Stores, get_typestore
    except ImportError as exc:
        raise RuntimeError(
            "Missing package 'rosbags'. Install it in the VGGT environment: "
            "python -m pip install rosbags"
        ) from exc

    # These demonstration bags were recorded with ROS 2 Humble and do not
    # embed their message definitions. Rosbags therefore needs an explicit
    # standard Humble type store to deserialize sensor_msgs/Image.
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    tensors: list[torch.Tensor] = []
    timestamps: list[int] = []
    encoding_seen = ""

    with AnyReader([bag_path], default_typestore=typestore) as reader:
        connections = [c for c in reader.connections if c.topic == rgb_topic]
        if not connections:
            topics = sorted({c.topic for c in reader.connections})
            preview = "\n  ".join(topics[:50])
            raise RuntimeError(
                f"RGB topic {rgb_topic!r} not found in {bag_path}.\n"
                f"Available topics include:\n  {preview}"
            )

        for connection, timestamp, rawdata in reader.messages(connections=connections):
            msg = reader.deserialize(rawdata, connection.msgtype)
            encoding_seen = str(msg.encoding)
            rgb = decode_ros_image(msg)
            tensors.append(
                preprocess_rgb(
                    rgb,
                    mode=resize_mode,
                    image_resolution=image_resolution,
                )
            )
            timestamps.append(int(timestamp))

    if not tensors:
        raise RuntimeError(f"No RGB messages were read from {bag_path}")

    shapes = {tuple(t.shape) for t in tensors}
    if len(shapes) != 1:
        raise RuntimeError(
            f"Preprocessed frames have inconsistent shapes in {bag_path}: {shapes}"
        )

    return torch.stack(tensors, dim=0), np.asarray(timestamps, dtype=np.int64), encoding_seen


def make_window_indices(
    target_indices: Iterable[int], window_size: int
) -> torch.Tensor:
    windows: list[list[int]] = []
    for target in target_indices:
        start = target - window_size + 1
        window = [max(0, index) for index in range(start, target + 1)]
        windows.append(window)
    return torch.tensor(windows, dtype=torch.long)


def safe_stem(relative_path: Path) -> str:
    text = "__".join(relative_path.parts)
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    return text[:180] or "episode"


def tensor_to_float16_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy().astype(np.float16, copy=False)


def process_episode(
    *,
    model: torch.nn.Module,
    bag_path: Path,
    relative_path: Path,
    output_path: Path,
    diagnostic_path: Path | None,
    args: argparse.Namespace,
    device: torch.device,
    smoke_pending: bool,
) -> tuple[dict[str, Any], bool]:
    start_time = time.perf_counter()
    images, timestamps, encoding = read_episode_images(
        bag_path,
        args.rgb_topic,
        resize_mode=args.resize_mode,
        image_resolution=args.image_resolution,
    )
    frame_count = int(images.shape[0])
    target_indices = np.arange(0, frame_count, args.stride, dtype=np.int64)

    scene_parts: list[np.ndarray] = []
    camera_parts: list[np.ndarray] = []
    pose_parts: list[np.ndarray] = []
    target_timestamp_parts: list[np.ndarray] = []
    target_index_parts: list[np.ndarray] = []
    diagnostic_saved = False

    log(
        f"  RGB frames={frame_count}, selected={len(target_indices)}, "
        f"encoding={encoding}, preprocessed={tuple(images.shape[1:])}"
    )

    for batch_start in range(0, len(target_indices), args.batch_size):
        batch_targets = target_indices[batch_start : batch_start + args.batch_size]
        index_matrix = make_window_indices(batch_targets.tolist(), args.window_size)
        batch_images = images[index_matrix].to(device, non_blocking=True)

        with torch.inference_mode():
            predictions = model(batch_images)

        tokens = predictions["camera_and_register_tokens"]
        if tokens.ndim != 4 or tokens.shape[2] < 2:
            raise RuntimeError(
                "Unexpected camera/register token shape: "
                f"{tuple(tokens.shape)}; expected [B, frames, >=2, dim]"
            )

        current_tokens = tokens[:, -1]
        camera_tokens = current_tokens[:, :1]
        scene_tokens = current_tokens[:, 1:]
        current_pose = predictions["pose_enc"][:, -1]

        if smoke_pending:
            log("========== AUTOMATIC SMOKE TEST PASSED ==========")
            log(f"input batch:                 {tuple(batch_images.shape)}")
            log(f"prediction keys:             {sorted(predictions.keys())}")
            log(f"camera+register tokens:      {tuple(tokens.shape)}")
            log(f"current camera token:        {tuple(camera_tokens.shape)}")
            log(f"current scene/registers:     {tuple(scene_tokens.shape)}")
            log(f"current pose encoding:       {tuple(current_pose.shape)}")
            if "depth" in predictions:
                log(f"depth:                       {tuple(predictions['depth'].shape)}")
                log(f"depth confidence:            {tuple(predictions['depth_conf'].shape)}")
            log("No future frames are used: every window ends at its target frame.")
            log("Continuing automatically with the complete dataset.")
            smoke_pending = False

        scene_parts.append(tensor_to_float16_numpy(scene_tokens))
        camera_parts.append(tensor_to_float16_numpy(camera_tokens))
        pose_parts.append(
            predictions["pose_enc"][:, -1].detach().float().cpu().numpy().astype(
                np.float32, copy=False
            )
        )
        target_timestamp_parts.append(timestamps[batch_targets])
        target_index_parts.append(batch_targets.copy())

        if (
            diagnostic_path is not None
            and not diagnostic_saved
            and "depth" in predictions
        ):
            diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                diagnostic_path,
                depth=tensor_to_float16_numpy(predictions["depth"][0, -1]),
                depth_conf=tensor_to_float16_numpy(
                    predictions["depth_conf"][0, -1]
                ),
                pose_enc=predictions["pose_enc"][0, -1]
                .detach()
                .float()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False),
                timestamp_ns=np.asarray(
                    [timestamps[int(batch_targets[0])]], dtype=np.int64
                ),
                raw_frame_index=np.asarray(
                    [int(batch_targets[0])], dtype=np.int64
                ),
                preprocessed_hw=np.asarray(images.shape[-2:], dtype=np.int32),
                source_bag=np.asarray(str(relative_path)),
            )
            diagnostic_saved = True

        completed = min(batch_start + len(batch_targets), len(target_indices))
        if completed == len(target_indices) or completed % max(args.batch_size * 10, 1) == 0:
            log(f"    {completed}/{len(target_indices)} selected frames complete")

        del predictions, batch_images, tokens, current_tokens
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scene_array = np.concatenate(scene_parts, axis=0)
    camera_array = np.concatenate(camera_parts, axis=0)
    pose_array = np.concatenate(pose_parts, axis=0)
    selected_timestamps = np.concatenate(target_timestamp_parts, axis=0)
    selected_indices = np.concatenate(target_index_parts, axis=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("wb") as handle:
        np.savez(
            handle,
            scene_tokens=scene_array,
            camera_tokens=camera_array,
            pose_enc=pose_array,
            timestamp_ns=selected_timestamps,
            raw_frame_index=selected_indices,
            source_frame_count=np.asarray([frame_count], dtype=np.int64),
            window_size=np.asarray([args.window_size], dtype=np.int32),
            stride=np.asarray([args.stride], dtype=np.int32),
            preprocessed_hw=np.asarray(images.shape[-2:], dtype=np.int32),
            source_bag=np.asarray(str(relative_path)),
            rgb_topic=np.asarray(args.rgb_topic),
            resize_mode=np.asarray(args.resize_mode),
            image_resolution=np.asarray([args.image_resolution], dtype=np.int32),
        )
    os.replace(temporary_path, output_path)

    elapsed = time.perf_counter() - start_time
    result = {
        "source_bag": str(relative_path),
        "output_file": output_path.name,
        "raw_frames": frame_count,
        "selected_frames": int(len(target_indices)),
        "scene_tokens_shape": list(scene_array.shape),
        "camera_tokens_shape": list(camera_array.shape),
        "pose_shape": list(pose_array.shape),
        "seconds": round(elapsed, 3),
        "status": "completed",
    }
    return result, smoke_pending


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    require_paths(args)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required by the released VGGT-Omega inference implementation."
        )

    from vggt_omega.models import VGGTOmega

    bags = discover_bags(args.bags_root)
    if args.max_episodes > 0:
        bags = bags[: args.max_episodes]

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "manifest.json"
    diagnostics_root = args.output_root / "diagnostics"

    device = torch.device("cuda")
    log("========== VGGT-OMEGA FULL EXTRACTION ==========")
    log(f"Python:              {sys.executable}")
    log(f"Torch:               {torch.__version__}")
    log(f"GPU:                 {torch.cuda.get_device_name(0)}")
    log(
        f"GPU memory:          "
        f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.2f} GiB"
    )
    log(f"Checkpoint:          {args.checkpoint}")
    log(f"Bag root:            {args.bags_root}")
    log(f"Bag episodes found:  {len(bags)}")
    log(f"Output root:         {args.output_root}")
    log(f"Window / stride:     {args.window_size} / {args.stride}")
    log(f"Inference batch:     {args.batch_size}")
    log(f"Resize:              {args.resize_mode} @ {args.image_resolution}")

    model = VGGTOmega()
    log("Loading checkpoint on CPU...")
    load_checkpoint(model, args.checkpoint)
    model = model.to(device).eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    log("Checkpoint loaded; model is on CUDA.")

    manifest: dict[str, Any] = {
        "version": 1,
        "created_unix": time.time(),
        "bags_root": str(args.bags_root.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "rgb_topic": args.rgb_topic,
        "window_size": args.window_size,
        "stride": args.stride,
        "batch_size": args.batch_size,
        "image_resolution": args.image_resolution,
        "resize_mode": args.resize_mode,
        "episodes": [],
    }

    smoke_pending = True
    overall_start = time.perf_counter()

    for episode_number, bag_path in enumerate(bags):
        try:
            relative_path = bag_path.relative_to(args.bags_root.resolve())
        except ValueError:
            relative_path = Path(bag_path.name)

        output_name = f"{episode_number:04d}_{safe_stem(relative_path)}.npz"
        output_path = args.output_root / "episodes" / output_name
        diagnostic_path = (
            None
            if args.no_depth_diagnostic
            else diagnostics_root / f"{episode_number:04d}_first_depth.npz"
        )

        log(
            f"[{episode_number + 1}/{len(bags)}] {relative_path}"
        )

        if output_path.exists() and not args.overwrite:
            try:
                with np.load(output_path, allow_pickle=False) as existing:
                    shape = list(existing["scene_tokens"].shape)
                result = {
                    "source_bag": str(relative_path),
                    "output_file": output_path.name,
                    "scene_tokens_shape": shape,
                    "status": "skipped_existing",
                }
                manifest["episodes"].append(result)
                write_manifest(manifest_path, manifest)
                log(f"  Skipping completed output: {output_path}")
                continue
            except Exception:
                log(f"  Existing output is unreadable; recomputing: {output_path}")

        try:
            result, smoke_pending = process_episode(
                model=model,
                bag_path=bag_path,
                relative_path=relative_path,
                output_path=output_path,
                diagnostic_path=diagnostic_path,
                args=args,
                device=device,
                smoke_pending=smoke_pending,
            )
            manifest["episodes"].append(result)
            write_manifest(manifest_path, manifest)
            log(
                f"  Saved {result['scene_tokens_shape']} scene tokens in "
                f"{result['seconds']:.1f}s -> {output_path}"
            )
        except torch.cuda.OutOfMemoryError as exc:
            log("CUDA OUT OF MEMORY.")
            log(
                "Rerun with a smaller --batch-size, for example 2 or 1. "
                "Completed episodes will be skipped automatically."
            )
            raise RuntimeError("VGGT-Omega CUDA out of memory") from exc
        except Exception as exc:
            failure = {
                "source_bag": str(relative_path),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            manifest["episodes"].append(failure)
            write_manifest(manifest_path, manifest)
            raise

    total_seconds = time.perf_counter() - overall_start
    manifest["finished_unix"] = time.time()
    manifest["total_seconds"] = round(total_seconds, 3)
    manifest["status"] = "complete"
    write_manifest(manifest_path, manifest)

    log("========== COMPLETE ==========")
    log(f"Total elapsed: {total_seconds / 3600:.2f} hours")
    log(f"Manifest:     {manifest_path}")
    log(f"Outputs:      {args.output_root / 'episodes'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Interrupted by user. Completed episode files are safe and resumable.")
        raise SystemExit(130)
