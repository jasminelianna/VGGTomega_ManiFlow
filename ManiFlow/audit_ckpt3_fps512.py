#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import deploy_fps512_rgb_vggt_ckpt3 as deploy
from maniflow.model.vision_3d.point_process import fps_torch


def save_plot(
    points: np.ndarray,
    output: Path,
    view: str,
):
    xyz = points[:, :3]
    colors = np.clip(points[:, 3:6], 0.0, 1.0)

    plt.figure(figsize=(10, 8))

    if view == "front":
        plt.scatter(
            xyz[:, 0],
            -xyz[:, 1],
            c=colors,
            s=16,
        )
        plt.xlabel("Camera X (m)")
        plt.ylabel("-Camera Y (m)")
        plt.title("Checkpoint #3 — exact FPS512 survivors, front view")
        plt.axis("equal")

    elif view == "top":
        plt.scatter(
            xyz[:, 0],
            xyz[:, 2],
            c=colors,
            s=16,
        )
        plt.xlabel("Camera X (m)")
        plt.ylabel("Camera Z / depth (m)")
        plt.title("Checkpoint #3 — exact FPS512 survivors, top view")

    else:
        raise ValueError(view)

    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(args.input)

    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    source = np.load(args.input)
    point_cloud = np.asarray(
        source["point_cloud"],
        dtype=np.float32,
    )

    if point_cloud.shape != (4096, 6):
        raise RuntimeError(
            f"Expected point cloud (4096, 6), got {point_cloud.shape}"
        )

    if not np.isfinite(point_cloud).all():
        raise RuntimeError("Input point cloud contains NaN or infinity")

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    # Load the real checkpoint so FPS uses the same point-cloud
    # normalization that deployment and training use.
    workspace, policy = deploy.load_policy(
        args.checkpoint,
        device,
    )

    raw_tensor = (
        torch.from_numpy(point_cloud)
        .to(device)
        .reshape(1, 1, 4096, 6)
    )

    with torch.inference_mode():
        normalized = policy.normalizer[
            "point_cloud"
        ].normalize(raw_tensor)

        normalized = normalized.reshape(
            1,
            4096,
            6,
        )

        _, indices = fps_torch(
            normalized,
            512,
        )

    indices_np = (
        indices[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.int64)
    )

    sampled = point_cloud[indices_np]

    if sampled.shape != (512, 6):
        raise RuntimeError(
            f"Expected FPS output (512, 6), got {sampled.shape}"
        )

    if len(np.unique(indices_np)) != 512:
        raise RuntimeError("FPS returned duplicate indices")

    np.savez_compressed(
        args.output_dir / "live_pointcloud_fps512.npz",
        point_cloud=sampled,
        source_indices=indices_np,
    )

    save_plot(
        sampled,
        args.output_dir / "live_fps512_front.png",
        "front",
    )

    save_plot(
        sampled,
        args.output_dir / "live_fps512_top.png",
        "top",
    )

    xyz = sampled[:, :3]

    print("========== EXACT FPS512 AUDIT PASSED ==========")
    print("checkpoint:", args.checkpoint)
    print("input shape:", point_cloud.shape)
    print("FPS shape:", sampled.shape)
    print("unique source indices:", len(np.unique(indices_np)))
    print("X range:", float(xyz[:, 0].min()), "to", float(xyz[:, 0].max()))
    print("Y range:", float(xyz[:, 1].min()), "to", float(xyz[:, 1].max()))
    print("Z range:", float(xyz[:, 2].min()), "to", float(xyz[:, 2].max()))
    print("output:", args.output_dir)

    _ = workspace


if __name__ == "__main__":
    main()
