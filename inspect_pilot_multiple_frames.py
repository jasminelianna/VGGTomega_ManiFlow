from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import zarr


ZARR_PATH = Path(
    "/home/cartin/workspaces/ManiFlow_Policy/zarr/"
    "vanilla_action_4096_ycrop_rgb_pilot_1bag.zarr"
)

OUTPUT_DIR = Path(
    "/home/cartin/workspaces/ManiFlow_Policy/"
    "inspection_outputs/pilot_multiple_frames"
)


def fps(xyz, count=512):
    selected = np.empty(count, dtype=np.int64)

    centroid = xyz.mean(axis=0)
    selected[0] = np.argmax(
        np.sum((xyz - centroid) ** 2, axis=1)
    )

    min_dist = np.sum(
        (xyz - xyz[selected[0]]) ** 2,
        axis=1,
    )

    for i in range(1, count):
        selected[i] = np.argmax(min_dist)

        distance = np.sum(
            (xyz - xyz[selected[i]]) ** 2,
            axis=1,
        )

        min_dist = np.minimum(min_dist, distance)

    return selected


def save_front(cloud, path, title, point_size):
    xyz = cloud[:, :3]
    rgb = np.clip(cloud[:, 3:6], 0.0, 1.0)

    plt.figure(figsize=(8, 7))
    plt.scatter(
        xyz[:, 0],
        -xyz[:, 1],
        c=rgb,
        s=point_size,
        linewidths=0,
    )

    plt.xlabel("X (m)")
    plt.ylabel("-Y (m)")
    plt.title(title)
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    root = zarr.open(str(ZARR_PATH), mode="r")
    pcs = root["data"]["point_cloud"]

    total = pcs.shape[0]

    frame_indices = sorted(set([
        0,
        total // 4,
        total // 2,
        3 * total // 4,
        total - 1,
    ]))

    print("Total frames:", total)
    print("Inspecting frame indices:", frame_indices)

    for frame_index in frame_indices:
        raw = np.asarray(pcs[frame_index], dtype=np.float32)
        survivor_indices = fps(raw[:, :3], 512)
        sampled = raw[survivor_indices]

        save_front(
            raw,
            OUTPUT_DIR / f"frame_{frame_index:03d}_raw4096.png",
            f"Frame {frame_index}: raw 4096",
            3,
        )

        save_front(
            sampled,
            OUTPUT_DIR / f"frame_{frame_index:03d}_fps512.png",
            f"Frame {frame_index}: FPS 512",
            12,
        )

        print(
            f"Frame {frame_index}:",
            "raw =", raw.shape,
            "FPS =", sampled.shape,
            "XYZ min =", raw[:, :3].min(axis=0),
            "XYZ max =", raw[:, :3].max(axis=0),
        )

    print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
