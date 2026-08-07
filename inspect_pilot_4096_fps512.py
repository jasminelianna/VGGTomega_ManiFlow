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
    "inspection_outputs/pilot_4096_fps512"
)

FPS_POINTS = 512


def farthest_point_sampling(xyz: np.ndarray, count: int) -> np.ndarray:
    """Deterministic FPS on XYZ, returning selected point indices."""
    count = min(count, len(xyz))

    selected = np.empty(count, dtype=np.int64)

    # Deterministic first point: farthest point from the cloud centroid.
    centroid = xyz.mean(axis=0)
    selected[0] = np.argmax(
        np.sum((xyz - centroid) ** 2, axis=1)
    )

    min_distances = np.sum(
        (xyz - xyz[selected[0]]) ** 2,
        axis=1,
    )

    for i in range(1, count):
        selected[i] = np.argmax(min_distances)

        distances = np.sum(
            (xyz - xyz[selected[i]]) ** 2,
            axis=1,
        )

        min_distances = np.minimum(
            min_distances,
            distances,
        )

    return selected


def green_background_fraction(rgb: np.ndarray) -> float:
    """
    Rough diagnostic only.

    Counts strongly green-dominant points. This is not a definitive
    segmentation rule.
    """
    r = rgb[:, 0]
    g = rgb[:, 1]
    b = rgb[:, 2]

    green = (
        (g > 0.25)
        & (g > 1.25 * r)
        & (g > 1.25 * b)
    )

    return float(green.mean())


def save_front_view(
    xyz: np.ndarray,
    rgb: np.ndarray,
    path: Path,
    title: str,
    point_size: float,
) -> None:
    plt.figure(figsize=(8, 7))

    plt.scatter(
        xyz[:, 0],
        -xyz[:, 1],
        c=np.clip(rgb, 0.0, 1.0),
        s=point_size,
        linewidths=0,
    )

    plt.xlabel("X (m)")
    plt.ylabel("-Y (m), upward in image")
    plt.title(title)
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def save_top_view(
    xyz: np.ndarray,
    rgb: np.ndarray,
    path: Path,
    title: str,
    point_size: float,
) -> None:
    plt.figure(figsize=(8, 7))

    plt.scatter(
        xyz[:, 0],
        xyz[:, 2],
        c=np.clip(rgb, 0.0, 1.0),
        s=point_size,
        linewidths=0,
    )

    plt.xlabel("X (m)")
    plt.ylabel("Z depth (m)")
    plt.title(title)
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def save_3d_view(
    xyz: np.ndarray,
    rgb: np.ndarray,
    path: Path,
    title: str,
    point_size: float,
) -> None:
    figure = plt.figure(figsize=(9, 8))
    axis = figure.add_subplot(111, projection="3d")

    axis.scatter(
        xyz[:, 0],
        xyz[:, 2],
        -xyz[:, 1],
        c=np.clip(rgb, 0.0, 1.0),
        s=point_size,
        linewidths=0,
    )

    axis.set_xlabel("X (m)")
    axis.set_ylabel("Z depth (m)")
    axis.set_zlabel("-Y (m)")
    axis.set_title(title)

    ranges = np.array([
        np.ptp(xyz[:, 0]),
        np.ptp(xyz[:, 2]),
        np.ptp(xyz[:, 1]),
    ])

    ranges = np.maximum(ranges, 1e-6)
    axis.set_box_aspect(ranges)

    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def print_cloud_report(name: str, cloud: np.ndarray) -> None:
    xyz = cloud[:, :3]
    rgb = cloud[:, 3:6]

    print()
    print(name)
    print("-" * len(name))
    print("shape:", cloud.shape)
    print("XYZ minimum:", xyz.min(axis=0))
    print("XYZ maximum:", xyz.max(axis=0))
    print("RGB minimum:", rgb.min(axis=0))
    print("RGB maximum:", rgb.max(axis=0))
    print(
        "strongly green-dominant fraction:",
        f"{green_background_fraction(rgb):.4%}",
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    root = zarr.open(str(ZARR_PATH), mode="r")
    point_clouds = root["data"]["point_cloud"]

    frame_index = point_clouds.shape[0] // 2

    raw_cloud = np.asarray(
        point_clouds[frame_index],
        dtype=np.float32,
    )

    raw_xyz = raw_cloud[:, :3]

    fps_indices = farthest_point_sampling(
        raw_xyz,
        FPS_POINTS,
    )

    fps_cloud = raw_cloud[fps_indices]

    print("Zarr:", ZARR_PATH)
    print("Total frames:", point_clouds.shape[0])
    print("Selected middle frame:", frame_index)

    print_cloud_report("RAW 4096", raw_cloud)
    print_cloud_report("FPS 512", fps_cloud)

    raw_xyz = raw_cloud[:, :3]
    raw_rgb = raw_cloud[:, 3:6]

    fps_xyz = fps_cloud[:, :3]
    fps_rgb = fps_cloud[:, 3:6]

    save_front_view(
        raw_xyz,
        raw_rgb,
        OUTPUT_DIR / "frame_middle_raw4096_front.png",
        f"Frame {frame_index}: raw 4096 — front view",
        point_size=3,
    )

    save_front_view(
        fps_xyz,
        fps_rgb,
        OUTPUT_DIR / "frame_middle_fps512_front.png",
        f"Frame {frame_index}: FPS 512 — front view",
        point_size=12,
    )

    save_top_view(
        raw_xyz,
        raw_rgb,
        OUTPUT_DIR / "frame_middle_raw4096_top.png",
        f"Frame {frame_index}: raw 4096 — top view",
        point_size=3,
    )

    save_top_view(
        fps_xyz,
        fps_rgb,
        OUTPUT_DIR / "frame_middle_fps512_top.png",
        f"Frame {frame_index}: FPS 512 — top view",
        point_size=12,
    )

    save_3d_view(
        raw_xyz,
        raw_rgb,
        OUTPUT_DIR / "frame_middle_raw4096_3d.png",
        f"Frame {frame_index}: raw 4096 — 3D view",
        point_size=3,
    )

    save_3d_view(
        fps_xyz,
        fps_rgb,
        OUTPUT_DIR / "frame_middle_fps512_3d.png",
        f"Frame {frame_index}: FPS 512 — 3D view",
        point_size=14,
    )

    print()
    print("Saved inspection images to:")
    print(OUTPUT_DIR)

    for path in sorted(OUTPUT_DIR.glob("*.png")):
        print(" ", path.name)


if __name__ == "__main__":
    main()
