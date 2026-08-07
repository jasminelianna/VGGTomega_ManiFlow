#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import zarr


def main():
    parser = argparse.ArgumentParser(
        description="Export one point-cloud frame from a ManiFlow Zarr dataset."
    )
    parser.add_argument("zarr_path", help="Path to the .zarr dataset")
    parser.add_argument(
        "array_key",
        help="Point-cloud key, for example data/point_cloud",
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=0,
        help="Global frame index to export",
    )
    parser.add_argument(
        "--output",
        default="pointcloud_frame.ply",
        help="Output .ply filename",
    )
    args = parser.parse_args()

    zarr_path = Path(args.zarr_path).expanduser()
    output_path = Path(args.output).expanduser()

    if not zarr_path.exists():
        raise FileNotFoundError(f"Zarr dataset not found: {zarr_path}")

    root = zarr.open(str(zarr_path), mode="r")

    if args.array_key not in root:
        raise KeyError(
            f"Array key '{args.array_key}' was not found. "
            "Run the array-listing command first."
        )

    array = root[args.array_key]

    print(f"Dataset array: {args.array_key}")
    print(f"Complete shape: {array.shape}")
    print(f"Data type: {array.dtype}")

    if array.ndim == 3:
        if not 0 <= args.frame < array.shape[0]:
            raise IndexError(
                f"Frame {args.frame} is invalid. "
                f"Valid range: 0 to {array.shape[0] - 1}"
            )

        cloud_array = np.asarray(array[args.frame])

    elif array.ndim == 2:
        cloud_array = np.asarray(array)

    else:
        raise ValueError(
            f"Expected shape [T, N, C] or [N, C], got {array.shape}"
        )

    if cloud_array.shape[1] < 3:
        raise ValueError(
            f"Point-cloud rows need at least XYZ, got {cloud_array.shape}"
        )

    xyz = cloud_array[:, :3].astype(np.float64)

    valid = np.isfinite(xyz).all(axis=1)
    valid &= np.linalg.norm(xyz, axis=1) > 1e-8

    xyz = xyz[valid]
    cloud_array = cloud_array[valid]

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(xyz)

    if cloud_array.shape[1] >= 6:
        rgb = cloud_array[:, 3:6].astype(np.float64)

        if rgb.size > 0 and np.nanmax(rgb) > 1.5:
            rgb /= 255.0

        rgb = np.clip(rgb, 0.0, 1.0)
        point_cloud.colors = o3d.utility.Vector3dVector(rgb)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = o3d.io.write_point_cloud(
        str(output_path),
        point_cloud,
        write_ascii=False,
        compressed=False,
    )

    if not success:
        raise RuntimeError(f"Failed to write {output_path}")

    print(f"\nFrame exported: {args.frame}")
    print(f"Valid points: {len(xyz)}")
    print(f"Output: {output_path.resolve()}")

    o3d.visualization.draw_geometries(
        [point_cloud],
        window_name=f"ManiFlow training cloud — frame {args.frame}",
        width=1280,
        height=720,
    )


if __name__ == "__main__":
    main()
