#!/usr/bin/env python3
"""
Capture one live ZED point cloud using the exact preprocessing used by the
trained ManiFlow policy, then save diagnostic files.

This node creates no publishers and sends no commands to either robot.
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from maniflow_shadow_node import (
    CAMERA_INFO_TOPIC,
    DEPTH_TOPIC,
    MAX_SYNC_NS,
    RGB_TOPIC,
    decode_depth,
    decode_rgb,
    make_point_cloud,
    stamp_to_ns,
)

OUTPUT_DIR = Path(
    "/home/cartin/ManiFlow_Policy/ManiFlow/data/outputs/"
    "cable_train_fixed/pointcloud_check"
)


class PointCloudCaptureNode(Node):
    def __init__(self):
        super().__init__("maniflow_pointcloud_capture")
        self.camera_matrix = None
        self.rgb = None
        self.depth = None
        self.rng = np.random.default_rng(0)
        self.saved = False
        self.started = time.monotonic()

        self.create_subscription(
            CameraInfo,
            CAMERA_INFO_TOPIC,
            self.camera_info_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            RGB_TOPIC,
            self.rgb_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            DEPTH_TOPIC,
            self.depth_callback,
            qos_profile_sensor_data,
        )

        self.timer = self.create_timer(0.05, self.try_capture)

        self.get_logger().info(
            "Waiting for one synchronized ZED RGB/depth observation."
        )
        self.get_logger().info(
            "No publishers or robot command interfaces were created."
        )

    def camera_info_callback(self, msg):
        self.camera_matrix = np.asarray(
            msg.k,
            dtype=np.float32,
        ).reshape(3, 3)

    def rgb_callback(self, msg):
        self.rgb = (msg, stamp_to_ns(msg.header.stamp))

    def depth_callback(self, msg):
        self.depth = (msg, stamp_to_ns(msg.header.stamp))

    def try_capture(self):
        if self.saved:
            return

        if time.monotonic() - self.started > 20.0:
            raise RuntimeError(
                "Timed out after 20 seconds waiting for usable ZED data."
            )

        if (
            self.camera_matrix is None
            or self.rgb is None
            or self.depth is None
        ):
            return

        rgb_msg, rgb_stamp = self.rgb
        depth_msg, depth_stamp = self.depth
        sync_ns = abs(rgb_stamp - depth_stamp)

        if sync_ns > MAX_SYNC_NS:
            return

        rgb = decode_rgb(rgb_msg)
        depth = decode_depth(depth_msg)

        point_cloud = make_point_cloud(
            depth,
            rgb,
            self.camera_matrix,
            self.rng,
        )

        if point_cloud is None:
            finite = depth[np.isfinite(depth)]
            if finite.size:
                self.get_logger().warning(
                    "No valid 0.1-2.0 m depth points. "
                    f"Finite range: {float(finite.min()):.4f} to "
                    f"{float(finite.max()):.4f} m"
                )
            else:
                self.get_logger().warning(
                    "Depth frame contains no finite values."
                )
            return

        self.save_outputs(point_cloud, rgb, depth, sync_ns)
        self.saved = True
        self.get_logger().info("Point-cloud diagnostics saved.")

    def save_outputs(self, point_cloud, rgb, depth, sync_ns):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        np.savez(
            OUTPUT_DIR / "live_pointcloud_snapshot.npz",
            point_cloud=point_cloud,
            camera_matrix=self.camera_matrix,
            rgb=rgb,
            depth=depth,
            sync_ms=np.float32(sync_ns / 1e6),
        )

        xyz = point_cloud[:, :3]
        rgb_float = point_cloud[:, 3:]
        rgb_uint8 = np.clip(
            np.rint(rgb_float * 255.0),
            0,
            255,
        ).astype(np.uint8)

        ply_path = OUTPUT_DIR / "live_pointcloud_snapshot.ply"
        with ply_path.open("w", encoding="utf-8") as file:
            file.write("ply\n")
            file.write("format ascii 1.0\n")
            file.write(f"element vertex {len(xyz)}\n")
            file.write("property float x\n")
            file.write("property float y\n")
            file.write("property float z\n")
            file.write("property uchar red\n")
            file.write("property uchar green\n")
            file.write("property uchar blue\n")
            file.write("end_header\n")

            for point, color in zip(xyz, rgb_uint8):
                file.write(
                    f"{point[0]:.7f} {point[1]:.7f} {point[2]:.7f} "
                    f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
                )

        figure = plt.figure(figsize=(9, 7))
        axis = figure.add_subplot(111, projection="3d")
        axis.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=5)
        axis.set_xlabel("X in camera frame (m)")
        axis.set_ylabel("Y in camera frame (m)")
        axis.set_zlabel("Z depth (m)")
        axis.set_title("Live 1,024-point ManiFlow input")
        axis.view_init(elev=-70, azim=-90)
        figure.tight_layout()
        figure.savefig(
            OUTPUT_DIR / "live_pointcloud_3d.png",
            dpi=180,
        )
        plt.close(figure)

        figure = plt.figure(figsize=(9, 7))
        axis = figure.add_subplot(111)
        axis.scatter(xyz[:, 0], xyz[:, 2], s=5)
        axis.set_xlabel("X in camera frame (m)")
        axis.set_ylabel("Z depth (m)")
        axis.set_title("Live ManiFlow point cloud: X-Z projection")
        axis.set_aspect("equal", adjustable="box")
        figure.tight_layout()
        figure.savefig(
            OUTPUT_DIR / "live_pointcloud_xz.png",
            dpi=180,
        )
        plt.close(figure)

        print("\nPoint-cloud summary")
        print("-------------------")
        print("Shape:", point_cloud.shape)
        print("Finite:", np.isfinite(point_cloud).all())
        print("RGB/depth synchronization:", sync_ns / 1e6, "ms")
        print("XYZ minimum:", xyz.min(axis=0))
        print("XYZ maximum:", xyz.max(axis=0))
        print("XYZ mean:", xyz.mean(axis=0))
        print("Depth below 0.5 m:", int(np.count_nonzero(xyz[:, 2] < 0.5)))
        print(
            "Depth from 0.5 to 1.0 m:",
            int(np.count_nonzero(
                (xyz[:, 2] >= 0.5) & (xyz[:, 2] <= 1.0)
            )),
        )
        print("Depth above 1.0 m:", int(np.count_nonzero(xyz[:, 2] > 1.0)))
        print("\nSaved files:")
        for path in sorted(OUTPUT_DIR.iterdir()):
            print(path)


def main():
    rclpy.init()
    node = PointCloudCaptureNode()

    try:
        while rclpy.ok() and not node.saved:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        print("\nCapture cancelled.")
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass

        if rclpy.ok():
            rclpy.shutdown()

        print("No robot commands were sent.")


if __name__ == "__main__":
    main()
