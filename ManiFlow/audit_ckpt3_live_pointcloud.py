#!/usr/bin/env python3

import os
os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
os.environ.setdefault("ROS_DOMAIN_ID", "3")

import argparse
import time
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

import deploy_fps512_rgb_vggt_ckpt3 as deploy


class Capture(Node):
    def __init__(self, output_dir: Path, timeout_s: float):
        super().__init__("audit_ckpt3_live_pointcloud_v2")
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.start_wall = time.monotonic()

        self.camera_matrix = None
        self.rgb_queue = deque(maxlen=90)
        self.depth_queue = deque(maxlen=90)
        self.rgb_count = 0
        self.depth_count = 0
        self.best_sync_ns = None
        self.done = False
        self.error = None

        self.create_subscription(
            CameraInfo,
            deploy.CAMERA_INFO_TOPIC,
            self.on_camera_info,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            deploy.RGB_TOPIC,
            self.on_rgb,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            deploy.DEPTH_TOPIC,
            self.on_depth,
            qos_profile_sensor_data,
        )
        self.create_timer(0.05, self.try_capture)

    def on_camera_info(self, msg: CameraInfo):
        self.camera_matrix = np.asarray(msg.k, dtype=np.float32).reshape(3, 3)

    def on_rgb(self, msg: Image):
        self.rgb_count += 1
        self.rgb_queue.append((deploy.stamp_to_ns(msg.header.stamp), msg))

    def on_depth(self, msg: Image):
        self.depth_count += 1
        self.depth_queue.append((deploy.stamp_to_ns(msg.header.stamp), msg))

    def closest_pair(self):
        if not self.rgb_queue or not self.depth_queue:
            return None

        best = None
        for rgb_stamp, rgb_msg in self.rgb_queue:
            for depth_stamp, depth_msg in self.depth_queue:
                offset = abs(rgb_stamp - depth_stamp)
                if best is None or offset < best[0]:
                    best = (offset, rgb_stamp, rgb_msg, depth_stamp, depth_msg)
        return best

    def try_capture(self):
        if self.done:
            return

        pair = self.closest_pair()
        if pair is not None:
            sync_ns, rgb_stamp, rgb_msg, depth_stamp, depth_msg = pair
            if self.best_sync_ns is None or sync_ns < self.best_sync_ns:
                self.best_sync_ns = sync_ns

            if self.camera_matrix is not None and sync_ns <= deploy.MAX_SYNC_NS:
                try:
                    self.capture(rgb_msg, depth_msg, rgb_stamp, depth_stamp, sync_ns)
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.done = True
                return

        if time.monotonic() - self.start_wall > self.timeout_s:
            best_ms = (
                "none" if self.best_sync_ns is None
                else f"{self.best_sync_ns / 1e6:.3f} ms"
            )
            self.error = (
                f"Timed out after {self.timeout_s:.1f}s. "
                f"camera_info={'yes' if self.camera_matrix is not None else 'no'}, "
                f"RGB messages={self.rgb_count}, depth messages={self.depth_count}, "
                f"best RGB/depth timestamp offset={best_ms}, "
                f"allowed={deploy.MAX_SYNC_NS / 1e6:.1f} ms."
            )
            self.done = True

    def capture(self, rgb_msg, depth_msg, rgb_stamp, depth_stamp, sync_ns):
        rgb = deploy.decode_rgb(rgb_msg)
        depth = deploy.decode_depth(depth_msg)
        cloud = deploy.make_point_cloud(
            depth=depth,
            rgb=rgb,
            camera_matrix=self.camera_matrix,
            rng=np.random.default_rng(0),
            z_min=deploy.POINT_Z_MIN,
            z_max=deploy.POINT_Z_MAX,
            y_min=deploy.POINT_Y_MIN,
            y_max=deploy.POINT_Y_MAX,
        )

        if cloud.shape != (4096, 6):
            raise RuntimeError(f"Unexpected point-cloud shape: {cloud.shape}")
        if not np.isfinite(cloud).all():
            raise RuntimeError("Point cloud contains NaN or infinity")

        xyz = cloud[:, :3]
        colors = np.clip(cloud[:, 3:], 0.0, 1.0)

        np.savez_compressed(
            self.output_dir / "live_pointcloud_4096.npz",
            point_cloud=cloud,
            camera_matrix=self.camera_matrix,
            rgb_stamp_ns=np.int64(rgb_stamp),
            depth_stamp_ns=np.int64(depth_stamp),
            sync_offset_ns=np.int64(sync_ns),
        )
        plt.imsave(self.output_dir / "live_rgb.png", rgb)

        plt.figure(figsize=(10, 8))
        plt.scatter(xyz[:, 0], -xyz[:, 1], c=colors, s=6)
        plt.xlabel("Camera X (m)")
        plt.ylabel("-Camera Y (m)")
        plt.title("Checkpoint #3 live cropped cloud — front view")
        plt.axis("equal")
        plt.tight_layout()
        plt.savefig(self.output_dir / "live_pointcloud_front.png", dpi=180)
        plt.close()

        plt.figure(figsize=(10, 8))
        plt.scatter(xyz[:, 0], xyz[:, 2], c=colors, s=6)
        plt.xlabel("Camera X (m)")
        plt.ylabel("Camera Z / depth (m)")
        plt.title("Checkpoint #3 live cropped cloud — top view")
        plt.tight_layout()
        plt.savefig(self.output_dir / "live_pointcloud_top.png", dpi=180)
        plt.close()

        print("========== LIVE POINT-CLOUD CAPTURE PASSED ==========")
        print("shape:", cloud.shape)
        print("dtype:", cloud.dtype)
        print("X range:", float(xyz[:, 0].min()), "to", float(xyz[:, 0].max()))
        print("Y range:", float(xyz[:, 1].min()), "to", float(xyz[:, 1].max()))
        print("Z range:", float(xyz[:, 2].min()), "to", float(xyz[:, 2].max()))
        print("RGB/depth sync:", sync_ns / 1e6, "ms")
        print("RGB messages seen:", self.rgb_count)
        print("Depth messages seen:", self.depth_count)
        print("output:", self.output_dir)
        self.done = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    rclpy.init()
    node = Capture(args.output_dir, args.timeout)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    if node.error:
        raise RuntimeError(node.error)


if __name__ == "__main__":
    main()
