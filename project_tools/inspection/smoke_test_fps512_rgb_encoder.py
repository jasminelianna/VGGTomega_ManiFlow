#!/usr/bin/env python3

import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from omegaconf import OmegaConf


REPO_ROOT = Path("/home/cartin/workspaces/VGGT_ManiFlow_Perception")
MANIFLOW_ROOT = REPO_ROOT / "ManiFlow"

sys.path.insert(0, str(MANIFLOW_ROOT))

from maniflow.model.vision_3d.pointnet_extractor import DP3Encoder


CONFIG_PATH = (
    MANIFLOW_ROOT
    / "maniflow/config/maniflow_pointcloud_policy_cable_fps512.yaml"
)

ZARR_PATH = Path(
    "/home/cartin/workspaces/ManiFlow_Policy/zarr/8jul(2).zarr"
)


def main():
    print("=" * 72)
    print("FPS512 + RGB MANIFLOW ENCODER SMOKE TEST")
    print("=" * 72)

    cfg = OmegaConf.load(CONFIG_PATH)

    root = zarr.open(str(ZARR_PATH), mode="r")
    pc = np.asarray(
        root["data"]["point_cloud"][0],
        dtype=np.float32,
    )

    print("Raw Zarr point cloud:", pc.shape)
    print("RGB range:", pc[:, 3:6].min(), "to", pc[:, 3:6].max())

    observation_space = {
        "point_cloud": pc.shape,
        "agent_pos": (14,),
    }

    encoder = DP3Encoder(
        observation_space=observation_space,
        pointcloud_encoder_cfg=cfg.policy.pointcloud_encoder_cfg,
        use_pc_color=cfg.policy.use_pc_color,
        downsample_points=cfg.policy.downsample_points,
    )

    encoder.eval()
    encoder = encoder.cpu()

    observations = {
        "point_cloud": torch.from_numpy(pc).unsqueeze(0),
        "agent_pos": torch.zeros((1, 14), dtype=torch.float32),
    }

    with torch.no_grad():
        output = encoder(observations)

    print()
    print("=" * 72)
    print("RESULT")
    print("=" * 72)
    print("Configured visual_cond_len:", cfg.policy.visual_cond_len)
    print("Configured FPS num_points:", cfg.policy.pointcloud_encoder_cfg.num_points)
    print("use_pc_color:", cfg.policy.use_pc_color)
    print("downsample_points:", cfg.policy.downsample_points)
    print()
    print("Encoder input shape:", observations["point_cloud"].shape)
    print("Encoder output shape:", output.shape)
    print("Finite output:", torch.isfinite(output).all().item())
    print("=" * 72)

    assert pc.shape == (4096, 6)
    assert cfg.policy.visual_cond_len == 512
    assert cfg.policy.pointcloud_encoder_cfg.num_points == 512
    assert cfg.policy.use_pc_color is True
    assert output.shape[1] == 512
    assert torch.isfinite(output).all()

    print()
    print("PASS: 4096 XYZRGB -> FPS 512 -> RGB point encoder")


if __name__ == "__main__":
    main()
