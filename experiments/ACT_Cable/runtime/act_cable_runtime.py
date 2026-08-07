from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class ACTCablePreprocessor:
    def __init__(self, contract_path):
        contract_path = Path(contract_path)

        self.contract = json.loads(
            contract_path.read_text(encoding="utf-8")
        )

        stats_path = Path(
            self.contract["dataset_stats_path"]
        )

        with stats_path.open("rb") as file:
            self.stats = pickle.load(file)

        self.image_size_hw = tuple(
            int(value)
            for value in self.contract["image_size_hw"]
        )

        self.qpos_mean = torch.as_tensor(
            self.stats["qpos_mean"],
            dtype=torch.float32,
        )

        self.qpos_std = torch.as_tensor(
            self.stats["qpos_std"],
            dtype=torch.float32,
        )

        self.action_mean = torch.as_tensor(
            self.stats["action_mean"],
            dtype=torch.float32,
        )

        self.action_std = torch.as_tensor(
            self.stats["action_std"],
            dtype=torch.float32,
        )

    @staticmethod
    def bgra_to_rgb(image_bgra):
        image_bgra = np.asarray(image_bgra)

        if image_bgra.ndim != 3:
            raise ValueError(
                f"Expected HWC image, got {image_bgra.shape}"
            )

        if image_bgra.shape[2] != 4:
            raise ValueError(
                f"Expected BGRA image, got {image_bgra.shape}"
            )

        return np.ascontiguousarray(
            image_bgra[..., [2, 1, 0]],
            dtype=np.uint8,
        )

    def preprocess_rgb(self, image_rgb):
        image_rgb = np.asarray(image_rgb)

        if image_rgb.ndim != 3:
            raise ValueError(
                f"Expected HWC RGB image, got {image_rgb.shape}"
            )

        if image_rgb.shape[2] != 3:
            raise ValueError(
                f"Expected 3 channels, got {image_rgb.shape}"
            )

        if image_rgb.dtype != np.uint8:
            raise TypeError(
                f"Expected uint8 RGB image, got {image_rgb.dtype}"
            )

        image_rgb = np.ascontiguousarray(image_rgb)

        tensor = torch.from_numpy(image_rgb)
        tensor = tensor.permute(2, 0, 1).float() / 255.0

        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=self.image_size_hw,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

        # Batch, camera, channel, height, width.
        return tensor.unsqueeze(1)

    def preprocess_qpos(self, qpos):
        qpos = np.asarray(qpos, dtype=np.float32)

        if qpos.shape != (14,):
            raise ValueError(
                f"Expected qpos shape (14,), got {qpos.shape}"
            )

        tensor = torch.from_numpy(qpos)

        tensor = (
            tensor - self.qpos_mean
        ) / self.qpos_std

        return tensor.unsqueeze(0)

    def normalize_actions(self, actions):
        tensor = torch.as_tensor(
            actions,
            dtype=torch.float32,
        )

        if tensor.shape[-1] != 14:
            raise ValueError(
                f"Expected final dimension 14, got {tensor.shape}"
            )

        return (
            tensor - self.action_mean
        ) / self.action_std

    def denormalize_actions(self, actions):
        tensor = torch.as_tensor(
            actions,
            dtype=torch.float32,
        )

        if tensor.shape[-1] != 14:
            raise ValueError(
                f"Expected final dimension 14, got {tensor.shape}"
            )

        return (
            tensor * self.action_std
            + self.action_mean
        )
