from __future__ import annotations

import json
import pickle
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class CableEpisodicDataset(Dataset):
    def __init__(
        self,
        episode_ids,
        dataset_root,
        camera_names,
        norm_stats,
        chunk_size,
        image_size_hw=None,
        deterministic=False,
    ):
        self.episode_ids = [int(x) for x in episode_ids]
        self.dataset_root = Path(dataset_root)
        self.camera_names = list(camera_names)
        self.chunk_size = int(chunk_size)
        self.is_sim = False
        self.image_size_hw = (
            tuple(int(x) for x in image_size_hw)
            if image_size_hw is not None
            else None
        )
        self.deterministic = bool(deterministic)

        self.qpos_mean = torch.as_tensor(
            norm_stats["qpos_mean"], dtype=torch.float32
        )
        self.qpos_std = torch.as_tensor(
            norm_stats["qpos_std"], dtype=torch.float32
        )
        self.action_mean = torch.as_tensor(
            norm_stats["action_mean"], dtype=torch.float32
        )
        self.action_std = torch.as_tensor(
            norm_stats["action_std"], dtype=torch.float32
        )

    def __len__(self):
        return len(self.episode_ids)

    def sample(self, index, start_ts=None):
        episode_id = self.episode_ids[index]
        path = self.dataset_root / f"episode_{episode_id}.hdf5"

        with h5py.File(path, "r") as file:
            episode_len = int(file["action"].shape[0])

            if start_ts is None:
                start_ts = (
                    episode_len // 2
                    if self.deterministic
                    else int(np.random.randint(episode_len))
                )
            else:
                start_ts = int(start_ts)

            if not 0 <= start_ts < episode_len:
                raise IndexError(
                    f"start_ts {start_ts} outside episode length "
                    f"{episode_len}"
                )

            qpos = np.asarray(
                file["observations/qpos"][start_ts],
                dtype=np.float32,
            )

            images = np.stack(
                [
                    np.asarray(
                        file[f"observations/images/{camera}"][
                            start_ts
                        ],
                        dtype=np.uint8,
                    )
                    for camera in self.camera_names
                ],
                axis=0,
            )

            action_end = min(
                start_ts + self.chunk_size,
                episode_len,
            )
            action = np.asarray(
                file["action"][start_ts:action_end],
                dtype=np.float32,
            )

        valid_length = len(action)

        padded_action = np.zeros(
            (self.chunk_size, 14),
            dtype=np.float32,
        )
        padded_action[:valid_length] = action

        is_pad = np.ones(
            self.chunk_size,
            dtype=np.bool_,
        )
        is_pad[:valid_length] = False

        image_data = torch.from_numpy(images).permute(
            0, 3, 1, 2
        ).float() / 255.0

        if self.image_size_hw is not None:
            image_data = F.interpolate(
                image_data,
                size=self.image_size_hw,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )

        qpos_data = torch.from_numpy(qpos)
        action_data = torch.from_numpy(padded_action)
        is_pad_data = torch.from_numpy(is_pad)

        qpos_data = (
            qpos_data - self.qpos_mean
        ) / self.qpos_std

        action_data = (
            action_data - self.action_mean
        ) / self.action_std

        # Padded targets should be zero in normalized space.
        action_data[is_pad_data] = 0.0

        return (
            image_data,
            qpos_data,
            action_data,
            is_pad_data,
        )

    def __getitem__(self, index):
        return self.sample(index)


def build_cable_dataloaders(
    contract_path,
    batch_size_train,
    batch_size_val,
    num_workers=0,
):
    contract_path = Path(contract_path)

    contract = json.loads(
        contract_path.read_text(encoding="utf-8")
    )

    split = json.loads(
        Path(contract["split_path"]).read_text(
            encoding="utf-8"
        )
    )

    with Path(contract["dataset_stats_path"]).open("rb") as file:
        norm_stats = pickle.load(file)

    common = {
        "dataset_root": contract["dataset_root"],
        "camera_names": contract["camera_names"],
        "norm_stats": norm_stats,
        "chunk_size": contract["chunk_size"],
        "image_size_hw": contract["image_size_hw"],
    }

    train_dataset = CableEpisodicDataset(
        split["train_episode_ids"],
        deterministic=False,
        **common,
    )

    validation_dataset = CableEpisodicDataset(
        split["validation_episode_ids"],
        deterministic=True,
        **common,
    )

    loader_options = {
        "num_workers": int(num_workers),
        "pin_memory": True,
    }

    if num_workers > 0:
        loader_options["prefetch_factor"] = 2
        loader_options["persistent_workers"] = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        shuffle=True,
        **loader_options,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size_val,
        shuffle=False,
        **loader_options,
    )

    return (
        train_loader,
        validation_loader,
        norm_stats,
        False,
        train_dataset,
        validation_dataset,
    )
