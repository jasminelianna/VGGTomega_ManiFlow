import numpy as np
import torch
import zarr

from maniflow.dataset.robotwin_dataset import RoboTwinDataset


class RoboTwinVGGTDataset(RoboTwinDataset):
    def __init__(self, *args, vggt_zarr_path=None, **kwargs):
        super().__init__(*args, **kwargs)

        if vggt_zarr_path is None:
            raise ValueError("Missing vggt_zarr_path")

        self.vggt_root = zarr.open(str(vggt_zarr_path), mode="r")
        self.vggt_scene_tokens = self.vggt_root["data"]["vggt_scene_tokens"]

        n_base = self.replay_buffer["action"].shape[0]
        n_vggt = self.vggt_scene_tokens.shape[0]
        assert n_base == n_vggt, (n_base, n_vggt)

        print("Loaded VGGT scene tokens:", self.vggt_scene_tokens.shape)

    def __getitem__(self, idx):
        data = super().__getitem__(idx)

        bs, be, ss, se = self.sampler.indices[idx]
        tok = self.vggt_scene_tokens[bs:be].astype(np.float32)

        if ss > 0 or se < self.horizon:
            padded = np.zeros((self.horizon,) + tok.shape[1:], dtype=np.float32)
            if ss > 0:
                padded[:ss] = tok[0]
            if se < self.horizon:
                padded[se:] = tok[-1]
            padded[ss:se] = tok
            tok = padded

        data["obs"]["vggt_scene_tokens"] = torch.from_numpy(tok)
        return data
