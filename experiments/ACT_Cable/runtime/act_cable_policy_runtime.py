from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from act_cable_runtime import ACTCablePreprocessor


class ACTCablePolicyRuntime:
    def __init__(
        self,
        training_contract_path,
        policy_config_path,
        checkpoint_path=None,
        device="cuda:0",
        load_now=False,
    ):
        self.training_contract_path = Path(
            training_contract_path
        )
        self.policy_config_path = Path(
            policy_config_path
        )

        self.preprocessor = ACTCablePreprocessor(
            self.training_contract_path
        )

        self.runtime_config = json.loads(
            self.policy_config_path.read_text(
                encoding="utf-8"
            )
        )

        self.policy_config = dict(
            self.runtime_config["policy_config"]
        )

        self.device = torch.device(device)
        self.policy = None
        self.checkpoint_path = None
        self.checkpoint_sha256 = None

        # Hard safety lock. This class never sends robot commands.
        self.commands_enabled = False

        if checkpoint_path is not None and load_now:
            self.load_checkpoint(checkpoint_path)

    @property
    def ready(self):
        return self.policy is not None

    @staticmethod
    def sha256(path):
        digest = hashlib.sha256()

        with Path(path).open("rb") as file:
            for block in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                digest.update(block)

        return digest.hexdigest()

    def load_checkpoint(self, checkpoint_path):
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        if self.device.type != "cuda":
            raise RuntimeError(
                "This upstream ACT build currently constructs "
                "the model on CUDA."
            )

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        # ACT's internal builder parses required CLI arguments.
        previous_argv = list(sys.argv)

        sys.argv = [
            sys.argv[0],
            "--ckpt_dir",
            str(checkpoint_path.parent),
            "--policy_class",
            "ACT",
            "--task_name",
            "act_cable_runtime",
            "--seed",
            "0",
            "--num_epochs",
            "1",
        ]

        try:
            from policy import ACTPolicy

            policy = ACTPolicy(self.policy_config)
        finally:
            sys.argv = previous_argv

        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        if not isinstance(state_dict, dict):
            raise TypeError(
                "Checkpoint is not a PyTorch state dictionary"
            )

        policy.load_state_dict(
            state_dict,
            strict=True,
        )

        policy = policy.to(self.device)
        policy.eval()

        self.policy = policy
        self.checkpoint_path = checkpoint_path
        self.checkpoint_sha256 = self.sha256(
            checkpoint_path
        )

    def predict(self, image_rgb, qpos):
        if not self.ready:
            raise RuntimeError(
                "No trained ACT checkpoint is loaded"
            )

        image_tensor = (
            self.preprocessor
            .preprocess_rgb(image_rgb)
            .to(self.device)
        )

        qpos_tensor = (
            self.preprocessor
            .preprocess_qpos(qpos)
            .to(self.device)
        )

        with torch.inference_mode():
            normalized_actions = self.policy(
                qpos_tensor,
                image_tensor,
            )

        expected_shape = (
            1,
            int(self.policy_config["num_queries"]),
            14,
        )

        if tuple(normalized_actions.shape) != expected_shape:
            raise RuntimeError(
                f"Expected {expected_shape}, got "
                f"{tuple(normalized_actions.shape)}"
            )

        if not torch.isfinite(normalized_actions).all():
            raise RuntimeError(
                "Policy produced NaN or Inf"
            )

        actions = self.preprocessor.denormalize_actions(
            normalized_actions.detach().cpu()
        )

        actions = actions.squeeze(0).numpy().astype(
            np.float32,
            copy=False,
        )

        if not np.isfinite(actions).all():
            raise RuntimeError(
                "Denormalized actions contain NaN or Inf"
            )

        return actions

    def status(self):
        return {
            "ready": self.ready,
            "commands_enabled": self.commands_enabled,
            "checkpoint_path": (
                str(self.checkpoint_path)
                if self.checkpoint_path is not None
                else None
            ),
            "checkpoint_sha256": self.checkpoint_sha256,
            "chunk_size": int(
                self.policy_config["num_queries"]
            ),
            "camera_names": list(
                self.policy_config["camera_names"]
            ),
            "device": str(self.device),
        }
