#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch


REPO_ROOT = Path("/home/cartin/workspaces/ACT_Cable/act")
REPORT_PATH = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "act_model_smoke_test.json"
)

if not REPO_ROOT.is_dir():
    raise FileNotFoundError(f"ACT repository missing: {REPO_ROOT}")

# The official ACT builder internally constructs an argparse parser
# containing required command-line fields before applying overrides.
# Supply harmless placeholders for that parser.
sys.argv = [
    sys.argv[0],
    "--ckpt_dir",
    "/tmp/act_cable_smoke",
    "--policy_class",
    "ACT",
    "--task_name",
    "act_cable_smoke",
    "--seed",
    "0",
    "--num_epochs",
    "1",
]

sys.path.insert(0, str(REPO_ROOT))

from policy import ACTPolicy  # noqa: E402


def assert_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"{name} contains NaN or Inf")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    device = torch.device("cuda:0")

    # This K is only for the architecture smoke test.
    # The real training chunk size will be selected after the
    # HDF5 timestamp/duration audit.
    batch_size = 1
    num_cameras = 1
    chunk_size = 32
    state_dim = 14
    height = 240
    width = 320

    policy_config = {
        "lr": 1.0e-5,
        "lr_backbone": 1.0e-5,
        "backbone": "resnet18",
        "num_queries": chunk_size,
        "camera_names": ["zed"],
        "kl_weight": 10,
        "hidden_dim": 512,
        "dim_feedforward": 3200,
        "enc_layers": 4,
        "dec_layers": 7,
        "nheads": 8,
    }

    print("Building official ACT policy...")
    policy = ACTPolicy(policy_config)
    policy = policy.to(device)

    optimizer = policy.configure_optimizers()

    parameter_count = sum(
        parameter.numel()
        for parameter in policy.parameters()
        if parameter.requires_grad
    )

    print(f"Trainable parameters: {parameter_count:,}")

    qpos = torch.randn(
        batch_size,
        state_dim,
        device=device,
        dtype=torch.float32,
    )

    image = torch.rand(
        batch_size,
        num_cameras,
        3,
        height,
        width,
        device=device,
        dtype=torch.float32,
    )

    actions = torch.randn(
        batch_size,
        chunk_size,
        state_dim,
        device=device,
        dtype=torch.float32,
    )

    is_pad = torch.zeros(
        batch_size,
        chunk_size,
        device=device,
        dtype=torch.bool,
    )

    # Mark several trailing targets as padding to verify masking.
    is_pad[:, -5:] = True

    print("Running training forward/backward pass...")

    policy.train()
    optimizer.zero_grad(set_to_none=True)

    losses = policy(
        qpos,
        image,
        actions,
        is_pad,
    )

    required_losses = {"l1", "kl", "loss"}

    if set(losses) != required_losses:
        raise RuntimeError(
            f"Unexpected loss keys: {sorted(losses.keys())}"
        )

    for name, value in losses.items():
        assert_finite_tensor(name, value)

    losses["loss"].backward()

    finite_gradient_tensors = 0
    nonzero_gradient_tensors = 0

    for name, parameter in policy.named_parameters():
        if parameter.grad is None:
            continue

        assert_finite_tensor(f"gradient:{name}", parameter.grad)
        finite_gradient_tensors += 1

        if torch.count_nonzero(parameter.grad).item() > 0:
            nonzero_gradient_tensors += 1

    if finite_gradient_tensors == 0:
        raise RuntimeError("No parameter gradients were produced")

    if nonzero_gradient_tensors == 0:
        raise RuntimeError("All parameter gradients are zero")

    optimizer.step()
    torch.cuda.synchronize()

    print("Running inference pass...")

    policy.eval()

    with torch.inference_mode():
        prediction = policy(qpos, image)

    expected_shape = (
        batch_size,
        chunk_size,
        state_dim,
    )

    if tuple(prediction.shape) != expected_shape:
        raise RuntimeError(
            f"Expected prediction shape {expected_shape}, "
            f"got {tuple(prediction.shape)}"
        )

    assert_finite_tensor("prediction", prediction)

    allocated_gib = (
        torch.cuda.max_memory_allocated(device) / 1024**3
    )
    reserved_gib = (
        torch.cuda.max_memory_reserved(device) / 1024**3
    )

    report = {
        "status": "passed",
        "repository": str(REPO_ROOT),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "camera_names": ["zed"],
        "input_shapes": {
            "qpos": list(qpos.shape),
            "image": list(image.shape),
            "actions": list(actions.shape),
            "is_pad": list(is_pad.shape),
        },
        "prediction_shape": list(prediction.shape),
        "chunk_size_for_smoke_test_only": chunk_size,
        "state_dimension": state_dim,
        "trainable_parameters": parameter_count,
        "losses": {
            name: float(value.detach().cpu())
            for name, value in losses.items()
        },
        "finite_gradient_tensors": finite_gradient_tensors,
        "nonzero_gradient_tensors": nonzero_gradient_tensors,
        "maximum_allocated_vram_gib": allocated_gib,
        "maximum_reserved_vram_gib": reserved_gib,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print()
    print("========== ACT MODEL SMOKE TEST PASSED ==========")
    print(f"Qpos input:       {tuple(qpos.shape)}")
    print(f"Image input:      {tuple(image.shape)}")
    print(f"Action targets:   {tuple(actions.shape)}")
    print(f"Prediction:       {tuple(prediction.shape)}")
    print(f"L1 loss:          {float(losses['l1']):.6f}")
    print(f"KL loss:          {float(losses['kl']):.6f}")
    print(f"Total loss:       {float(losses['loss']):.6f}")
    print(f"Trainable params: {parameter_count:,}")
    print(f"Max VRAM used:    {allocated_gib:.3f} GiB")
    print(f"Report:           {REPORT_PATH}")


if __name__ == "__main__":
    main()
