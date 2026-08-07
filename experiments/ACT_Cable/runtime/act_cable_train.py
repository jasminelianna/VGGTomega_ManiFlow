#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from act_cable_data import CableEpisodicDataset


CONTRACT_PATH = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "act_training_contract.json"
)
POLICY_CONFIG_PATH = Path(
    "/home/cartin/workspaces/ACT_Cable/contracts/"
    "act_policy_config.json"
)


class FixedValidationDataset(Dataset):
    def __init__(self, base_dataset, points_per_episode=16):
        self.base_dataset = base_dataset
        self.samples = []

        for dataset_index, episode_id in enumerate(
            base_dataset.episode_ids
        ):
            path = (
                base_dataset.dataset_root
                / f"episode_{episode_id}.hdf5"
            )

            with h5py.File(path, "r") as file:
                length = int(file["action"].shape[0])

            timesteps = np.unique(
                np.rint(
                    np.linspace(
                        0,
                        length - 1,
                        min(points_per_episode, length),
                    )
                ).astype(np.int64)
            )

            self.samples.extend(
                (dataset_index, int(timestep))
                for timestep in timesteps
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        dataset_index, timestep = self.samples[index]

        return self.base_dataset.sample(
            dataset_index,
            start_ts=timestep,
        )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def loader_options(workers):
    options = {
        "num_workers": workers,
        "pin_memory": True,
    }

    if workers > 0:
        options["prefetch_factor"] = 2
        options["persistent_workers"] = True

    return options


def build_data(args):
    contract = json.loads(
        CONTRACT_PATH.read_text(encoding="utf-8")
    )

    split = json.loads(
        Path(contract["split_path"]).read_text(
            encoding="utf-8"
        )
    )

    with Path(contract["dataset_stats_path"]).open("rb") as file:
        stats = pickle.load(file)

    common = {
        "dataset_root": contract["dataset_root"],
        "camera_names": contract["camera_names"],
        "norm_stats": stats,
        "chunk_size": contract["chunk_size"],
        "image_size_hw": contract["image_size_hw"],
    }

    train_dataset = CableEpisodicDataset(
        split["train_episode_ids"],
        deterministic=False,
        **common,
    )

    validation_base = CableEpisodicDataset(
        split["validation_episode_ids"],
        deterministic=True,
        **common,
    )

    validation_dataset = FixedValidationDataset(
        validation_base,
        points_per_episode=args.val_points,
    )

    options = loader_options(args.workers)

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        **options,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **options,
    )

    return (
        train_loader,
        validation_loader,
        contract,
        split,
    )


def construct_policy(policy_config, checkpoint_dir):
    previous_argv = list(sys.argv)

    sys.argv = [
        sys.argv[0],
        "--ckpt_dir",
        str(checkpoint_dir),
        "--policy_class",
        "ACT",
        "--task_name",
        "act_cable",
        "--seed",
        "0",
        "--num_epochs",
        "1",
    ]

    try:
        from policy import ACTPolicy

        return ACTPolicy(policy_config)
    finally:
        sys.argv = previous_argv


def move_batch(batch, device):
    return tuple(
        tensor.to(
            device,
            non_blocking=True,
        )
        for tensor in batch
    )


def average_losses(sums, count):
    return {
        key: value / count
        for key, value in sums.items()
    }


def validate(policy, loader, device):
    policy.eval()
    sums = {}
    count = 0

    with torch.inference_mode():
        for batch in loader:
            image, qpos, action, is_pad = move_batch(
                batch,
                device,
            )

            losses = policy(
                qpos,
                image,
                action,
                is_pad,
            )

            batch_size = int(image.shape[0])
            count += batch_size

            for key, value in losses.items():
                sums[key] = (
                    sums.get(key, 0.0)
                    + float(value.detach().cpu())
                    * batch_size
                )

    return average_losses(sums, count)


def atomic_save(value, path):
    path = Path(path)
    temporary = Path(str(path) + ".tmp")

    torch.save(value, temporary)
    os.replace(temporary, path)


def run_smoke(args):
    set_seed(args.seed)

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, _ = build_data(args)

    runtime_config = json.loads(
        POLICY_CONFIG_PATH.read_text(encoding="utf-8")
    )
    policy_config = runtime_config["policy_config"]

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)

    policy = construct_policy(
        policy_config,
        output,
    ).to(device)

    optimizer = policy.configure_optimizers()

    image, qpos, action, is_pad = move_batch(
        next(iter(train_loader)),
        device,
    )

    assert image.shape == (
        args.batch_size,
        1,
        3,
        288,
        512,
    )
    assert qpos.shape == (args.batch_size, 14)
    assert action.shape == (
        args.batch_size,
        60,
        14,
    )

    policy.train()
    optimizer.zero_grad(set_to_none=True)

    losses = policy(
        qpos,
        image,
        action,
        is_pad,
    )

    for value in losses.values():
        assert torch.isfinite(value).all()

    losses["loss"].backward()

    gradient_count = sum(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in policy.parameters()
    )

    if gradient_count == 0:
        raise RuntimeError("No finite gradients produced")

    optimizer.step()

    policy.eval()

    with torch.inference_mode():
        prediction_before = policy(
            qpos,
            image,
        ).detach().cpu()

    checkpoint = output / "phase7c_smoke.ckpt"
    atomic_save(policy.state_dict(), checkpoint)

    del optimizer
    del policy
    torch.cuda.empty_cache()

    reloaded = construct_policy(
        policy_config,
        output,
    ).to(device)

    reloaded.load_state_dict(
        torch.load(
            checkpoint,
            map_location="cpu",
        ),
        strict=True,
    )
    reloaded.eval()

    with torch.inference_mode():
        prediction_after = reloaded(
            qpos,
            image,
        ).detach().cpu()

    reload_error = float(
        torch.max(
            torch.abs(
                prediction_before
                - prediction_after
            )
        )
    )

    if reload_error != 0.0:
        raise RuntimeError(
            f"Checkpoint reload mismatch: {reload_error}"
        )

    validation = validate(
        reloaded,
        val_loader,
        device,
    )

    peak_vram = (
        torch.cuda.max_memory_allocated(device)
        / 1024**3
    )

    print()
    print("========== PHASE 7C GPU SMOKE PASSED ==========")
    print(f"Batch size:              {args.batch_size}")
    print(f"Image batch:             {tuple(image.shape)}")
    print(f"Action batch:            {tuple(action.shape)}")
    print(f"Training loss:           {float(losses['loss']):.6f}")
    print(f"Validation samples:      {len(val_loader.dataset)}")
    print(f"Validation loss:         {validation['loss']:.6f}")
    print(f"Checkpoint reload error: {reload_error:.12f}")
    print(f"Peak allocated VRAM:     {peak_vram:.3f} GiB")
    print(f"Checkpoint:              {checkpoint}")


def run_training(args):
    set_seed(args.seed)

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    state_path = output / "training_state_last.pt"

    if state_path.exists() and not args.resume:
        raise RuntimeError(
            f"Existing training state found:\n{state_path}\n"
            "Use --resume or choose a new output directory."
        )

    train_loader, val_loader, contract, split = (
        build_data(args)
    )

    runtime_config = json.loads(
        POLICY_CONFIG_PATH.read_text(encoding="utf-8")
    )
    policy_config = runtime_config["policy_config"]

    shutil.copy2(CONTRACT_PATH, output)
    shutil.copy2(POLICY_CONFIG_PATH, output)
    shutil.copy2(
        contract["dataset_stats_path"],
        output / "dataset_stats.pkl",
    )
    shutil.copy2(
        contract["split_path"],
        output / "act_train_val_split.json",
    )

    run_config = vars(args).copy()
    run_config["training_samples_per_epoch"] = len(
        train_loader.dataset
    )
    run_config["validation_samples"] = len(
        val_loader.dataset
    )

    (output / "run_config.json").write_text(
        json.dumps(run_config, indent=2),
        encoding="utf-8",
    )

    device = torch.device("cuda:0")
    policy = construct_policy(
        policy_config,
        output,
    ).to(device)

    optimizer = policy.configure_optimizers()

    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    best_epoch = None

    if args.resume:
        state = torch.load(
            state_path,
            map_location="cpu",
        )

        policy.load_state_dict(
            state["policy"],
            strict=True,
        )
        optimizer.load_state_dict(
            state["optimizer"],
        )

        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(device)

        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_val = float(state["best_val"])
        best_epoch = state["best_epoch"]

        print(
            f"Resuming from epoch {start_epoch}, "
            f"global step {global_step}"
        )

    torch.backends.cudnn.benchmark = True

    metrics_path = output / "metrics.jsonl"
    started = time.time()

    for epoch in range(start_epoch, args.epochs):
        policy.train()
        sums = {}
        sample_count = 0

        for batch in train_loader:
            image, qpos, action, is_pad = move_batch(
                batch,
                device,
            )

            optimizer.zero_grad(set_to_none=True)

            losses = policy(
                qpos,
                image,
                action,
                is_pad,
            )

            if not torch.isfinite(losses["loss"]):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}"
                )

            losses["loss"].backward()
            optimizer.step()

            batch_size = int(image.shape[0])
            sample_count += batch_size
            global_step += 1

            for key, value in losses.items():
                sums[key] = (
                    sums.get(key, 0.0)
                    + float(value.detach().cpu())
                    * batch_size
                )

        train_metrics = average_losses(
            sums,
            sample_count,
        )

        do_validation = (
            epoch == start_epoch
            or epoch % args.val_every == 0
            or epoch == args.epochs - 1
        )

        validation_metrics = None

        if do_validation:
            validation_metrics = validate(
                policy,
                val_loader,
                device,
            )

            current_val = validation_metrics["loss"]

            if current_val < best_val:
                best_val = current_val
                best_epoch = epoch

                atomic_save(
                    policy.state_dict(),
                    output / "policy_best.ckpt",
                )

        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train": train_metrics,
            "validation": validation_metrics,
            "best_val": best_val,
            "best_epoch": best_epoch,
            "elapsed_seconds": time.time() - started,
        }

        with metrics_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

        message = (
            f"Epoch {epoch:04d}/{args.epochs - 1} | "
            f"step {global_step:06d} | "
            f"train {train_metrics['loss']:.6f}"
        )

        if validation_metrics is not None:
            message += (
                f" | val {validation_metrics['loss']:.6f}"
                f" | best {best_val:.6f}@{best_epoch}"
            )

        print(message, flush=True)

        should_save = (
            epoch % args.save_every == 0
            or epoch == args.epochs - 1
        )

        if should_save:
            atomic_save(
                policy.state_dict(),
                output / "policy_last.ckpt",
            )

            atomic_save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "policy": policy.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val": best_val,
                    "best_epoch": best_epoch,
                    "run_config": run_config,
                },
                state_path,
            )

        if (
            epoch % args.periodic_every == 0
            or epoch == args.epochs - 1
        ):
            atomic_save(
                policy.state_dict(),
                output
                / f"policy_epoch_{epoch:04d}.ckpt",
            )

    print()
    print("========== PHASE 9 TRAINING FINISHED ==========")
    print(f"Best epoch:      {best_epoch}")
    print(f"Best val loss:   {best_val:.6f}")
    print(f"Output:          {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["smoke", "train"],
        required=True,
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-points", type=int, default=16)
    parser.add_argument("--val-every", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument(
        "--periodic-every",
        type=int,
        default=250,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    if args.mode == "smoke":
        run_smoke(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
