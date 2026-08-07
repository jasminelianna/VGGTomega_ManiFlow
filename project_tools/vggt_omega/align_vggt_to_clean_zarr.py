#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from numcodecs import Blosc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Align per-frame VGGT-Omega scene tokens to ManiFlow Zarr timestamps.")
    p.add_argument("--base-zarr", type=Path, required=True)
    p.add_argument("--vggt-output-root", type=Path, required=True)
    p.add_argument("--output-zarr", type=Path, required=True)
    p.add_argument("--max-lag-ms", type=float, default=100.0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def array_at(root: zarr.Group, candidates: list[str]) -> tuple[Any, str]:
    for key in candidates:
        try:
            obj = root[key]
        except (KeyError, TypeError):
            continue
        if hasattr(obj, "shape"):
            return obj, key
    available: list[str] = []
    try:
        root.visit(lambda name: available.append(name))
    except Exception:
        pass
    raise KeyError(f"None of {candidates} exists. Available entries include: {available[:80]}")


def scalar_string(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return scalar_string(value.item())
        if value.size == 1:
            return scalar_string(value.reshape(-1)[0])
    return str(value)


def normalize_bag_name(value: Any) -> str:
    text = scalar_string(value).replace("\\", "/").rstrip("/")
    name = text.split("/")[-1].lower()
    for suffix in (".db3", ".mcap", ".yaml"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def read_episode_names(root: zarr.Group, expected: int) -> list[str] | None:
    candidates = [
        "meta/episode_bag_names",
        "episode_bag_names",
        "meta/episode_names",
        "episode_names",
        "meta/bag_names",
        "bag_names",
    ]
    for key in candidates:
        try:
            arr = np.asarray(root[key][:])
        except Exception:
            continue
        values = [scalar_string(x) for x in arr.reshape(-1)]
        if len(values) == expected:
            print(f"Using episode names from Zarr array: {key}")
            return values

    for key in ("episode_bag_names", "episode_names", "bag_names"):
        try:
            raw = root.attrs[key]
        except Exception:
            continue
        values = [scalar_string(x) for x in list(raw)]
        if len(values) == expected:
            print(f"Using episode names from Zarr attrs: {key}")
            return values
    return None


def causal_indices(source_ts: np.ndarray, target_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.searchsorted(source_ts, target_ts, side="right") - 1
    if np.any(idx < 0):
        first_bad = int(np.flatnonzero(idx < 0)[0])
        raise RuntimeError(
            "A Zarr timestamp occurs before the first VGGT timestamp; causal alignment is impossible. "
            f"target[{first_bad}]={int(target_ts[first_bad])}, first_source={int(source_ts[0])}"
        )
    lag = target_ts - source_ts[idx]
    if np.any(lag < 0):
        raise AssertionError("Causal alignment produced a future-frame match.")
    return idx.astype(np.int64, copy=False), lag.astype(np.int64, copy=False)


def sparse_score(source_ts: np.ndarray, target_ts: np.ndarray) -> tuple[float, float]:
    if target_ts.size > 64:
        sample_idx = np.linspace(0, target_ts.size - 1, 64, dtype=np.int64)
        target_ts = target_ts[sample_idx]
    try:
        _, lag = causal_indices(source_ts, target_ts)
    except RuntimeError:
        return float("inf"), float("inf")
    return float(np.median(lag)), float(np.max(lag))


def main() -> int:
    args = parse_args()
    max_lag_ns = int(round(args.max_lag_ms * 1_000_000.0))

    if not args.base_zarr.exists():
        raise FileNotFoundError(args.base_zarr)
    manifest_path = args.vggt_output_root / "manifest.json"
    episodes_dir = args.vggt_output_root / "episodes"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if not episodes_dir.is_dir():
        raise FileNotFoundError(episodes_dir)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(
            f"VGGT extraction is not complete: manifest status={manifest.get('status')!r}. "
            "Wait for extraction to finish before aligning."
        )

    base = zarr.open_group(str(args.base_zarr), mode="r")
    timestamps_arr, timestamps_key = array_at(
        base,
        ["data/timestamp_ns", "timestamp_ns", "meta/timestamp_ns", "data/timestamps_ns"],
    )
    episode_ends_arr, episode_ends_key = array_at(
        base,
        ["meta/episode_ends", "episode_ends", "data/episode_ends"],
    )
    action_arr, action_key = array_at(base, ["data/action", "action"])

    zarr_ts = np.asarray(timestamps_arr[:], dtype=np.int64)
    episode_ends = np.asarray(episode_ends_arr[:], dtype=np.int64)
    n_samples = int(action_arr.shape[0])
    n_episodes = int(episode_ends.size)

    print("=== Clean ManiFlow Zarr ===")
    print(f"base_zarr:      {args.base_zarr}")
    print(f"timestamp key:  {timestamps_key} {zarr_ts.shape}")
    print(f"episode key:    {episode_ends_key} {episode_ends.shape}")
    print(f"action key:     {action_key} {action_arr.shape}")

    if zarr_ts.shape != (n_samples,):
        raise RuntimeError(f"timestamp count {zarr_ts.shape} != action count {(n_samples,)}")
    if n_episodes != 100:
        raise RuntimeError(f"Expected 100 episodes, found {n_episodes}")
    if int(episode_ends[-1]) != n_samples:
        raise RuntimeError(f"episode_ends[-1]={int(episode_ends[-1])} != n_samples={n_samples}")
    if np.any(np.diff(episode_ends) <= 0):
        raise RuntimeError("episode_ends is not strictly increasing")

    episode_names = read_episode_names(base, n_episodes)

    files = sorted(episodes_dir.glob("*.npz"))
    if len(files) != n_episodes:
        raise RuntimeError(f"Expected {n_episodes} VGGT episode files, found {len(files)}")

    items: list[dict[str, Any]] = []
    for path in files:
        with np.load(path, allow_pickle=False) as npz:
            source_ts = np.asarray(npz["timestamp_ns"], dtype=np.int64).copy()
            token_shape = tuple(npz["scene_tokens"].shape)
            source_bag = scalar_string(npz["source_bag"]) if "source_bag" in npz else path.stem
            raw_frame_index = (
                np.asarray(npz["raw_frame_index"], dtype=np.int64).copy()
                if "raw_frame_index" in npz
                else np.arange(source_ts.size, dtype=np.int64)
            )
        if token_shape[1:] != (16, 2048):
            raise RuntimeError(f"Unexpected scene-token shape in {path}: {token_shape}")
        if token_shape[0] != source_ts.size:
            raise RuntimeError(f"Token/timestamp length mismatch in {path}")
        if raw_frame_index.size != source_ts.size:
            raise RuntimeError(f"raw_frame_index/timestamp mismatch in {path}")
        if np.any(np.diff(source_ts) < 0):
            raise RuntimeError(f"Non-monotonic timestamps in {path}")
        items.append(
            {
                "path": path,
                "source_ts": source_ts,
                "raw_frame_index": raw_frame_index,
                "source_bag": source_bag,
                "norm_name": normalize_bag_name(source_bag),
            }
        )

    name_to_indices: dict[str, list[int]] = {}
    for j, item in enumerate(items):
        name_to_indices.setdefault(item["norm_name"], []).append(j)

    starts = np.concatenate(([0], episode_ends[:-1])).astype(np.int64)
    mapping: list[int] = []
    unused = set(range(len(items)))

    print("\n=== Episode matching ===")
    for episode_idx, (start, end) in enumerate(zip(starts, episode_ends)):
        target_ts = zarr_ts[int(start) : int(end)]
        preferred: int | None = None

        if episode_names is not None:
            key = normalize_bag_name(episode_names[episode_idx])
            exact = [j for j in name_to_indices.get(key, []) if j in unused]
            if len(exact) == 1:
                preferred = exact[0]
            else:
                fuzzy = [
                    j
                    for j in unused
                    if key in items[j]["norm_name"] or items[j]["norm_name"] in key
                ]
                if len(fuzzy) == 1:
                    preferred = fuzzy[0]
        elif episode_idx in unused:
            preferred = episode_idx

        chosen: int | None = None
        if preferred is not None:
            median_lag, max_lag = sparse_score(items[preferred]["source_ts"], target_ts)
            if max_lag <= max_lag_ns:
                chosen = preferred

        if chosen is None:
            scored: list[tuple[float, float, int]] = []
            for j in unused:
                median_lag, max_lag = sparse_score(items[j]["source_ts"], target_ts)
                scored.append((median_lag, max_lag, j))
            scored.sort()
            if not scored or not np.isfinite(scored[0][0]):
                raise RuntimeError(f"No causal VGGT episode match found for Zarr episode {episode_idx}")
            median_lag, max_lag, chosen = scored[0]
            if max_lag > max_lag_ns:
                raise RuntimeError(
                    f"Best match for Zarr episode {episode_idx} exceeds max lag: "
                    f"median={median_lag / 1e6:.3f} ms, max={max_lag / 1e6:.3f} ms, "
                    f"source={items[chosen]['source_bag']}"
                )

        mapping.append(chosen)
        unused.remove(chosen)
        if episode_idx < 5 or episode_idx >= n_episodes - 5:
            med, mx = sparse_score(items[chosen]["source_ts"], target_ts)
            print(
                f"episode {episode_idx:03d}: {int(end-start):4d} samples -> "
                f"{items[chosen]['source_bag']} | median/max lag={med/1e6:.3f}/{mx/1e6:.3f} ms"
            )

    if unused:
        raise RuntimeError(f"Unused VGGT episodes remain: {sorted(unused)}")

    output = args.output_zarr
    building = Path(str(output) + ".building")
    if building.exists():
        shutil.rmtree(building)
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists: {output}; pass --overwrite to replace it")
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    out = zarr.open_group(str(building), mode="w")
    data = out.require_group("data")
    meta = out.require_group("meta")

    token_out = data.create_dataset(
        "vggt_scene_tokens",
        shape=(n_samples, 16, 2048),
        chunks=(min(64, n_samples), 16, 2048),
        dtype=np.float16,
        compressor=compressor,
    )
    source_ts_out = data.create_dataset(
        "vggt_source_timestamp_ns",
        shape=(n_samples,),
        chunks=(min(4096, n_samples),),
        dtype=np.int64,
        compressor=compressor,
    )
    lag_out = data.create_dataset(
        "vggt_alignment_lag_ns",
        shape=(n_samples,),
        chunks=(min(4096, n_samples),),
        dtype=np.int64,
        compressor=compressor,
    )
    raw_index_out = data.create_dataset(
        "vggt_raw_frame_index",
        shape=(n_samples,),
        chunks=(min(4096, n_samples),),
        dtype=np.int64,
        compressor=compressor,
    )
    source_episode_out = data.create_dataset(
        "vggt_source_episode_index",
        shape=(n_samples,),
        chunks=(min(4096, n_samples),),
        dtype=np.int16,
        compressor=compressor,
    )
    meta.create_dataset(
        "episode_ends",
        data=episode_ends,
        chunks=(n_episodes,),
        dtype=np.int64,
        compressor=compressor,
    )
    meta.create_dataset(
        "zarr_to_vggt_episode_index",
        data=np.asarray(mapping, dtype=np.int16),
        chunks=(n_episodes,),
        dtype=np.int16,
        compressor=compressor,
    )

    all_lags: list[np.ndarray] = []
    exact_count = 0
    unique_ratios: list[float] = []
    temporal_deltas: list[float] = []
    signatures: list[np.ndarray] = []

    print("\n=== Writing aligned tokens ===")
    for episode_idx, (start, end, source_idx) in enumerate(zip(starts, episode_ends, mapping)):
        start_i, end_i = int(start), int(end)
        item = items[source_idx]
        target_ts = zarr_ts[start_i:end_i]
        source_ts = item["source_ts"]
        selected_idx, lag = causal_indices(source_ts, target_ts)
        if int(lag.max(initial=0)) > max_lag_ns:
            raise RuntimeError(
                f"Episode {episode_idx} full alignment exceeds max lag: {lag.max()/1e6:.3f} ms"
            )

        with np.load(item["path"], allow_pickle=False) as npz:
            source_tokens = np.asarray(npz["scene_tokens"])
            selected_tokens = source_tokens[selected_idx].astype(np.float16, copy=False)

        if not np.isfinite(selected_tokens).all():
            raise RuntimeError(f"Non-finite tokens in episode {episode_idx}")

        token_out[start_i:end_i] = selected_tokens
        source_ts_out[start_i:end_i] = source_ts[selected_idx]
        lag_out[start_i:end_i] = lag
        raw_index_out[start_i:end_i] = item["raw_frame_index"][selected_idx]
        source_episode_out[start_i:end_i] = source_idx

        all_lags.append(lag)
        exact_count += int(np.count_nonzero(lag == 0))
        unique_ratios.append(float(np.unique(selected_idx).size / max(selected_idx.size, 1)))

        probe = selected_tokens[:, :4, :64].astype(np.float32)
        signatures.append(probe.mean(axis=(1, 2)))
        if probe.shape[0] > 1:
            temporal_deltas.append(float(np.mean(np.abs(np.diff(probe, axis=0)))))

        if episode_idx % 10 == 0 or episode_idx == n_episodes - 1:
            print(f"wrote episode {episode_idx + 1:3d}/{n_episodes}")

    lag_all = np.concatenate(all_lags)
    signature_all = np.concatenate(signatures)
    exact_fraction = exact_count / n_samples
    report = {
        "base_zarr": str(args.base_zarr.resolve()),
        "vggt_output_root": str(args.vggt_output_root.resolve()),
        "output_zarr": str(output.resolve()),
        "samples": n_samples,
        "episodes": n_episodes,
        "scene_tokens_shape": [n_samples, 16, 2048],
        "dtype": "float16",
        "alignment": "latest VGGT RGB timestamp <= each Zarr timestamp (causal)",
        "max_allowed_lag_ms": args.max_lag_ms,
        "median_lag_ms": float(np.median(lag_all) / 1e6),
        "p99_lag_ms": float(np.percentile(lag_all, 99) / 1e6),
        "max_lag_ms": float(np.max(lag_all) / 1e6),
        "exact_timestamp_fraction": float(exact_fraction),
        "minimum_unique_source_frame_ratio_per_episode": float(min(unique_ratios)),
        "scene_signature_std": float(np.std(signature_all)),
        "mean_temporal_probe_delta": float(np.mean(temporal_deltas)),
        "episode_mapping": [
            {
                "zarr_episode": i,
                "vggt_episode": int(j),
                "source_bag": items[j]["source_bag"],
                "output_file": items[j]["path"].name,
            }
            for i, j in enumerate(mapping)
        ],
    }

    if report["scene_signature_std"] <= 1e-6:
        raise RuntimeError("VGGT scene tokens appear constant or degenerate across frames")
    if report["mean_temporal_probe_delta"] <= 1e-7:
        raise RuntimeError("VGGT scene tokens show no meaningful temporal variation")

    out.attrs.update(
        {
            "base_zarr": report["base_zarr"],
            "vggt_output_root": report["vggt_output_root"],
            "alignment": report["alignment"],
            "max_allowed_lag_ms": float(args.max_lag_ms),
        }
    )

    report_path = output.parent / f"{output.name}.alignment_report.json"
    temp_report = Path(str(report_path) + ".tmp")
    temp_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    del token_out, source_ts_out, lag_out, raw_index_out, source_episode_out, out
    os.replace(building, output)
    os.replace(temp_report, report_path)

    print("\n========== ALIGNMENT PASSED ==========")
    print(f"output:              {output}")
    print(f"scene tokens:        {(n_samples, 16, 2048)} float16")
    print(f"episodes:            {n_episodes}")
    print(f"median lag:          {report['median_lag_ms']:.3f} ms")
    print(f"p99 lag:             {report['p99_lag_ms']:.3f} ms")
    print(f"max lag:             {report['max_lag_ms']:.3f} ms")
    print(f"exact timestamp rate:{100.0 * exact_fraction:.2f}%")
    print(f"token signature std: {report['scene_signature_std']:.6g}")
    print(f"temporal token delta:{report['mean_temporal_probe_delta']:.6g}")
    print(f"report:              {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
