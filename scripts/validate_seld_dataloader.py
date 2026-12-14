"""Standalone validation script for the SonicLens STARSS23 SELD DataLoader pipeline.

Exercises ``build_seld_dataloaders()`` end-to-end on ``data/raw/starss23`` (FOA),
verifies room-disjoint splits, train-only normalization statistics, chunking,
Multi-ACCDOA target generation, DataLoader batch shapes/dtypes/finiteness,
and zero-padding preservation.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.integration.seld_pipeline import (  # noqa: E402
    SELDDataPipelineConfig,
    build_seld_dataloaders,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the real STARSS23 SELD DataLoader pipeline."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/raw/starss23"),
        help="Path to STARSS23 root directory (default: data/raw/starss23).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="DataLoader batch size (default: 32).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker count (default: 0).",
    )
    parser.add_argument(
        "--force-rebuild-splits",
        action="store_true",
        help="Rebuild outputs/starss23_splits.json even if it already exists.",
    )
    parser.add_argument(
        "--force-refit-stats",
        action="store_true",
        help="Refit outputs/seld_feature_stats.npz on the training split.",
    )
    return parser


def _check_batch(
    name: str,
    loader: torch.utils.data.DataLoader,
    expected_feat_tail: tuple[int, ...] = (7, 250, 64),
    expected_tgt_tail: tuple[int, ...] = (50, 3, 3, 13),
    expected_mask_tail: tuple[int, ...] = (50,),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    batch = next(iter(loader))
    fetch_sec = time.perf_counter() - t0

    features = batch["features"]
    target = batch["target"]
    frame_mask = batch["frame_mask"]
    meta = batch["meta"]

    if features.dtype != torch.float32:
        raise AssertionError(f"{name} features dtype {features.dtype} != torch.float32")
    if target.dtype != torch.float32:
        raise AssertionError(f"{name} target dtype {target.dtype} != torch.float32")
    if frame_mask.dtype != torch.bool:
        raise AssertionError(f"{name} frame_mask dtype {frame_mask.dtype} != torch.bool")

    if tuple(features.shape[1:]) != expected_feat_tail:
        raise AssertionError(
            f"{name} features shape {tuple(features.shape)} does not match (B, {expected_feat_tail})"
        )
    if tuple(target.shape[1:]) != expected_tgt_tail:
        raise AssertionError(
            f"{name} target shape {tuple(target.shape)} does not match (B, {expected_tgt_tail})"
        )
    if tuple(frame_mask.shape[1:]) != expected_mask_tail:
        raise AssertionError(
            f"{name} frame_mask shape {tuple(frame_mask.shape)} does not match (B, {expected_mask_tail})"
        )

    feat_finite = bool(torch.isfinite(features).all().item())
    tgt_finite = bool(torch.isfinite(target).all().item())
    if not feat_finite:
        raise AssertionError(f"{name} features contain NaN or Inf.")
    if not tgt_finite:
        raise AssertionError(f"{name} targets contain NaN or Inf.")

    valid_counts = frame_mask.sum(dim=1).tolist()
    padded_zeros_ok: bool | None = None
    for idx, is_padded in enumerate(meta["is_padded"]):
        if bool(is_padded):
            v_feat = int(meta["valid_label_frames"][idx]) * 5
            is_zero = bool(torch.all(features[idx, :, v_feat:, :] == 0.0).item())
            padded_zeros_ok = is_zero if padded_zeros_ok is None else (padded_zeros_ok and is_zero)
            if not is_zero:
                raise AssertionError(f"{name} batch item {idx} has non-zero padded feature frames.")

    first_meta = {k: (v[0].item() if torch.is_tensor(v[0]) else v[0]) for k, v in meta.items()}
    return {
        "fetch_sec": fetch_sec,
        "features_shape": tuple(features.shape),
        "features_dtype": str(features.dtype),
        "features_finite": feat_finite,
        "target_shape": tuple(target.shape),
        "target_dtype": str(target.dtype),
        "target_finite": tgt_finite,
        "frame_mask_shape": tuple(frame_mask.shape),
        "valid_frame_counts": valid_counts,
        "padded_zeros_ok": padded_zeros_ok,
        "representative_meta": first_meta,
    }


def _verify_any_padded_chunk(dataset: Any) -> bool | None:
    """Inspect the first padded chunk in ``dataset`` to verify exact zero tail."""
    for idx, chunk in enumerate(dataset.chunks):
        if chunk.is_padded:
            sample = dataset[idx]
            v_feat = int(sample["meta"]["valid_label_frames"]) * 5
            ok = bool(torch.all(sample["features"][:, v_feat:, :] == 0.0).item())
            if not ok:
                raise AssertionError(
                    f"Padded chunk {chunk.recording_id}[{chunk.chunk_index}] has non-zero tail."
                )
            return ok
    return None


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = SELDDataPipelineConfig(
        dataset_dir=args.dataset_dir,
        audio_format="foa",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        force_rebuild_splits=args.force_rebuild_splits,
        force_refit_stats=args.force_refit_stats,
    )

    t0 = time.perf_counter()
    loaders = build_seld_dataloaders(cfg)
    build_sec = time.perf_counter() - t0

    manifest = loaders.split_manifest
    counts = manifest["counts"]
    total_recordings = int(counts["train"]) + int(counts["val"]) + int(counts["test"])
    train_rooms = set(manifest.get("train_rooms", []))
    val_rooms = set(manifest.get("val_rooms", []))
    zero_room_overlap = train_rooms.isdisjoint(val_rooms)
    if not zero_room_overlap:
        raise AssertionError(f"Room overlap detected: {sorted(train_rooms & val_rooms)}")

    scaler = loaders.standardizer
    if scaler.mean is None or scaler.std is None:
        raise AssertionError("FeatureStandardizer has uninitialized mean/std.")
    mean_finite = bool(np.all(np.isfinite(scaler.mean)))
    std_finite = bool(np.all(np.isfinite(scaler.std)))
    if not (mean_finite and std_finite):
        raise AssertionError("Normalization statistics contain NaN or Inf.")

    print("=== SonicLens STARSS23 SELD DataLoader Validation ===")
    print(f"Dataset directory          : {cfg.dataset_dir} (format={cfg.audio_format})")
    print(f"Pipeline build time        : {build_sec:.3f} s")
    print(f"Total discovered recordings: {total_recordings}")
    print(
        f"Recording counts (T/V/Te)  : train={counts['train']}, "
        f"val={counts['val']}, test={counts['test']}"
    )
    print(
        f"Chunk counts (T/V/Te)      : train={len(loaders.train_dataset)}, "
        f"val={len(loaders.val_dataset)}, test={len(loaders.test_dataset)}"
    )
    print(
        f"Room counts (train/val)    : train={len(train_rooms)}, "
        f"val={len(val_rooms)} | zero_overlap={zero_room_overlap}"
    )
    print(f"Stats fingerprint          : {scaler.split_fingerprint}")
    print(
        f"Stats mean/std shapes      : mean={scaler.mean.shape} (finite={mean_finite}), "
        f"std={scaler.std.shape} (finite={std_finite})"
    )

    for split_name, loader, dataset in (
        ("train", loaders.train_loader, loaders.train_dataset),
        ("val", loaders.val_loader, loaders.val_dataset),
        ("test", loaders.test_loader, loaders.test_dataset),
    ):
        info = _check_batch(split_name, loader)
        padded_dataset_ok = (
            info["padded_zeros_ok"]
            if info["padded_zeros_ok"] is not None
            else _verify_any_padded_chunk(dataset)
        )
        print(f"\n--- {split_name.upper()} Batch ---")
        print(f"Batch retrieval time       : {info['fetch_sec']:.4f} s")
        print(
            f"Features                   : shape={info['features_shape']}, "
            f"dtype={info['features_dtype']}, finite={info['features_finite']}"
        )
        print(
            f"Targets                    : shape={info['target_shape']}, "
            f"dtype={info['target_dtype']}, finite={info['target_finite']}"
        )
        print(
            f"Frame mask                 : shape={info['frame_mask_shape']}, "
            f"valid_counts_sample={info['valid_frame_counts'][:8]}"
        )
        print(f"Padded frames exact 0.0    : {padded_dataset_ok}")
        print(f"Representative meta [0]    : {info['representative_meta']}")

    print("\nValidation PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
