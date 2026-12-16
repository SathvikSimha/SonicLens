"""SonicLens Phase 3 — Fit SELD FeatureStandardizer on the STARSS23 train split.

Loads ``outputs/starss23_splits.json`` (or generates it if absent), extracts
``(7, 64, T_feat)`` FOA features for ``train`` recordings only, fits
:class:`src.seld.utils.FeatureStandardizer`, and saves ``outputs/seld_feature_stats.npz``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.audio_processing.foa_features import FOAConfig, extract_foa_features
from src.audio_processing.loader import load_audio
from src.integration.starss23_alignment import discover_starss23_pairs
from src.seld.dataset_loader import load_seld_config
from src.seld.splits import (
    build_starss23_split_manifest,
    load_split_manifest,
    save_split_manifest,
)
from src.seld.utils import FeatureStandardizer


def fit_and_save_stats(
    dataset_dir: Path,
    splits_path: Path,
    output_stats: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, object]:
    """Fit FeatureStandardizer on train-split FOA recordings and save to .npz."""
    discovery = discover_starss23_pairs(dataset_dir=dataset_dir, audio_format="foa")
    pairs_by_id = {pair.recording_id: pair for pair in discovery["pairs"]}

    if splits_path.exists():
        manifest = load_split_manifest(splits_path)
    else:
        manifest = build_starss23_split_manifest(
            list(pairs_by_id.keys()),
            val_ratio=val_ratio,
            seed=seed,
        )
        save_split_manifest(manifest, splits_path)

    train_ids: list[str] = list(manifest["splits"]["train"])
    missing = [rid for rid in train_ids if rid not in pairs_by_id]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} train recordings in '{dataset_dir}' (e.g. {missing[:3]})."
        )

    foa_cfg = FOAConfig()

    def _iter_train_features():
        for rid in train_ids:
            loaded = load_audio(pairs_by_id[rid].audio_path)
            yield extract_foa_features(loaded.audio, sample_rate=loaded.sample_rate, config=foa_cfg)

    scaler = FeatureStandardizer().fit(_iter_train_features(), layout="cft")
    saved_path = scaler.save(output_stats)

    return {
        "train_recordings": len(train_ids),
        "val_recordings": len(manifest["splits"]["val"]),
        "test_recordings": len(manifest["splits"]["test"]),
        "stats_path": str(saved_path),
        "mean_shape": list(scaler.mean.shape),
        "std_shape": list(scaler.std.shape),
    }


def main() -> None:
    cfg = load_seld_config(REPO_ROOT / "src/seld/config/seld_baseline_config.yaml")
    dataset_cfg = cfg.get("dataset", {})
    splits_cfg = dataset_cfg.get("splits", {})
    features_cfg = cfg.get("features", {})

    parser = argparse.ArgumentParser(description="Fit SELD FeatureStandardizer on STARSS23 train split.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPO_ROOT / str(dataset_cfg.get("dataset_dir", "datasets/starss23")),
    )
    parser.add_argument(
        "--splits-path",
        type=Path,
        default=REPO_ROOT / str(splits_cfg.get("manifest_path", "outputs/starss23_splits.json")),
    )
    parser.add_argument(
        "--output-stats",
        type=Path,
        default=REPO_ROOT / str(features_cfg.get("stats_path", "outputs/seld_feature_stats.npz")),
    )
    args = parser.parse_args()

    summary = fit_and_save_stats(
        dataset_dir=args.dataset_dir,
        splits_path=args.splits_path,
        output_stats=args.output_stats,
        val_ratio=float(splits_cfg.get("val_ratio", 0.2)),
        seed=int(splits_cfg.get("seed", 42)),
    )
    print(f"Fitted FeatureStandardizer on {summary['train_recordings']} train recordings -> {summary['stats_path']}")
    print(f"Shapes: mean={summary['mean_shape']}, std={summary['std_shape']}")


if __name__ == "__main__":
    main()
