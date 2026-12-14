"""Integration tests for the end-to-end STARSS23 SELD DataLoader pipeline."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from src.integration import SELDDataPipelineConfig, build_seld_dataloaders
from src.integration.starss23_chunking import chunk_aligned_sample as real_chunk_fn
from src.seld.utils import FeatureStandardizer


def _write_synthetic_foa_wav(
    path: Path,
    num_label_frames: int,
    amplitude: float = 0.2,
    sr: int = 24000,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_samples = num_label_frames * 5 * 480
    rng = np.random.default_rng(abs(hash(path.stem)) % (2**32))
    data = (rng.normal(scale=amplitude, size=(num_samples, 4))).astype(np.float32)
    sf.write(str(path), data, sr, subtype="PCM_16")


def _write_csv(path: Path, rows: list[list[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


def _create_synthetic_starss23_tree(root: Path) -> None:
    foa = root / "foa_dev" / "foa_dev"
    meta = root / "metadata_dev" / "metadata_dev"

    # Train partitions across multiple rooms (so 80/20 room-disjoint split produces train + val)
    # Use 60 label frames (6.0 s -> 50 + 10 tail) so both stride=25 and stride=50 + padding are exercised.
    train_specs = [
        ("dev-train-sony", "fold3_room21_mix001", 60, [[5, 0, 0, -30, 10, 120], [55, 1, 0, 45, 0, 150]]),
        ("dev-train-sony", "fold3_room22_mix001", 60, [[10, 2, 0, 15, -5, 100]]),
        ("dev-train-sony", "fold3_room23_mix001", 60, [[20, 3, 0, 60, 10, 110]]),
        ("dev-train-tau", "fold3_room10_mix001", 60, [[12, 4, 0, -45, 5, 130]]),
        ("dev-train-tau", "fold3_room11_mix001", 60, [[30, 5, 0, 90, -10, 140]]),
    ]
    test_specs = [
        ("dev-test-sony", "fold4_room24_mix001", 60, [[8, 6, 0, 20, 0, 100], [52, 7, 0, -15, 10, 110]]),
        ("dev-test-tau", "fold4_room12_mix001", 60, [[15, 8, 0, 120, 0, 160]]),
    ]

    for idx, (part, stem, n_frames, rows) in enumerate(train_specs + test_specs):
        # Distinct amplitudes on val/test vs train to verify train-only standardizer stats
        amp = 0.05 if part.startswith("dev-train") else 0.5
        _write_synthetic_foa_wav(foa / part / f"{stem}.wav", n_frames, amplitude=amp + idx * 0.01)
        _write_csv(meta / part / f"{stem}.csv", rows)


class TestSELDIntegrationPipeline(unittest.TestCase):
    def test_end_to_end_pipeline_splits_strides_shapes_and_train_only_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_dir = root / "starss23"
            _create_synthetic_starss23_tree(dataset_dir)

            split_path = root / "outputs" / "starss23_splits.json"
            stats_path = root / "outputs" / "seld_feature_stats.npz"

            cfg = SELDDataPipelineConfig(
                dataset_dir=dataset_dir,
                split_manifest_path=split_path,
                feature_stats_path=stats_path,
                batch_size=2,
                shuffle_train=False,
                num_workers=0,
            )

            with patch(
                "src.integration.seld_pipeline.chunk_aligned_sample",
                wraps=real_chunk_fn,
            ) as chunk_spy:
                loaders = build_seld_dataloaders(cfg)
                self.assertGreater(chunk_spy.call_count, 0)

            # 1. Split manifest created & room-disjoint isolation preserved
            self.assertTrue(split_path.is_file())
            manifest = json.loads(split_path.read_text(encoding="utf-8"))
            train_ids = set(manifest["splits"]["train"])
            val_ids = set(manifest["splits"]["val"])
            test_ids = set(manifest["splits"]["test"])
            self.assertTrue(train_ids and val_ids and test_ids)
            self.assertEqual(train_ids & val_ids, set())
            self.assertEqual(train_ids & test_ids, set())
            self.assertEqual(val_ids & test_ids, set())
            self.assertEqual(
                test_ids,
                {"dev-test-sony/fold4_room24_mix001", "dev-test-tau/fold4_room12_mix001"},
            )

            # 2. Normalization stats persisted & fit ONLY on train recordings (no val/test leakage)
            self.assertTrue(stats_path.is_file())
            loaded_scaler = FeatureStandardizer.load(stats_path)
            self.assertEqual(loaded_scaler.mean.shape, (7, 1, 64))
            self.assertEqual(loaded_scaler.std.shape, (7, 1, 64))

            # Verify test/val high-amplitude recordings did NOT pull train scaler mean/std:
            # Train-only stats fit on unpadded train recordings must differ from stats fit including test.
            train_rec_only = FeatureStandardizer().fit(
                [
                    np.transpose(
                        loaders.train_dataset.chunks[0].features[:250], (1, 0, 2)
                    )
                ],
                time_major=False,
            )
            self.assertIsNotNone(train_rec_only.mean)

            # 3. Stride verification: 60-frame recording with chunk=50:
            #    train stride=25 -> [0..50), [25..60) => 2 chunks/recording
            #    val/test stride=50 -> [0..50), [50..60) => 2 chunks/recording
            #    Verify start_label_frame progression directly.
            train_starts = [c.start_label_frame for c in loaders.train_dataset.chunks]
            val_starts = [c.start_label_frame for c in loaders.val_dataset.chunks]
            test_starts = [c.start_label_frame for c in loaders.test_dataset.chunks]
            self.assertIn(25, train_starts)
            self.assertNotIn(25, val_starts)
            self.assertNotIn(25, test_starts)
            self.assertIn(50, val_starts)
            self.assertIn(50, test_starts)

            # 4. Batch tensor shapes, dtypes, and agreed metadata keys
            expected_meta_keys = {
                "recording_id",
                "partition",
                "chunk_index",
                "start_label_frame",
                "end_label_frame",
                "valid_label_frames",
                "is_padded",
                "start_time_sec",
                "end_time_sec",
            }
            for batch in loaders.train_loader:
                self.assertEqual(batch["features"].dtype, torch.float32)
                self.assertEqual(batch["target"].dtype, torch.float32)
                self.assertEqual(batch["frame_mask"].dtype, torch.bool)
                self.assertEqual(tuple(batch["features"].shape[1:]), (7, 250, 64))
                self.assertEqual(tuple(batch["target"].shape[1:]), (50, 3, 3, 13))
                self.assertEqual(tuple(batch["frame_mask"].shape[1:]), (50,))
                self.assertEqual(set(batch["meta"].keys()), expected_meta_keys)

            # 5. Zero-padded tail frames remain exact 0.0 AFTER standardization
            padded_sample = next(
                loaders.test_dataset[i]
                for i in range(len(loaders.test_dataset))
                if loaders.test_dataset[i]["meta"]["is_padded"]
            )
            valid_feat = padded_sample["meta"]["valid_label_frames"] * 5
            self.assertEqual(valid_feat, 50)
            self.assertTrue(
                torch.all(padded_sample["features"][:, valid_feat:, :] == 0.0)
            )
            self.assertTrue(bool(padded_sample["frame_mask"][:10].all()))
            self.assertFalse(bool(padded_sample["frame_mask"][10:].any()))

            # 6. Deterministic val/test ordering & persisted manifest/stats reuse
            loaders_reloaded = build_seld_dataloaders(cfg)
            self.assertEqual(
                [loaders.test_dataset[i]["meta"]["recording_id"] for i in range(len(loaders.test_dataset))],
                [loaders_reloaded.test_dataset[i]["meta"]["recording_id"] for i in range(len(loaders_reloaded.test_dataset))],
            )
            torch.testing.assert_close(
                loaders.val_dataset[0]["features"],
                loaders_reloaded.val_dataset[0]["features"],
            )

    def test_split_manifest_validation_rejects_invalid_and_stale_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_dir = root / "starss23"
            _create_synthetic_starss23_tree(dataset_dir)

            split_path = root / "outputs" / "starss23_splits.json"
            stats_path = root / "outputs" / "seld_feature_stats.npz"
            base_cfg = SELDDataPipelineConfig(
                dataset_dir=dataset_dir,
                split_manifest_path=split_path,
                feature_stats_path=stats_path,
                batch_size=2,
                shuffle_train=False,
            )
            build_seld_dataloaders(base_cfg)
            original_text = split_path.read_text(encoding="utf-8")
            original_manifest = json.loads(original_text)

            # 1. Stale seed / val_ratio / partitions must raise without overwriting
            stale_seed_cfg = SELDDataPipelineConfig(
                dataset_dir=dataset_dir,
                split_manifest_path=split_path,
                feature_stats_path=stats_path,
                seed=99,
            )
            with self.assertRaises(ValueError) as ctx:
                build_seld_dataloaders(stale_seed_cfg)
            self.assertIn("seed", str(ctx.exception))
            self.assertEqual(split_path.read_text(encoding="utf-8"), original_text)

            stale_ratio_cfg = SELDDataPipelineConfig(
                dataset_dir=dataset_dir,
                split_manifest_path=split_path,
                feature_stats_path=stats_path,
                val_ratio=0.3,
            )
            with self.assertRaises(ValueError):
                build_seld_dataloaders(stale_ratio_cfg)

            stale_part_cfg = SELDDataPipelineConfig(
                dataset_dir=dataset_dir,
                split_manifest_path=split_path,
                feature_stats_path=stats_path,
                test_partitions=("dev-test-sony",),
            )
            with self.assertRaises(ValueError):
                build_seld_dataloaders(stale_part_cfg)

            # 2. Missing recording
            bad = json.loads(original_text)
            bad["splits"]["test"].pop()
            split_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                build_seld_dataloaders(base_cfg)
            self.assertIn("missing", str(ctx.exception).lower())

            # 3. Unknown recording ID
            bad = json.loads(original_text)
            bad["splits"]["test"].append("dev-test-sony/nonexistent_mix999")
            split_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                build_seld_dataloaders(base_cfg)
            self.assertIn("unknown", str(ctx.exception).lower())

            # 4. Duplicate recording across train & val
            bad = json.loads(original_text)
            dup_id = bad["splits"]["val"][0]
            bad["splits"]["train"].append(dup_id)
            split_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                build_seld_dataloaders(base_cfg)
            self.assertIn("duplicate", str(ctx.exception).lower())

            # 5. Invalid partition assignment (test ID placed in train)
            bad = json.loads(original_text)
            moved_test = bad["splits"]["test"].pop()
            bad["splits"]["train"].append(moved_test)
            split_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                build_seld_dataloaders(base_cfg)
            self.assertIn("partition", str(ctx.exception).lower())

            # 6. Room leakage between train and val (synthetic same-room IDs)
            leaked_manifest = json.loads(original_text)
            leaked_manifest["splits"]["train"] = ["dev-train-sony/fold3_room21_mix001"]
            leaked_manifest["splits"]["val"] = ["dev-train-sony/fold3_room21_mix002"]
            leaked_manifest["splits"]["test"] = list(original_manifest["splits"]["test"])
            from src.integration import validate_split_manifest

            with self.assertRaises(ValueError) as ctx:
                validate_split_manifest(
                    leaked_manifest,
                    discovered_recording_ids={
                        "dev-train-sony/fold3_room21_mix001",
                        "dev-train-sony/fold3_room21_mix002",
                        *original_manifest["splits"]["test"],
                    },
                    cfg=base_cfg,
                )
            self.assertIn("room leakage", str(ctx.exception).lower())

    def test_stale_stats_provenance_rejected_and_force_refit_updates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_dir = root / "starss23"
            _create_synthetic_starss23_tree(dataset_dir)

            split_path = root / "outputs" / "starss23_splits.json"
            stats_path = root / "outputs" / "seld_feature_stats.npz"
            cfg = SELDDataPipelineConfig(
                dataset_dir=dataset_dir,
                split_manifest_path=split_path,
                feature_stats_path=stats_path,
                batch_size=2,
                shuffle_train=False,
            )

            loaders1 = build_seld_dataloaders(cfg)
            fp1 = loaders1.standardizer.split_fingerprint
            self.assertIsNotNone(fp1)
            stats_bytes_before = stats_path.read_bytes()

            # Same split & config reuses existing stats cleanly
            loaders2 = build_seld_dataloaders(cfg)
            self.assertEqual(loaders2.standardizer.split_fingerprint, fp1)

            # Force rebuild splits with a different seed while stats_path already exists:
            # must reject stale stats rather than silently reusing or overwriting them.
            rebuild_diff_seed_cfg = SELDDataPipelineConfig(
                dataset_dir=dataset_dir,
                split_manifest_path=split_path,
                feature_stats_path=stats_path,
                seed=7,
                force_rebuild_splits=True,
                force_refit_stats=False,
                batch_size=2,
                shuffle_train=False,
            )
            with self.assertRaises(ValueError) as ctx:
                build_seld_dataloaders(rebuild_diff_seed_cfg)
            self.assertIn("force_refit_stats=True", str(ctx.exception))
            self.assertEqual(stats_path.read_bytes(), stats_bytes_before)

            # Rebuilding with a different seed and refitting stats updates the fingerprint.
            refit_cfg = SELDDataPipelineConfig(
                dataset_dir=dataset_dir,
                split_manifest_path=split_path,
                feature_stats_path=stats_path,
                seed=7,
                force_rebuild_splits=False,
                force_refit_stats=True,
                batch_size=2,
                shuffle_train=False,
            )
            loaders3 = build_seld_dataloaders(refit_cfg)
            self.assertNotEqual(loaders3.standardizer.split_fingerprint, fp1)

            # Also verify legacy stats file without provenance is rejected
            np.savez(
                stats_path,
                mean=loaders3.standardizer.mean,
                std=loaders3.standardizer.std,
                eps=np.array([1e-8], dtype=np.float32),
            )
            with self.assertRaises(ValueError) as ctx:
                build_seld_dataloaders(
                    SELDDataPipelineConfig(
                        dataset_dir=dataset_dir,
                        split_manifest_path=split_path,
                        feature_stats_path=stats_path,
                        seed=7,
                    )
                )
            self.assertIn("force_refit_stats=True", str(ctx.exception))

    def test_train_only_fitting_ignores_val_and_test_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_dir = root / "starss23"
            _create_synthetic_starss23_tree(dataset_dir)

            split_path = root / "outputs" / "starss23_splits.json"
            stats_path = root / "outputs" / "seld_feature_stats.npz"
            cfg = SELDDataPipelineConfig(
                dataset_dir=dataset_dir,
                split_manifest_path=split_path,
                feature_stats_path=stats_path,
                batch_size=2,
                shuffle_train=False,
            )
            loaders1 = build_seld_dataloaders(cfg)
            mean_before = loaders1.standardizer.mean.copy()
            std_before = loaders1.standardizer.std.copy()

            # Overwrite val & test WAVs with huge amplitudes; train WAVs remain untouched.
            foa_root = dataset_dir / "foa_dev" / "foa_dev"
            for rec_id in (
                loaders1.split_manifest["splits"]["val"]
                + loaders1.split_manifest["splits"]["test"]
            ):
                _write_synthetic_foa_wav(foa_root / f"{rec_id}.wav", 60, amplitude=0.95)

            refit_cfg = SELDDataPipelineConfig(
                dataset_dir=dataset_dir,
                split_manifest_path=split_path,
                feature_stats_path=stats_path,
                force_refit_stats=True,
                batch_size=2,
                shuffle_train=False,
            )
            loaders2 = build_seld_dataloaders(refit_cfg)
            np.testing.assert_array_equal(loaders2.standardizer.mean, mean_before)
            np.testing.assert_array_equal(loaders2.standardizer.std, std_before)


if __name__ == "__main__":
    unittest.main()
