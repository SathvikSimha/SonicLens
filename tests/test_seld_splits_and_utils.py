import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.seld.splits import build_starss23_split_manifest, extract_room_key, load_split_manifest, save_split_manifest
from src.seld.utils import FeatureStandardizer


class TestSeldSplitsAndUtils(unittest.TestCase):
    def test_room_disjoint_split_manifest(self) -> None:
        recording_ids = [
            "dev-train-sony/fold3_room21_mix001",
            "dev-train-sony/fold3_room21_mix002",
            "dev-train-sony/fold3_room22_mix001",
            "dev-train-sony/fold3_room23_mix001",
            "dev-train-sony/fold3_room24_mix001",
            "dev-train-tau/fold3_room10_mix001",
            "dev-train-tau/fold3_room11_mix001",
            "dev-test-sony/fold4_room99_mix001",
            "dev-test-tau/fold4_room88_mix001",
        ]
        manifest = build_starss23_split_manifest(recording_ids, val_ratio=0.2, seed=42)
        train_rooms = {extract_room_key(r) for r in manifest["splits"]["train"]}
        val_rooms = {extract_room_key(r) for r in manifest["splits"]["val"]}

        self.assertTrue(train_rooms.isdisjoint(val_rooms))
        self.assertEqual(len(manifest["splits"]["test"]), 2)
        self.assertGreater(len(manifest["splits"]["val"]), 0)
        self.assertGreater(len(manifest["splits"]["train"]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            p = save_split_manifest(manifest, Path(tmp) / "splits.json")
            loaded = load_split_manifest(p)
            self.assertEqual(loaded["counts"], manifest["counts"])

    def test_feature_standardizer_fit_transform_save_load(self) -> None:
        rng = np.random.default_rng(0)
        x1 = rng.normal(loc=2.0, scale=3.0, size=(7, 100, 64)).astype(np.float32)
        x2 = rng.normal(loc=2.0, scale=3.0, size=(7, 150, 64)).astype(np.float32)

        scaler = FeatureStandardizer().fit([x1, x2])
        self.assertEqual(scaler.mean.shape, (7, 1, 64))
        self.assertEqual(scaler.std.shape, (7, 1, 64))

        z = scaler.transform(np.concatenate([x1, x2], axis=1))
        self.assertAlmostEqual(float(np.mean(z)), 0.0, places=4)
        self.assertAlmostEqual(float(np.std(z)), 1.0, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            p = scaler.save(Path(tmp) / "stats.npz")
            loaded = FeatureStandardizer.load(p)
            np.testing.assert_allclose(loaded.transform(x1), scaler.transform(x1), atol=1e-6)

        # Verify layout="cft" (7, 64, T) with variable T lengths matches extract_foa_features()
        cft1 = rng.normal(size=(7, 64, 120)).astype(np.float32)
        cft2 = rng.normal(size=(7, 64, 200)).astype(np.float32)
        scaler_cft = FeatureStandardizer().fit([cft1, cft2], layout="cft")
        self.assertEqual(scaler_cft.mean.shape, (7, 1, 64))
        self.assertEqual(scaler_cft.std.shape, (7, 1, 64))

    def test_constant_features_zero_std_is_finite(self) -> None:
        const_feat = np.full((7, 40, 64), 3.5, dtype=np.float32)
        scaler = FeatureStandardizer().fit([const_feat])
        np.testing.assert_array_equal(scaler.std, np.zeros((7, 1, 64), dtype=np.float32))
        out = scaler.transform(const_feat)
        self.assertEqual(out.shape, const_feat.shape)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out)))
        np.testing.assert_array_equal(out, np.zeros_like(const_feat))

    def test_load_rejects_invalid_stats_files(self) -> None:
        valid_mean = np.zeros((7, 1, 64), dtype=np.float32)
        valid_std = np.ones((7, 1, 64), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Missing mean/std keys
            p = root / "missing_keys.npz"
            np.savez(p, mean=valid_mean)
            with self.assertRaises(ValueError):
                FeatureStandardizer.load(p)

            # Invalid dimensions (2D instead of 3D (C, 1, F))
            p = root / "bad_dims.npz"
            np.savez(p, mean=np.zeros((7, 64), dtype=np.float32), std=np.ones((7, 64), dtype=np.float32))
            with self.assertRaises(ValueError):
                FeatureStandardizer.load(p)

            # Mismatched shapes
            p = root / "mismatched.npz"
            np.savez(p, mean=valid_mean, std=np.ones((7, 1, 32), dtype=np.float32))
            with self.assertRaises(ValueError):
                FeatureStandardizer.load(p)

            # Non-finite mean/std
            bad_mean = valid_mean.copy()
            bad_mean[0, 0, 0] = np.nan
            p = root / "nan_mean.npz"
            np.savez(p, mean=bad_mean, std=valid_std)
            with self.assertRaises(ValueError):
                FeatureStandardizer.load(p)

            bad_std_inf = valid_std.copy()
            bad_std_inf[0, 0, 0] = np.inf
            p = root / "inf_std.npz"
            np.savez(p, mean=valid_mean, std=bad_std_inf)
            with self.assertRaises(ValueError):
                FeatureStandardizer.load(p)

            # Negative std
            neg_std = valid_std.copy()
            neg_std[1, 0, 2] = -0.1
            p = root / "neg_std.npz"
            np.savez(p, mean=valid_mean, std=neg_std)
            with self.assertRaises(ValueError):
                FeatureStandardizer.load(p)

            # Invalid eps (negative / NaN)
            for bad_eps in (-1e-5, np.nan):
                p = root / f"bad_eps_{bad_eps}.npz"
                np.savez(p, mean=valid_mean, std=valid_std, eps=np.array([bad_eps], dtype=np.float32))
                with self.assertRaises(ValueError):
                    FeatureStandardizer.load(p)


if __name__ == "__main__":
    unittest.main()
