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


if __name__ == "__main__":
    unittest.main()
