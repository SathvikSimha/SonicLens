import unittest

import numpy as np
import torch

from src.seld.dataset import PrealignedSELDRecording, STARSS23ChunkDataset, create_seld_dataloader
from src.seld.dataset_loader import AnnotationRecord
from src.seld.utils import FeatureStandardizer


class TestSeldPyTorchDataset(unittest.TestCase):
    def test_dataset_and_dataloader_shapes_and_metadata(self) -> None:
        rng = np.random.default_rng(7)
        # 60 label frames = 300 feature frames (5.0s + 1.0s tail)
        features_tcf = rng.normal(size=(300, 7, 64)).astype(np.float32)
        records = [
            AnnotationRecord(5, 0, "Female speech, woman speaking", 0, -30, 10),
            AnnotationRecord(55, 12, "Knock", 0, 90, 0),
        ]
        rec = PrealignedSELDRecording(
            recording_id="dev-train-sony/fold3_room21_mix001",
            partition="dev-train-sony",
            features_time_major=features_tcf,
            valid_annotations=records,
        )

        scaler = FeatureStandardizer().fit([features_tcf], time_major=True)
        ds = STARSS23ChunkDataset(
            [rec],
            chunk_label_frames=50,
            stride_label_frames=50,
            pad_last=True,
            standardizer=scaler,
        )
        self.assertEqual(len(ds), 2)

        sample0 = ds[0]
        self.assertEqual(tuple(sample0["features"].shape), (7, 250, 64))
        self.assertEqual(tuple(sample0["target"].shape), (50, 3, 3, 13))
        self.assertEqual(tuple(sample0["frame_mask"].shape), (50,))
        self.assertTrue(bool(sample0["frame_mask"].all()))
        self.assertFalse(sample0["meta"]["is_padded"])
        self.assertEqual(sample0["meta"]["valid_label_frames"], 50)

        sample1 = ds[1]
        self.assertEqual(tuple(sample1["features"].shape), (7, 250, 64))
        self.assertTrue(sample1["meta"]["is_padded"])
        self.assertEqual(sample1["meta"]["valid_label_frames"], 10)
        self.assertEqual(int(sample1["frame_mask"].sum().item()), 10)
        # Rebased frame 55 - 50 = 5 should be active in chunk 1
        self.assertGreater(float(torch.linalg.norm(sample1["target"][5, 0, :, 12])), 0.9)

        loader = create_seld_dataloader(ds, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        self.assertEqual(tuple(batch["features"].shape), (2, 7, 250, 64))
        self.assertEqual(tuple(batch["target"].shape), (2, 50, 3, 3, 13))
        self.assertEqual(tuple(batch["frame_mask"].shape), (2, 50))
        self.assertEqual(len(batch["meta"]["recording_id"]), 2)


if __name__ == "__main__":
    unittest.main()
