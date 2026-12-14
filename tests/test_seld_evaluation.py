import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.seld.dataset_loader import AnnotationRecord
from src.seld.evaluation import (
    angular_distance_deg,
    evaluate_seld_predictions,
    stitch_chunk_predictions,
    write_dcase_prediction_csv,
)
from src.seld.targets import build_multi_accdoa_target, decode_multi_accdoa_target


class TestSeldEvaluation(unittest.TestCase):
    def test_angular_distance_and_csv_export(self) -> None:
        self.assertAlmostEqual(angular_distance_deg(0, 0, 90, 0), 90.0, places=4)
        self.assertAlmostEqual(angular_distance_deg(-180, 0, 180, 0), 0.0, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "pred.csv"
            write_dcase_prediction_csv(
                [{"frame": 0, "class_index": 1, "azimuth_deg": -50, "elevation_deg": 30}],
                out_csv,
            )
            text = out_csv.read_text(encoding="utf-8").strip()
            self.assertEqual(text, "0,1,-50,30")

    def test_stitch_and_perfect_evaluation(self) -> None:
        gt = [
            AnnotationRecord(2, 1, "Male speech, man speaking", 0, -50, 30),
            AnnotationRecord(55, 12, "Knock", 0, 120, 0),
        ]
        full_target = build_multi_accdoa_target(gt, num_label_frames=70)

        chunk0 = {
            "recording_id": "dev-test-sony/rec_001",
            "predictions": full_target[0:50],
            "start_label_frame": 0,
            "valid_label_frames": 50,
        }
        # Padded chunk 1 (20 valid frames + 30 padded)
        padded_tail = np.zeros((50, 3, 3, 13), dtype=np.float32)
        padded_tail[:20] = full_target[50:70]
        chunk1 = {
            "recording_id": "dev-test-sony/rec_001",
            "predictions": padded_tail,
            "start_label_frame": 50,
            "valid_label_frames": 20,
        }

        stitched = stitch_chunk_predictions([chunk0, chunk1])
        self.assertEqual(stitched["dev-test-sony/rec_001"].shape, (70, 3, 3, 13))

        metrics = evaluate_seld_predictions(
            stitched,
            {"dev-test-sony/rec_001": gt},
            activity_threshold=0.5,
            doa_threshold_deg=20.0,
        )
        self.assertAlmostEqual(metrics["ER_20"], 0.0, places=5)
        self.assertAlmostEqual(metrics["F_20"], 1.0, places=5)
        self.assertLess(metrics["LE_CD"], 1.0)
        self.assertAlmostEqual(metrics["LR_CD"], 1.0, places=5)
        self.assertLess(metrics["SELD_score"], 0.01)


if __name__ == "__main__":
    unittest.main()
