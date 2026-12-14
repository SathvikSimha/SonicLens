import unittest

import numpy as np

from src.seld.dataset_loader import AnnotationRecord
from src.seld.targets import build_multi_accdoa_target, decode_multi_accdoa_target


class TestSeldTargets(unittest.TestCase):
    def test_build_and_decode_multi_accdoa_roundtrip(self) -> None:
        records = [
            AnnotationRecord(
                frame=2,
                class_index=1,
                class_name="Male speech, man speaking",
                source_index=1,
                azimuth_deg=-50,
                elevation_deg=30,
            ),
            AnnotationRecord(
                frame=2,
                class_index=1,
                class_name="Male speech, man speaking",
                source_index=2,
                azimuth_deg=45,
                elevation_deg=-15,
            ),
            AnnotationRecord(
                frame=5,
                class_index=12,
                class_name="Knock",
                source_index=0,
                azimuth_deg=120,
                elevation_deg=0,
            ),
        ]

        target = build_multi_accdoa_target(records, num_label_frames=10)
        self.assertEqual(target.shape, (10, 3, 3, 13))
        self.assertEqual(target.dtype, np.float32)

        # Two overlapping same-class tracks at frame 2
        self.assertAlmostEqual(float(np.linalg.norm(target[2, 0, :, 1])), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(target[2, 1, :, 1])), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(target[2, 2, :, 1])), 0.0, places=5)

        decoded = decode_multi_accdoa_target(target, activity_threshold=0.5)
        self.assertEqual(len(decoded), 3)
        self.assertEqual(decoded[0]["frame"], 2)
        self.assertEqual(decoded[0]["azimuth_deg"], -50)
        self.assertEqual(decoded[0]["elevation_deg"], 30)
        self.assertEqual(decoded[1]["azimuth_deg"], 45)
        self.assertEqual(decoded[1]["elevation_deg"], -15)
        self.assertEqual(decoded[2]["frame"], 5)
        self.assertEqual(decoded[2]["class_index"], 12)
        self.assertEqual(decoded[2]["azimuth_deg"], 120)

    def test_polyphony_truncation_and_empty_records(self) -> None:
        empty = build_multi_accdoa_target([], num_label_frames=4)
        self.assertEqual(empty.shape, (4, 3, 3, 13))
        self.assertEqual(float(np.abs(empty).sum()), 0.0)

        over_poly = [
            AnnotationRecord(0, 0, "Female speech, woman speaking", i, i * 10, 0)
            for i in range(4)
        ]
        target = build_multi_accdoa_target(over_poly, num_label_frames=2, max_polyphony=3)
        decoded = decode_multi_accdoa_target(target, activity_threshold=0.5)
        self.assertEqual(len(decoded), 3)


if __name__ == "__main__":
    unittest.main()
