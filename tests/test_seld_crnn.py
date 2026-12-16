import unittest

import numpy as np
import torch

from src.seld.dataset import PrealignedSELDRecording, STARSS23ChunkDataset, create_seld_dataloader
from src.seld.dataset_loader import AnnotationRecord
from src.seld.losses import ADPITLoss
from src.seld.models import SELDNetCRNN


class TestSeldCrnnAndLoss(unittest.TestCase):
    def test_crnn_forward_and_adpit_backward(self) -> None:
        model = SELDNetCRNN(
            in_channels=7,
            nb_mel_bins=64,
            nb_cnn2d_filt=64,
            rnn_size=128,
            nb_heads=8,
            num_classes=13,
            max_polyphony=3,
        )
        criterion = ADPITLoss()

        x = torch.randn(2, 7, 250, 64)
        y = torch.zeros(2, 50, 3, 3, 13)
        y[:, 5, 0, :, 1] = torch.tensor([1.0, 0.0, 0.0]).unsqueeze(0)
        mask = torch.ones(2, 50, dtype=torch.bool)
        mask[1, 30:] = False

        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 50, 3, 3, 13))

        loss = criterion(out, y, frame_mask=mask)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        # Verify gradients flow through head, GRU, and CNN
        self.assertIsNotNone(model.head.weight.grad)
        self.assertIsNotNone(model.cnn[0].conv.weight.grad)

    def test_adpit_permutation_invariance(self) -> None:
        criterion = ADPITLoss()
        target = torch.zeros(1, 4, 3, 3, 13)
        target[0, 0, 0, :, 2] = torch.tensor([1.0, 0.0, 0.0])
        target[0, 0, 1, :, 2] = torch.tensor([0.0, 1.0, 0.0])

        # Swapped track predictions (track 1 <-> track 0) should yield ~0 loss
        pred_swapped = torch.zeros_like(target)
        pred_swapped[0, 0, 0, :, 2] = torch.tensor([0.0, 1.0, 0.0])
        pred_swapped[0, 0, 1, :, 2] = torch.tensor([1.0, 0.0, 0.0])

        loss = criterion(pred_swapped, target)
        self.assertAlmostEqual(float(loss.item()), 0.0, places=6)

    def test_end_to_end_dataloader_to_crnn(self) -> None:
        rng = np.random.default_rng(11)
        rec = PrealignedSELDRecording(
            recording_id="dev-train-sony/fold3_room21_mix001",
            partition="dev-train-sony",
            features_time_major=rng.normal(size=(300, 7, 64)).astype(np.float32),
            valid_annotations=[AnnotationRecord(4, 0, "Female speech, woman speaking", 0, 30, 0)],
        )
        ds = STARSS23ChunkDataset([rec], chunk_label_frames=50, stride_label_frames=50, pad_last=True)
        loader = create_seld_dataloader(ds, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        model = SELDNetCRNN()
        criterion = ADPITLoss()
        preds = model(batch["features"])
        loss = criterion(preds, batch["target"], frame_mask=batch["frame_mask"])
        self.assertEqual(tuple(preds.shape), (2, 50, 3, 3, 13))
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
