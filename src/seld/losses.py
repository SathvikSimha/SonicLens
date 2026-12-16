"""Multi-ACCDOA ADPIT loss function for SonicLens SELD."""

from __future__ import annotations

import torch
import torch.nn as nn


class ADPITLoss(nn.Module):
    """Auxiliary Duplicating Permutation Invariant Training (ADPIT) MSE loss.

    Expects predictions and targets of shape ``(B, T_label, 3, 3, num_classes)``,
    where axis 2 is ``max_polyphony=3`` tracks and axis 3 is ``(x, y, z)``.
    Supports an optional boolean ``frame_mask`` of shape ``(B, T_label)`` to
    exclude zero-padded tail frames from the loss.
    """

    _PERMUTATIONS: tuple[tuple[int, int, int], ...] = (
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (1, 0, 0),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    )

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if predictions.shape != targets.shape:
            raise ValueError(
                f"Shape mismatch: predictions {tuple(predictions.shape)} vs targets {tuple(targets.shape)}."
            )
        if predictions.ndim != 5 or predictions.shape[2] != 3 or predictions.shape[3] != 3:
            raise ValueError(
                "Expected shape (B, T_label, 3, 3, num_classes), "
                f"got {tuple(predictions.shape)}."
            )

        # Evaluate all 13 ADPIT track-assignment combinations -> (13, B, T_label, num_classes)
        perm_losses = []
        for i0, i1, i2 in self._PERMUTATIONS:
            perm_target = torch.stack(
                [targets[:, :, i0, :, :], targets[:, :, i1, :, :], targets[:, :, i2, :, :]],
                dim=2,
            )
            # Mean squared error over (track=3, xyz=3) per (b, t, class)
            mse_btc = ((predictions - perm_target) ** 2).mean(dim=(2, 3))
            perm_losses.append(mse_btc)

        min_loss_btc, _ = torch.stack(perm_losses, dim=0).min(dim=0)  # (B, T_label, C)
        loss_bt = min_loss_btc.mean(dim=-1)  # (B, T_label)

        if frame_mask is not None:
            mask = frame_mask.to(dtype=loss_bt.dtype)
            denom = mask.sum().clamp_min(1.0)
            return (loss_bt * mask).sum() / denom

        return loss_bt.mean()
