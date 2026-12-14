"""Feature standardization utilities for SonicLens SELD."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


class FeatureStandardizer:
    """Streaming per-channel, per-frequency-bin z-score normalizer for ``(7, T, 64)`` features."""

    def __init__(
        self,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        eps: float = 1e-8,
    ) -> None:
        self.mean = mean.astype(np.float32) if mean is not None else None
        self.std = std.astype(np.float32) if std is not None else None
        self.eps = float(eps)

    def fit(self, feature_tensors: Iterable[np.ndarray], time_major: bool = False) -> "FeatureStandardizer":
        """Compute per-channel, per-mel-bin mean and std from training feature arrays.

        Args:
            feature_tensors: Iterable of arrays shaped ``(7, T, 64)`` (or ``(T, 7, 64)``
                when ``time_major=True``).
            time_major: Whether input arrays are ``(T, C, F)`` instead of ``(C, T, F)``.
        """
        total_frames = 0
        sum_cf: np.ndarray | None = None
        sum_sq_cf: np.ndarray | None = None

        for arr in feature_tensors:
            x = np.asarray(arr, dtype=np.float64)
            if x.ndim != 3:
                raise ValueError(f"Expected 3D feature array, got shape {x.shape}.")
            if time_major:
                x = np.transpose(x, (1, 0, 2))  # (C, T, F)
            c, t, f = x.shape
            if sum_cf is None:
                sum_cf = np.zeros((c, f), dtype=np.float64)
                sum_sq_cf = np.zeros((c, f), dtype=np.float64)
            sum_cf += x.sum(axis=1)
            sum_sq_cf += (x * x).sum(axis=1)
            total_frames += t

        if total_frames == 0 or sum_cf is None or sum_sq_cf is None:
            raise ValueError("Cannot fit FeatureStandardizer on empty feature sequence.")

        mean_cf = sum_cf / total_frames
        var_cf = np.maximum(sum_sq_cf / total_frames - mean_cf * mean_cf, 0.0)
        std_cf = np.sqrt(var_cf)

        self.mean = mean_cf[:, np.newaxis, :].astype(np.float32)
        self.std = std_cf[:, np.newaxis, :].astype(np.float32)
        return self

    def transform(self, features: np.ndarray, time_major: bool = False) -> np.ndarray:
        """Standardize a ``(7, T, 64)`` (or ``(T, 7, 64)``) feature array."""
        if self.mean is None or self.std is None:
            raise RuntimeError("FeatureStandardizer must be fitted or loaded before calling transform().")
        x = np.asarray(features, dtype=np.float32)
        if time_major:
            mean = np.transpose(self.mean, (1, 0, 2))  # (1, C, F)
            std = np.transpose(self.std, (1, 0, 2))
        else:
            mean = self.mean  # (C, 1, F)
            std = self.std
        return ((x - mean) / (std + self.eps)).astype(np.float32)

    def save(self, path: str | Path) -> Path:
        """Save fitted statistics to a ``.npz`` file."""
        if self.mean is None or self.std is None:
            raise RuntimeError("Cannot save unfitted FeatureStandardizer.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, mean=self.mean, std=self.std, eps=np.array([self.eps], dtype=np.float32))
        return out

    @classmethod
    def load(cls, path: str | Path) -> "FeatureStandardizer":
        """Load statistics from a ``.npz`` file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Feature stats file not found: {p}")
        data = np.load(p)
        eps = float(data["eps"][0]) if "eps" in data else 1e-8
        return cls(mean=data["mean"], std=data["std"], eps=eps)
