"""Feature standardization utilities for SonicLens SELD."""

from __future__ import annotations

import math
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
        split_fingerprint: str | None = None,
    ) -> None:
        self.mean = mean.astype(np.float32) if mean is not None else None
        self.std = std.astype(np.float32) if std is not None else None
        self.eps = float(eps)
        self.split_fingerprint = split_fingerprint

    def _to_ctf(self, arr: np.ndarray, time_major: bool = False, layout: str | None = None) -> np.ndarray:
        effective = layout or ("tcf" if time_major else "ctf")
        if effective == "ctf":
            return arr
        if effective == "tcf":
            return np.transpose(arr, (1, 0, 2))
        if effective == "cft":
            return np.transpose(arr, (0, 2, 1))
        raise ValueError(f"Unsupported feature layout '{effective}'; expected 'ctf', 'tcf', or 'cft'.")

    def fit(
        self,
        feature_tensors: Iterable[np.ndarray],
        time_major: bool = False,
        layout: str | None = None,
    ) -> "FeatureStandardizer":
        """Compute per-channel, per-mel-bin mean and std from training feature arrays.

        Args:
            feature_tensors: Iterable of 3D feature arrays.
            time_major: If ``True`` (and ``layout`` is None), treats inputs as ``(T, C, F)``.
            layout: Explicit input axis order: ``"ctf"`` ``(7, T, 64)``, ``"tcf"`` ``(T, 7, 64)``,
                or ``"cft"`` ``(7, 64, T)`` (as returned by ``extract_foa_features``).
        """
        total_frames = 0
        sum_cf: np.ndarray | None = None
        sum_sq_cf: np.ndarray | None = None

        for arr in feature_tensors:
            x = np.asarray(arr, dtype=np.float64)
            if x.ndim != 3:
                raise ValueError(f"Expected 3D feature array, got shape {x.shape}.")
            x = self._to_ctf(x, time_major=time_major, layout=layout)  # (C, T, F)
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

    def save(
        self,
        path: str | Path,
        split_fingerprint: str | None = None,
    ) -> Path:
        """Save fitted statistics (and optional split provenance) to a ``.npz`` file."""
        if self.mean is None or self.std is None:
            raise RuntimeError("Cannot save unfitted FeatureStandardizer.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fp = split_fingerprint if split_fingerprint is not None else self.split_fingerprint
        payload: dict[str, np.ndarray] = {
            "mean": self.mean,
            "std": self.std,
            "eps": np.array([self.eps], dtype=np.float32),
        }
        if fp is not None:
            payload["split_fingerprint"] = np.array([str(fp)], dtype=np.str_)
            self.split_fingerprint = str(fp)
        np.savez(out, **payload)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "FeatureStandardizer":
        """Load and validate statistics from a ``.npz`` file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Feature stats file not found: {p}")

        with np.load(p, allow_pickle=False) as data:
            if "mean" not in data.files or "std" not in data.files:
                raise ValueError(
                    f"Invalid feature stats file '{p}': missing required 'mean' or 'std' array."
                )

            mean = np.asarray(data["mean"], dtype=np.float32)
            std = np.asarray(data["std"], dtype=np.float32)

            if mean.ndim != 3 or mean.shape[1] != 1 or mean.shape[0] <= 0 or mean.shape[2] <= 0:
                raise ValueError(
                    f"Invalid 'mean' shape in '{p}': expected (C, 1, F), got {mean.shape}."
                )
            if std.ndim != 3 or std.shape[1] != 1 or std.shape != mean.shape:
                raise ValueError(
                    f"Invalid or mismatched 'std' shape in '{p}': mean={mean.shape}, std={std.shape}."
                )
            if not np.all(np.isfinite(mean)):
                raise ValueError(f"Non-finite values in 'mean' loaded from '{p}'.")
            if not np.all(np.isfinite(std)):
                raise ValueError(f"Non-finite values in 'std' loaded from '{p}'.")
            if np.any(std < 0.0):
                raise ValueError(f"Negative standard deviation values in 'std' loaded from '{p}'.")

            if "eps" in data.files:
                eps_arr = np.asarray(data["eps"]).reshape(-1)
                if eps_arr.size == 0:
                    raise ValueError(f"Empty 'eps' array in '{p}'.")
                eps = float(eps_arr[0])
            else:
                eps = 1e-8

            if not math.isfinite(eps) or eps < 0.0:
                raise ValueError(f"Invalid 'eps' value ({eps!r}) loaded from '{p}'.")

            split_fp: str | None = None
            if "split_fingerprint" in data.files:
                fp_arr = np.asarray(data["split_fingerprint"]).reshape(-1)
                if fp_arr.size > 0 and str(fp_arr[0]).strip():
                    split_fp = str(fp_arr[0]).strip()

        return cls(mean=mean, std=std, eps=eps, split_fingerprint=split_fp)
