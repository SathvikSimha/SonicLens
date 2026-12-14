"""Audio and text embedding generation wrappers for SonicLens CLAP."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from src.clap.model import CLAPModelWrapper
from src.clap.utils import l2_normalize, load_mono_audio, validate_mono_audio


class CLAPEncoder:
    """High-level encoder enforcing mono 48 kHz audio validation and L2 normalization."""

    def __init__(self, model: CLAPModelWrapper | None = None) -> None:
        self.model = model or CLAPModelWrapper()

    @property
    def sample_rate(self) -> int:
        """Expected input sample rate (48,000 Hz by default)."""
        return self.model.config.sample_rate

    def _maybe_normalize(self, embeddings: np.ndarray) -> np.ndarray:
        arr = np.asarray(embeddings, dtype=np.float32)
        if self.model.config.normalize_embeddings:
            return l2_normalize(arr, axis=-1)
        return arr

    def _prepare_audio(self, waveform: np.ndarray) -> np.ndarray:
        """Apply deterministic duration handling for non-fusion CLAP models."""
        if self.model.config.enable_fusion:
            return waveform

        max_samples = 10 * self.sample_rate
        if waveform.shape[0] <= max_samples:
            return waveform

        start = (waveform.shape[0] - max_samples) // 2
        return waveform[start : start + max_samples]

    def encode_audio(
        self,
        waveform: np.ndarray,
        sample_rate: int = 48000,
    ) -> np.ndarray:
        """Validate mono 48 kHz waveform and return a 1D embedding vector ``(D,)``."""
        validated = validate_mono_audio(
            waveform=waveform,
            sample_rate=sample_rate,
            expected_sr=self.sample_rate,
        )
        prepared = self._prepare_audio(validated)
        embeddings = self.model.encode_audio_array(prepared)
        embeddings = self._maybe_normalize(embeddings)
        if embeddings.ndim == 2 and embeddings.shape[0] == 1:
            return embeddings[0]
        return embeddings

    def encode_audio_batch(
        self,
        waveforms: Sequence[np.ndarray],
        sample_rate: int = 48000,
    ) -> np.ndarray:
        """Validate a sequence of mono 48 kHz waveforms and return ``(N, D)`` embeddings."""
        if not waveforms:
            raise ValueError("waveforms cannot be empty.")
        validated_list = [
            self._prepare_audio(
                validate_mono_audio(
                    waveform=w,
                    sample_rate=sample_rate,
                    expected_sr=self.sample_rate,
                )
            )
            for w in waveforms
        ]
        # Stack if equal length; otherwise encode individually and vstack.
        lengths = {w.shape[0] for w in validated_list}
        if len(lengths) == 1:
            batch = np.stack(validated_list, axis=0)
            embeddings = self.model.encode_audio_array(batch)
        else:
            rows = [self.model.encode_audio_array(w)[0] for w in validated_list]
            embeddings = np.stack(rows, axis=0)
        return self._maybe_normalize(embeddings)

    def encode_audio_file(self, audio_path: str | Path) -> np.ndarray:
        """Load an audio file as mono 48 kHz and return its 1D embedding vector."""
        waveform, sr = load_mono_audio(audio_path, target_sr=self.sample_rate)
        return self.encode_audio(waveform, sample_rate=sr)

    def encode_texts(self, descriptions: Sequence[str]) -> np.ndarray:
        """Encode candidate text descriptions into ``(K, D)`` embeddings."""
        cleaned = [d.strip() for d in descriptions]
        if not cleaned or any(not d for d in cleaned):
            raise ValueError("All text descriptions must be non-empty strings.")
        embeddings = self.model.encode_texts(cleaned)
        return self._maybe_normalize(embeddings)
