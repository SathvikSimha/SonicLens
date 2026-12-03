"""Shared validation, math, and audio-loading utilities for SonicLens CLAP."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np


def l2_normalize(vectors: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D or 2D NumPy array safely without NaN on zero vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Cannot L2-normalize an empty array.")
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    safe_norms = np.maximum(norms, eps)
    return arr / safe_norms


def cosine_similarity_matrix(
    audio_embeddings: np.ndarray,
    text_embeddings: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarity matrix of shape ``(N_audio, N_text)``.

    Both inputs may be 1D (single embedding) or 2D (batch of embeddings).
    Embeddings are L2-normalized before taking the dot product.
    """
    audio = np.asarray(audio_embeddings, dtype=np.float32)
    text = np.asarray(text_embeddings, dtype=np.float32)

    if audio.ndim == 1:
        audio = audio[np.newaxis, :]
    if text.ndim == 1:
        text = text[np.newaxis, :]

    if audio.ndim != 2 or text.ndim != 2:
        raise ValueError(
            f"Expected 1D or 2D embeddings, got shapes {audio.shape} and {text.shape}."
        )
    if audio.shape[1] != text.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: audio={audio.shape[1]}, text={text.shape[1]}."
        )

    audio_norm = l2_normalize(audio, axis=-1)
    text_norm = l2_normalize(text, axis=-1)
    sims = np.matmul(audio_norm, text_norm.T)
    return np.clip(sims, -1.0, 1.0)


def validate_mono_audio(
    waveform: np.ndarray,
    sample_rate: int,
    expected_sr: int = 48000,
) -> np.ndarray:
    """Validate that ``waveform`` is non-empty mono audio at ``expected_sr``.

    Accepts 1D arrays ``(T,)`` or singleton-channel 2D arrays ``(1, T)`` / ``(T, 1)``.
    Multi-channel audio is explicitly rejected to preserve SonicLens's separation
    between mono CLAP inputs and multichannel SELD inputs.
    """
    if sample_rate != expected_sr:
        raise ValueError(
            f"Expected sample rate {expected_sr} Hz for CLAP, got {sample_rate} Hz."
        )

    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 2:
        if 1 in arr.shape:
            arr = arr.reshape(-1)
        else:
            raise ValueError(
                f"CLAP requires mono audio; got multi-channel shape {arr.shape}. "
                "Create a separate mono derivative rather than passing multichannel audio."
            )
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D mono waveform, got {arr.ndim}D array.")

    if arr.size == 0:
        raise ValueError("Audio waveform cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Audio waveform contains NaN or infinite values.")

    return arr


def load_mono_audio(
    audio_path: str | Path,
    target_sr: int = 48000,
) -> Tuple[np.ndarray, int]:
    """Load an audio file as mono float32 at ``target_sr`` using librosa/soundfile."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    import librosa  # Lazy import so module import stays lightweight

    waveform, sr = librosa.load(str(path), sr=target_sr, mono=True)
    validated = validate_mono_audio(waveform, sample_rate=int(sr), expected_sr=target_sr)
    return validated, int(sr)
