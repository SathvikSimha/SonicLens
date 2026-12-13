"""STARSS23 First-Order Ambisonics (FOA) Log-Mel and Intensity Vector extraction.

Implements DCASE 2023 SELD baseline-compatible feature extraction for 4-channel
FOA audio in ACN/SN3D channel order ``(W, Y, Z, X)`` at ``24,000 Hz``.

Output tensor shape is ``(7, n_mels, frames)`` (default ``(7, 64, frames)``) with
``frames = int(num_samples / hop_length)``:
- Channels ``0..3``: 4-channel log-Mel spectrograms for ``W, Y, Z, X``.
- Channels ``4..6``: 3-channel Mel-filtered normalized active Intensity Vectors
  ``(IV_Y, IV_Z, IV_X)`` in stored directional order ``(Y, Z, X)``, computed from
  ``Re(conj(W) * YZX) / (eps + |W|^2 + sum(|YZX|^2) / 3.0)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from src.audio_processing.utils import (
    validate_audio_array,
    validate_positive_float,
    validate_positive_int,
)

FOA_CHANNEL_ORDER: tuple[str, ...] = ("W", "Y", "Z", "X")
OUTPUT_CHANNEL_NAMES: tuple[str, ...] = (
    "log_mel_W",
    "log_mel_Y",
    "log_mel_Z",
    "log_mel_X",
    "iv_Y",
    "iv_Z",
    "iv_X",
)


@dataclass(frozen=True)
class FOAConfig:
    """Configuration for STARSS23 FOA log-Mel + Intensity Vector extraction."""

    sample_rate: int = 24000
    hop_length: int = 480
    win_length: int = 960
    n_fft: int = 1024
    n_mels: int = 64
    fmin: float = 0.0
    fmax: float | None = None
    eps: float = 1e-8
    top_db: float | None = 80.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all FOA feature extraction parameters."""
        validate_positive_int(self.sample_rate, "sample_rate")
        validate_positive_int(self.hop_length, "hop_length")
        validate_positive_int(self.win_length, "win_length")
        validate_positive_int(self.n_fft, "n_fft")
        validate_positive_int(self.n_mels, "n_mels")
        validate_positive_float(self.eps, "eps")
        if self.win_length > self.n_fft:
            raise ValueError(
                f"win_length ({self.win_length}) must be <= n_fft ({self.n_fft})."
            )
        if self.fmin < 0:
            raise ValueError(f"fmin must be >= 0 (got {self.fmin}).")
        if self.fmax is not None and self.fmax <= self.fmin:
            raise ValueError(f"fmax ({self.fmax}) must be > fmin ({self.fmin}).")


def validate_foa_audio(
    audio: np.ndarray,
    sample_rate: int,
    config: FOAConfig,
) -> np.ndarray:
    """Validate 4-channel FOA waveform without modifying, resampling, or downmixing."""
    validate_audio_array(audio)
    validate_positive_int(sample_rate, "sample_rate")

    if audio.shape[0] != 4:
        raise ValueError(
            f"FOA feature extraction requires exactly 4 channels (W, Y, Z, X); "
            f"got {audio.shape[0]} channel(s)."
        )
    if sample_rate != config.sample_rate:
        raise ValueError(
            f"Expected sample_rate={config.sample_rate} Hz for STARSS23 FOA features, "
            f"got {sample_rate} Hz. Resample explicitly before calling."
        )
    if audio.shape[1] < config.hop_length:
        raise ValueError(
            f"Audio length ({audio.shape[1]} samples) is shorter than one hop_length "
            f"({config.hop_length} samples)."
        )
    if not np.all(np.isfinite(audio)):
        raise ValueError("Input FOA audio contains NaN or infinite values.")

    return np.asarray(audio, dtype=np.float32)


def compute_foa_stft(
    audio: np.ndarray,
    config: FOAConfig,
) -> np.ndarray:
    """Compute complex multichannel STFT truncated to ``int(num_samples / hop_length)``."""
    nb_feat_frames = int(audio.shape[1] / config.hop_length)
    specs = [
        librosa.stft(
            y=audio[ch],
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            window="hann",
            center=True,
        )[:, :nb_feat_frames]
        for ch in range(4)
    ]
    return np.stack(specs, axis=0)


def compute_foa_log_mel(
    linear_spectra: np.ndarray,
    mel_basis: np.ndarray,
    config: FOAConfig,
) -> np.ndarray:
    """Compute 4-channel log-Mel spectrograms of shape ``(4, n_mels, frames)``."""
    power_spec = np.abs(linear_spectra) ** 2
    mel_spec = np.einsum("mf,cft->cmt", mel_basis, power_spec)
    log_mel = librosa.power_to_db(
        mel_spec,
        ref=1.0,
        amin=config.eps,
        top_db=config.top_db,
    )
    return log_mel.astype(np.float32)


def compute_foa_intensity_vectors(
    linear_spectra: np.ndarray,
    mel_basis: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute 3-channel Mel-filtered normalized active Intensity Vectors ``(3, n_mels, frames)``.

    Processes FOA directional channels in their stored order ``(Y, Z, X)`` at
    indices ``(1, 2, 3)`` using DCASE 2023 reference normalization:
    ``E = eps + |W|^2 + sum(|YZX|^2, axis=0) / 3.0``.
    """
    w_spec = linear_spectra[0]
    yzx_specs = linear_spectra[1:4]

    numerator = np.real(np.conj(w_spec)[np.newaxis, :, :] * yzx_specs)
    total_energy = eps + (np.abs(w_spec) ** 2) + (np.sum(np.abs(yzx_specs) ** 2, axis=0) / 3.0)
    i_norm = numerator / total_energy[np.newaxis, :, :]

    mel_iv = np.einsum("mf,cft->cmt", mel_basis, i_norm)
    return mel_iv.astype(np.float32)


def extract_foa_features(
    audio: np.ndarray,
    sample_rate: int,
    config: FOAConfig | None = None,
) -> np.ndarray:
    """Extract DCASE 2023 baseline-compatible FOA log-Mel + IV features.

    Args:
        audio: 4-channel FOA waveform in ``(4, samples)`` layout with channel
            order ``(W, Y, Z, X)``. Never modified in place.
        sample_rate: Sampling rate in Hz (must match ``config.sample_rate``).
        config: Optional :class:`FOAConfig` (defaults to STARSS23 24 kHz settings).

    Returns:
        ``float32`` feature tensor of shape ``(7, n_mels, frames)``, with channels
        ``[log_mel_W, log_mel_Y, log_mel_Z, log_mel_X, iv_Y, iv_Z, iv_X]``.
    """
    cfg = config or FOAConfig()
    cfg.validate()
    validated = validate_foa_audio(audio, sample_rate=sample_rate, config=cfg)

    linear_spectra = compute_foa_stft(validated, cfg)
    mel_basis = librosa.filters.mel(
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
    )

    log_mel = compute_foa_log_mel(linear_spectra, mel_basis, cfg)
    foa_iv = compute_foa_intensity_vectors(linear_spectra, mel_basis, eps=cfg.eps)
    return np.concatenate([log_mel, foa_iv], axis=0).astype(np.float32)
