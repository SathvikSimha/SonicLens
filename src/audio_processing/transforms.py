"""Audio resampling, mono-derivative generation, and time-frequency transforms."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import librosa
import numpy as np

from src.audio_processing.utils import (
    validate_audio_array,
    validate_channel,
    validate_positive_int,
)

logger = logging.getLogger(__name__)


@dataclass
class ResampledAudio:
    """Result of non-destructive per-channel resampling."""

    audio: np.ndarray
    sample_rate: int
    original_sample_rate: int
    channels: int
    num_samples: int
    duration: float

    def to_dict(self) -> dict[str, Any]:
        """Convert resampled audio and metadata to a plain dictionary."""
        return {
            "audio": self.audio,
            "sample_rate": self.sample_rate,
            "original_sample_rate": self.original_sample_rate,
            "channels": self.channels,
            "num_samples": self.num_samples,
            "duration": self.duration,
        }


def resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int,
    res_type: str = "soxr_hq",
) -> ResampledAudio:
    """Resample audio to ``target_sr`` per channel without mutating ``audio``.

    Preserves all channels in channels-first ``(channels, samples)`` layout.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.
        orig_sr: Original sample rate in Hz.
        target_sr: Desired target sample rate in Hz.
        res_type: Resampling algorithm passed to ``librosa.resample``.

    Returns:
        :class:`ResampledAudio` containing the resampled ``(channels, new_samples)`` array.

    Raises:
        TypeError: If ``audio`` is not a ``numpy.ndarray`` or sample rates are not ints.
        ValueError: If ``audio`` shape or sample rates are invalid.
    """
    validate_audio_array(audio)
    validate_positive_int(orig_sr, "orig_sr")
    validate_positive_int(target_sr, "target_sr")

    if orig_sr == target_sr:
        resampled = np.array(audio, dtype=np.float32, copy=True)
    else:
        resampled_channels = [
            librosa.resample(
                y=np.asarray(audio[ch], dtype=np.float32),
                orig_sr=int(orig_sr),
                target_sr=int(target_sr),
                res_type=res_type,
            )
            for ch in range(audio.shape[0])
        ]
        resampled = np.stack(resampled_channels, axis=0).astype(np.float32)

    num_channels, num_samples = resampled.shape
    duration = float(num_samples) / float(target_sr)

    logger.debug(
        "Resampled audio from %d Hz to %d Hz: %s -> %s",
        orig_sr,
        target_sr,
        audio.shape,
        resampled.shape,
    )

    return ResampledAudio(
        audio=resampled,
        sample_rate=int(target_sr),
        original_sample_rate=int(orig_sr),
        channels=int(num_channels),
        num_samples=int(num_samples),
        duration=duration,
    )


def create_mono_derivative(audio: np.ndarray, mode: str = "mean") -> np.ndarray:
    """Create a separate ``(1, samples)`` mono derivative for CLAP compatibility.

    Never modifies the original multichannel ``audio`` array, which must remain
    intact for spatial SELD processing.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.
        mode: Downmix strategy: ``"mean"`` (average across channels) or
            ``"channel_0"`` (copy first channel).

    Returns:
        New ``np.ndarray`` of shape ``(1, samples)`` and dtype ``float32``.

    Raises:
        ValueError: If ``mode`` is unsupported or ``audio`` is invalid.
    """
    validate_audio_array(audio)

    if mode not in ("mean", "channel_0"):
        raise ValueError(f"Unsupported mono_mode '{mode}'. Expected 'mean' or 'channel_0'.")

    if audio.shape[0] == 1:
        return np.array(audio, dtype=np.float32, copy=True)

    if mode == "channel_0":
        return np.array(audio[:1, :], dtype=np.float32, copy=True)

    return np.mean(audio, axis=0, keepdims=True, dtype=np.float32)


def extract_stft(
    audio: np.ndarray,
    channel: int = 0,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: str = "hann",
) -> np.ndarray:
    """Compute the magnitude STFT spectrogram for a single channel.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.
        channel: Zero-based channel index to analyse.
        n_fft: FFT window size in samples.
        hop_length: Hop length between consecutive STFT frames.
        win_length: Optional window length (defaults to ``n_fft``).
        window: Window specification passed to ``librosa.stft``.

    Returns:
        Magnitude spectrogram ``np.ndarray`` of shape ``(1 + n_fft // 2, frames)`` (float32).
    """
    validate_audio_array(audio)
    validate_channel(audio, channel)
    validate_positive_int(n_fft, "n_fft")
    validate_positive_int(hop_length, "hop_length")
    if win_length is not None:
        validate_positive_int(win_length, "win_length")

    stft_matrix = librosa.stft(
        y=np.asarray(audio[channel], dtype=np.float32),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
    )
    return np.abs(stft_matrix).astype(np.float32)


def extract_multichannel_stft(
    audio: np.ndarray,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    window: str = "hann",
) -> np.ndarray:
    """Compute magnitude STFT spectrograms for all channels.

    Returns:
        Array of shape ``(channels, 1 + n_fft // 2, frames)`` (float32).
    """
    validate_audio_array(audio)
    specs = [
        extract_stft(
            audio,
            channel=ch,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
        )
        for ch in range(audio.shape[0])
    ]
    return np.stack(specs, axis=0).astype(np.float32)


def extract_log_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    channel: int = 0,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    fmin: float = 0.0,
    fmax: float | None = None,
    ref: float | Callable[[np.ndarray], float] = np.max,
    top_db: float | None = 80.0,
) -> np.ndarray:
    """Compute a log-Mel spectrogram in decibels (dB) for a single channel.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.
        sample_rate: Sample rate of ``audio`` in Hz.
        channel: Zero-based channel index to analyse.
        n_mels: Number of Mel filterbank bands.
        n_fft: FFT window size in samples.
        hop_length: Hop length in samples between successive frames.
        fmin: Lowest frequency in Hz.
        fmax: Highest frequency in Hz (defaults to ``sample_rate / 2``).
        ref: Reference power for decibel scaling (default ``np.max``).
        top_db: Threshold output at ``top_db`` below peak.

    Returns:
        Log-Mel spectrogram ``np.ndarray`` in dB of shape ``(n_mels, frames)`` (float32).
    """
    validate_audio_array(audio)
    validate_channel(audio, channel)
    validate_positive_int(sample_rate, "sample_rate")
    validate_positive_int(n_mels, "n_mels")
    validate_positive_int(n_fft, "n_fft")
    validate_positive_int(hop_length, "hop_length")

    mel_spec = librosa.feature.melspectrogram(
        y=np.asarray(audio[channel], dtype=np.float32),
        sr=int(sample_rate),
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
    )
    log_mel_db = librosa.power_to_db(mel_spec, ref=ref, top_db=top_db)
    return log_mel_db.astype(np.float32)


def extract_multichannel_log_mel(
    audio: np.ndarray,
    sample_rate: int,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    fmin: float = 0.0,
    fmax: float | None = None,
    ref: float | Callable[[np.ndarray], float] = np.max,
    top_db: float | None = 80.0,
) -> np.ndarray:
    """Compute log-Mel spectrograms in dB for all channels.

    Returns:
        Array of shape ``(channels, n_mels, frames)`` (float32).
    """
    validate_audio_array(audio)
    specs = [
        extract_log_mel_spectrogram(
            audio,
            sample_rate=sample_rate,
            channel=ch,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            fmin=fmin,
            fmax=fmax,
            ref=ref,
            top_db=top_db,
        )
        for ch in range(audio.shape[0])
    ]
    return np.stack(specs, axis=0).astype(np.float32)
