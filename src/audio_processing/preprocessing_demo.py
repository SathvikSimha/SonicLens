"""SonicLens Phase 1 Audio Processing Demonstration.

This module provides modular demonstration functions for loading, resampling,
segmenting, extracting time-frequency features (STFT and log-Mel spectrograms),
and visualising mono and multichannel audio recordings.

Note:
    This is Phase 1 demonstration code, not a completed production
    preprocessing pipeline.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def load_audio(file_path: str | Path) -> dict[str, Any]:
    """Load an audio file and return channels-first audio with metadata.

    Preserves the original sample rate and channel count without downmixing.
    Uses ``soundfile`` as the primary reader and falls back to ``librosa`` for
    formats not supported by libsndfile.

    Args:
        file_path: Path to the input audio file.

    Returns:
        Dictionary containing:
            - ``audio``: ``np.ndarray`` of shape ``(channels, samples)`` (float32).
            - ``sample_rate``: Original sample rate in Hz (int).
            - ``channels``: Number of audio channels (int).
            - ``num_samples``: Number of samples per channel (int).
            - ``duration``: Recording duration in seconds (float).
            - ``file_path``: Resolved string path to the loaded file.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist or is not a file.
        ValueError: If the loaded audio is empty or has invalid dimensions.
        RuntimeError: If the audio file cannot be decoded.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        # soundfile returns (samples, channels); transpose to (channels, samples).
        audio = data.T
    except (sf.LibsndfileError, RuntimeError):
        try:
            loaded, sample_rate = librosa.load(str(path), sr=None, mono=False)
        except Exception as exc:
            raise RuntimeError(f"Failed to load audio file '{path}': {exc}") from exc

        audio = np.asarray(loaded, dtype=np.float32)
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]

    if audio.ndim != 2 or audio.shape[0] == 0 or audio.shape[1] == 0:
        raise ValueError(f"Loaded audio from '{path}' is empty or has invalid shape {audio.shape}.")

    num_channels, num_samples = audio.shape
    duration = float(num_samples) / float(sample_rate)

    return {
        "audio": audio,
        "sample_rate": int(sample_rate),
        "channels": int(num_channels),
        "num_samples": int(num_samples),
        "duration": duration,
        "file_path": str(path),
    }


def resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int,
) -> dict[str, Any]:
    """Resample audio to a target sample rate, preserving all channels.

    Each channel is resampled independently. The original ``audio`` array is
    never modified in place.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.
        orig_sr: Original sample rate in Hz.
        target_sr: Desired target sample rate in Hz.

    Returns:
        Dictionary containing:
            - ``audio``: Resampled ``np.ndarray`` of shape ``(channels, new_samples)``.
            - ``sample_rate``: Target sample rate in Hz (int).
            - ``original_sample_rate``: Original sample rate in Hz (int).
            - ``channels``: Number of channels (int).
            - ``num_samples``: Number of samples per channel after resampling (int).
            - ``duration``: Duration in seconds after resampling (float).

    Raises:
        ValueError: If ``audio`` is not 2D or sample rates are not positive.
    """
    _validate_audio_array(audio)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(
            f"Sample rates must be positive integers (got orig_sr={orig_sr}, target_sr={target_sr})."
        )

    if orig_sr == target_sr:
        resampled = audio.copy()
    else:
        resampled_channels = [
            librosa.resample(y=audio[ch], orig_sr=orig_sr, target_sr=target_sr)
            for ch in range(audio.shape[0])
        ]
        resampled = np.stack(resampled_channels, axis=0).astype(np.float32)

    num_channels, num_samples = resampled.shape
    return {
        "audio": resampled,
        "sample_rate": int(target_sr),
        "original_sample_rate": int(orig_sr),
        "channels": int(num_channels),
        "num_samples": int(num_samples),
        "duration": float(num_samples) / float(target_sr),
    }


def create_mono_derivative(audio: np.ndarray) -> np.ndarray:
    """Create a separate mono derivative without modifying the original audio.

    Useful for models such as CLAP that may expect single-channel input, while
    keeping the original multichannel recording intact for spatial models such
    as SELD.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.

    Returns:
        New ``np.ndarray`` of shape ``(1, samples)``.
    """
    _validate_audio_array(audio)
    if audio.shape[0] == 1:
        return audio.copy()
    return np.mean(audio, axis=0, keepdims=True).astype(np.float32)


def segment_audio(
    audio: np.ndarray,
    sample_rate: int,
    segment_duration: float,
    overlap: float = 0.0,
    pad_last: bool = True,
) -> list[dict[str, Any]]:
    """Split audio into fixed-duration segments with optional overlap.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.
        sample_rate: Sample rate of ``audio`` in Hz.
        segment_duration: Target duration of each segment in seconds (> 0).
        overlap: Overlap between consecutive segments in seconds (>= 0 and < segment_duration).
        pad_last: If True, zero-pad an incomplete final segment to match
            ``segment_duration``. If False, keep its actual length.

    Returns:
        List of segment dictionaries, each containing:
            - ``index``: Zero-based segment index (int).
            - ``audio``: Segment ``np.ndarray`` of shape ``(channels, segment_samples)``.
            - ``start_time``: Start timestamp in seconds (float).
            - ``end_time``: End timestamp of actual audio content in seconds (float).
            - ``actual_samples``: Unpadded sample count in this segment (int).
            - ``is_complete``: Whether the segment had full duration before padding (bool).
            - ``is_padded``: Whether zero-padding was applied (bool).

    Raises:
        ValueError: If parameters are invalid or result in non-positive step size.
    """
    _validate_audio_array(audio)
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive (got {sample_rate}).")
    if segment_duration <= 0:
        raise ValueError(f"segment_duration must be > 0 (got {segment_duration}).")
    if overlap < 0 or overlap >= segment_duration:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < segment_duration "
            f"(got overlap={overlap}, segment_duration={segment_duration})."
        )

    segment_samples = int(round(segment_duration * sample_rate))
    overlap_samples = int(round(overlap * sample_rate))
    step_samples = segment_samples - overlap_samples

    if segment_samples <= 0 or step_samples <= 0:
        raise ValueError(
            "segment_duration and overlap produce invalid sample counts "
            f"(segment_samples={segment_samples}, step_samples={step_samples})."
        )

    num_channels, total_samples = audio.shape
    segments: list[dict[str, Any]] = []
    start_idx = 0
    seg_idx = 0

    while start_idx < total_samples:
        end_idx = min(start_idx + segment_samples, total_samples)
        actual_samples = end_idx - start_idx
        is_complete = actual_samples == segment_samples
        chunk = audio[:, start_idx:end_idx].copy()

        is_padded = False
        if not is_complete and pad_last:
            pad_width = segment_samples - actual_samples
            chunk = np.pad(chunk, ((0, 0), (0, pad_width)), mode="constant")
            is_padded = True

        segments.append(
            {
                "index": seg_idx,
                "audio": chunk,
                "start_time": float(start_idx) / float(sample_rate),
                "end_time": float(end_idx) / float(sample_rate),
                "actual_samples": int(actual_samples),
                "is_complete": bool(is_complete),
                "is_padded": bool(is_padded),
            }
        )

        if end_idx == total_samples:
            break

        start_idx += step_samples
        seg_idx += 1

    return segments


def extract_stft(
    audio: np.ndarray,
    channel: int = 0,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute the magnitude STFT spectrogram for a selected channel.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.
        channel: Zero-based channel index to analyse.
        n_fft: FFT window size in samples.
        hop_length: Number of samples between successive STFT frames.

    Returns:
        Magnitude spectrogram ``np.ndarray`` of shape ``(1 + n_fft // 2, frames)``.

    Raises:
        ValueError: If channel index or STFT parameters are invalid.
    """
    _validate_audio_array(audio)
    _validate_channel(audio, channel)
    if n_fft <= 0 or hop_length <= 0:
        raise ValueError(f"n_fft and hop_length must be positive (got n_fft={n_fft}, hop_length={hop_length}).")

    stft_matrix = librosa.stft(
        y=audio[channel],
        n_fft=n_fft,
        hop_length=hop_length,
    )
    return np.abs(stft_matrix).astype(np.float32)


def extract_log_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    channel: int = 0,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute a log-Mel spectrogram in decibels (dB) for a selected channel.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.
        sample_rate: Sample rate of ``audio`` in Hz.
        channel: Zero-based channel index to analyse.
        n_mels: Number of Mel frequency bands.
        n_fft: FFT window size in samples.
        hop_length: Number of samples between successive frames.

    Returns:
        Log-Mel spectrogram ``np.ndarray`` in dB of shape ``(n_mels, frames)``.

    Raises:
        ValueError: If channel index, sample rate, or spectrogram parameters are invalid.
    """
    _validate_audio_array(audio)
    _validate_channel(audio, channel)
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive (got {sample_rate}).")
    if n_mels <= 0 or n_fft <= 0 or hop_length <= 0:
        raise ValueError(
            f"n_mels, n_fft, and hop_length must be positive "
            f"(got n_mels={n_mels}, n_fft={n_fft}, hop_length={hop_length})."
        )

    mel_spec = librosa.feature.melspectrogram(
        y=audio[channel],
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    log_mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    return log_mel_db.astype(np.float32)


def plot_waveform(
    audio: np.ndarray,
    sample_rate: int,
    title: str = "Waveform",
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot time-domain waveform(s) for all channels.

    Args:
        audio: Input audio array of shape ``(channels, samples)``.
        sample_rate: Sample rate in Hz.
        title: Figure title.
        save_path: Optional path to save the figure image.
        show: If True, display the plot interactively.

    Returns:
        The created matplotlib ``Figure``.
    """
    _validate_audio_array(audio)
    num_channels, num_samples = audio.shape
    time_axis = np.arange(num_samples) / float(sample_rate)

    fig, axes = plt.subplots(
        num_channels,
        1,
        figsize=(10, 2.5 * num_channels),
        sharex=True,
        squeeze=False,
    )
    for ch in range(num_channels):
        ax = axes[ch, 0]
        ax.plot(time_axis, audio[ch], linewidth=0.7)
        ax.set_ylabel(f"Ch {ch}\nAmplitude")
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Time (s)")
    fig.suptitle(title)
    fig.tight_layout()

    _finalize_figure(fig, save_path=save_path, show=show)
    return fig


def plot_stft_spectrogram(
    stft_magnitude: np.ndarray,
    sample_rate: int,
    hop_length: int = 512,
    channel: int = 0,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot a magnitude STFT spectrogram converted to decibels (dB).

    Args:
        stft_magnitude: Magnitude spectrogram of shape ``(freq_bins, frames)``.
        sample_rate: Sample rate in Hz.
        hop_length: Hop length used when computing the STFT.
        channel: Channel index shown in the title.
        title: Optional custom plot title.
        save_path: Optional path to save the figure image.
        show: If True, display the plot interactively.

    Returns:
        The created matplotlib ``Figure``.
    """
    stft_db = librosa.amplitude_to_db(stft_magnitude, ref=np.max)
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(
        stft_db,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        y_axis="hz",
        ax=ax,
    )
    ax.set_title(title or f"STFT Magnitude Spectrogram (Channel {channel}, sr={sample_rate} Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()

    _finalize_figure(fig, save_path=save_path, show=show)
    return fig


def plot_log_mel_spectrogram(
    log_mel_db: np.ndarray,
    sample_rate: int,
    hop_length: int = 512,
    channel: int = 0,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot a log-Mel spectrogram in decibels (dB).

    Args:
        log_mel_db: Log-Mel spectrogram of shape ``(n_mels, frames)``.
        sample_rate: Sample rate in Hz.
        hop_length: Hop length used when computing the spectrogram.
        channel: Channel index shown in the title.
        title: Optional custom plot title.
        save_path: Optional path to save the figure image.
        show: If True, display the plot interactively.

    Returns:
        The created matplotlib ``Figure``.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(
        log_mel_db,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        ax=ax,
    )
    ax.set_title(title or f"Log-Mel Spectrogram (Channel {channel}, sr={sample_rate} Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Mel)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()

    _finalize_figure(fig, save_path=save_path, show=show)
    return fig


def _validate_audio_array(audio: np.ndarray) -> None:
    """Validate that audio is a non-empty 2D array in (channels, samples) format."""
    if not isinstance(audio, np.ndarray):
        raise TypeError(f"audio must be a numpy.ndarray (got {type(audio).__name__}).")
    if audio.ndim != 2:
        raise ValueError(f"audio must be 2D with shape (channels, samples), got shape {audio.shape}.")
    if audio.shape[0] == 0 or audio.shape[1] == 0:
        raise ValueError(f"audio must be non-empty, got shape {audio.shape}.")


def _validate_channel(audio: np.ndarray, channel: int) -> None:
    """Validate that channel index is within range for the audio array."""
    if channel < 0 or channel >= audio.shape[0]:
        raise ValueError(
            f"channel index {channel} out of range for audio with {audio.shape[0]} channel(s)."
        )


def _finalize_figure(
    fig: plt.Figure,
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """Save and/or display a matplotlib figure, closing it when not shown."""
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_path), dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the preprocessing demonstration."""
    parser = argparse.ArgumentParser(
        description=(
            "SonicLens Phase 1 Audio Processing Demonstration: loads audio in "
            "channels-first format, resamples without overwriting the original, "
            "segments audio, extracts STFT & log-Mel features, and optionally plots."
        )
    )
    parser.add_argument(
        "audio_path",
        type=str,
        help="Path to the input audio file (e.g., WAV, FLAC, MP3).",
    )
    parser.add_argument(
        "--target-sr",
        type=int,
        default=48000,
        help="Target sample rate in Hz for resampling (default: 48000).",
    )
    parser.add_argument(
        "--segment-duration",
        type=float,
        default=2.0,
        help="Duration of each audio segment in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Overlap between consecutive segments in seconds (default: 0.5).",
    )
    parser.add_argument(
        "--n-fft",
        type=int,
        default=2048,
        help="FFT window size in samples (default: 2048).",
    )
    parser.add_argument(
        "--hop-length",
        type=int,
        default=512,
        help="Hop length in samples for STFT and Mel spectrograms (default: 512).",
    )
    parser.add_argument(
        "--n-mels",
        type=int,
        default=128,
        help="Number of Mel frequency bands (default: 128).",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=0,
        help="Channel index to use for STFT and log-Mel extraction (default: 0).",
    )
    parser.add_argument(
        "--demo-mono",
        action="store_true",
        help="Demonstrate non-destructive mono derivative creation (for CLAP compatibility).",
    )
    parser.add_argument(
        "--save-plots",
        type=str,
        default=None,
        help="Optional directory path to save waveform, STFT, and log-Mel PNG plots.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display generated plots interactively.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating visualizations.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the Phase 1 audio preprocessing demonstration CLI."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        # 1. Load original audio (channels-first, preserving all channels)
        original = load_audio(args.audio_path)
        print("=== Original Audio ===")
        print(f"File        : {original['file_path']}")
        print(f"Shape       : {original['audio'].shape} (channels, samples)")
        print(f"Sample rate : {original['sample_rate']} Hz")
        print(f"Channels    : {original['channels']}")
        print(f"Samples     : {original['num_samples']}")
        print(f"Duration    : {original['duration']:.3f} s")

        # 2. Resample (non-destructive, preserving channel count)
        resampled = resample_audio(
            original["audio"],
            orig_sr=original["sample_rate"],
            target_sr=args.target_sr,
        )
        print("\n=== Resampled Audio ===")
        print(f"Shape       : {resampled['audio'].shape} (channels, samples)")
        print(f"Sample rate : {resampled['sample_rate']} Hz (original: {resampled['original_sample_rate']} Hz)")
        print(f"Channels    : {resampled['channels']} (preserved)")
        print(f"Samples     : {resampled['num_samples']}")
        print(f"Duration    : {resampled['duration']:.3f} s")

        # 3. Optional non-destructive mono derivative for CLAP compatibility
        if args.demo_mono:
            mono_audio = create_mono_derivative(resampled["audio"])
            print("\n=== Mono Derivative (CLAP Compatibility Demo) ===")
            print(f"Original multichannel shape : {resampled['audio'].shape} (preserved for SELD)")
            print(f"Mono derivative shape       : {mono_audio.shape} (separate array)")

        # 4. Segment resampled audio
        segments = segment_audio(
            resampled["audio"],
            sample_rate=resampled["sample_rate"],
            segment_duration=args.segment_duration,
            overlap=args.overlap,
        )
        print(f"\n=== Segmentation ({len(segments)} segment(s)) ===")
        for seg in segments:
            status = "complete" if seg["is_complete"] else ("padded" if seg["is_padded"] else "partial")
            print(
                f"Segment {seg['index']:02d}: "
                f"{seg['start_time']:.3f}s - {seg['end_time']:.3f}s | "
                f"shape={seg['audio'].shape} | actual_samples={seg['actual_samples']} ({status})"
            )

        # 5. Extract STFT and Log-Mel Spectrogram on selected channel
        stft_mag = extract_stft(
            resampled["audio"],
            channel=args.channel,
            n_fft=args.n_fft,
            hop_length=args.hop_length,
        )
        log_mel = extract_log_mel_spectrogram(
            resampled["audio"],
            sample_rate=resampled["sample_rate"],
            channel=args.channel,
            n_mels=args.n_mels,
            n_fft=args.n_fft,
            hop_length=args.hop_length,
        )
        print(f"\n=== Feature Extraction (Channel {args.channel}) ===")
        print(f"STFT magnitude shape   : {stft_mag.shape} (freq_bins, frames)")
        print(f"Log-Mel spec shape     : {log_mel.shape} (n_mels, frames)")

        # 6. Visualizations
        if not args.no_plots and (args.save_plots is not None or args.show_plots):
            save_dir = Path(args.save_plots) if args.save_plots is not None else None
            plot_waveform(
                resampled["audio"],
                sample_rate=resampled["sample_rate"],
                title=f"Waveform ({Path(original['file_path']).name}, {resampled['sample_rate']} Hz)",
                save_path=(save_dir / "waveform.png") if save_dir else None,
                show=args.show_plots,
            )
            plot_stft_spectrogram(
                stft_mag,
                sample_rate=resampled["sample_rate"],
                hop_length=args.hop_length,
                channel=args.channel,
                save_path=(save_dir / "stft_spectrogram.png") if save_dir else None,
                show=args.show_plots,
            )
            plot_log_mel_spectrogram(
                log_mel,
                sample_rate=resampled["sample_rate"],
                hop_length=args.hop_length,
                channel=args.channel,
                save_path=(save_dir / "log_mel_spectrogram.png") if save_dir else None,
                show=args.show_plots,
            )
            if save_dir is not None:
                print(f"\nPlots saved to: {save_dir}")

    except (FileNotFoundError, ValueError, TypeError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
