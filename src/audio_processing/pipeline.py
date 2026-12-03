"""Phase 2 configurable audio preprocessing pipeline for SonicLens."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.audio_processing.loader import AudioMetadata, load_audio
from src.audio_processing.segmentation import AudioSegment, segment_audio
from src.audio_processing.transforms import (
    create_mono_derivative,
    extract_log_mel_spectrogram,
    extract_multichannel_log_mel,
    extract_multichannel_stft,
    extract_stft,
    resample_audio,
)
from src.audio_processing.utils import (
    SUPPORTED_AUDIO_EXTENSIONS,
    validate_positive_float,
    validate_positive_int,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for :class:`AudioProcessingPipeline`.

    Attributes:
        target_sr: Target sample rate in Hz for the primary (multichannel) stream.
        segment_duration: Segment window duration in seconds.
        overlap: Overlap between consecutive segments in seconds.
        pad_last: Whether to zero-pad an incomplete final segment.
        n_fft: FFT window size in samples.
        hop_length: Hop length in samples for STFT and log-Mel extraction.
        n_mels: Number of Mel filterbank bands.
        feature_channel: Channel index used when ``extract_all_channels`` is False.
        extract_stft_features: Whether to compute STFT magnitude spectrograms per segment.
        extract_log_mel_features: Whether to compute log-Mel spectrograms per segment.
        extract_all_channels: If True, extract STFT/log-Mel across all channels
            ``(channels, freq, frames)``; if False, extract only ``feature_channel``.
        generate_clap_mono: Whether to generate a separate mono derivative for CLAP
            without modifying or discarding the multichannel audio for SELD.
        clap_target_sr: Optional target sample rate for the CLAP mono derivative.
            Defaults to ``target_sr`` when ``None``.
        mono_mode: Downmix mode passed to :func:`create_mono_derivative`
            (``"mean"`` or ``"channel_0"``).
    """

    target_sr: int = 48000
    segment_duration: float = 2.0
    overlap: float = 0.5
    pad_last: bool = True
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    feature_channel: int = 0
    extract_stft_features: bool = True
    extract_log_mel_features: bool = True
    extract_all_channels: bool = False
    generate_clap_mono: bool = True
    clap_target_sr: int | None = 48000
    mono_mode: str = "mean"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all configuration parameters."""
        validate_positive_int(self.target_sr, "target_sr")
        validate_positive_float(self.segment_duration, "segment_duration")

        if isinstance(self.overlap, bool) or not isinstance(self.overlap, (int, float)):
            raise TypeError(f"overlap must be a number (got {type(self.overlap).__name__}).")
        if self.overlap < 0 or self.overlap >= self.segment_duration:
            raise ValueError(
                f"overlap must satisfy 0 <= overlap < segment_duration "
                f"(got overlap={self.overlap}, segment_duration={self.segment_duration})."
            )

        validate_positive_int(self.n_fft, "n_fft")
        validate_positive_int(self.hop_length, "hop_length")
        validate_positive_int(self.n_mels, "n_mels")

        if isinstance(self.feature_channel, bool) or not isinstance(self.feature_channel, int):
            raise TypeError(
                f"feature_channel must be an int (got {type(self.feature_channel).__name__})."
            )
        if self.feature_channel < 0:
            raise ValueError(f"feature_channel must be >= 0 (got {self.feature_channel}).")

        if self.clap_target_sr is not None:
            validate_positive_int(self.clap_target_sr, "clap_target_sr")

        if self.mono_mode not in ("mean", "channel_0"):
            raise ValueError(
                f"Unsupported mono_mode '{self.mono_mode}'. Expected 'mean' or 'channel_0'."
            )

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "PipelineConfig":
        """Create a :class:`PipelineConfig` from a dictionary."""
        if not isinstance(config_dict, dict):
            raise TypeError(f"config_dict must be a dict (got {type(config_dict).__name__}).")
        return cls(**config_dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


@dataclass
class SegmentFeatures:
    """Segmented audio chunk paired with extracted time-frequency features."""

    segment: AudioSegment
    stft: np.ndarray | None = None
    log_mel: np.ndarray | None = None
    clap_mono_audio: np.ndarray | None = None
    clap_mono_log_mel: np.ndarray | None = None

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this segment and its feature shapes."""
        return {
            "index": self.segment.index,
            "start_time": self.segment.start_time,
            "end_time": self.segment.end_time,
            "actual_samples": self.segment.actual_samples,
            "is_complete": self.segment.is_complete,
            "is_padded": self.segment.is_padded,
            "audio_shape": list(self.segment.audio.shape),
            "stft_shape": list(self.stft.shape) if self.stft is not None else None,
            "log_mel_shape": list(self.log_mel.shape) if self.log_mel is not None else None,
            "clap_mono_audio_shape": (
                list(self.clap_mono_audio.shape)
                if self.clap_mono_audio is not None
                else None
            ),
            "clap_mono_log_mel_shape": (
                list(self.clap_mono_log_mel.shape)
                if self.clap_mono_log_mel is not None
                else None
            ),
        }


@dataclass
class ProcessedAudioResult:
    """Complete preprocessing output for a single audio recording."""

    file_path: str
    original_metadata: AudioMetadata
    resampled_sample_rate: int
    multichannel_audio: np.ndarray
    clap_mono_audio: np.ndarray | None
    clap_sample_rate: int | None
    segments: list[SegmentFeatures] = field(default_factory=list)
    recording_id: str | None = None

    def __post_init__(self) -> None:
        if self.recording_id is None:
            self.recording_id = Path(self.file_path).stem

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the processed recording."""
        return {
            "recording_id": self.recording_id,
            "file_path": self.file_path,
            "original_metadata": self.original_metadata.to_dict(),
            "resampled_sample_rate": self.resampled_sample_rate,
            "multichannel_shape": list(self.multichannel_audio.shape),
            "clap_mono_shape": (
                list(self.clap_mono_audio.shape)
                if self.clap_mono_audio is not None
                else None
            ),
            "clap_sample_rate": self.clap_sample_rate,
            "num_segments": len(self.segments),
            "segments": [seg.summary() for seg in self.segments],
        }


@dataclass(frozen=True)
class BatchItemError:
    """Error record for a failed file in batch processing."""

    file_path: str
    error_type: str
    message: str

    def to_dict(self) -> dict[str, str]:
        """Convert error record to a plain dictionary."""
        return asdict(self)


@dataclass
class BatchProcessResult:
    """Aggregated result of batch directory or manifest processing."""

    results: list[ProcessedAudioResult] = field(default_factory=list)
    errors: list[BatchItemError] = field(default_factory=list)

    @property
    def total_files(self) -> int:
        """Total number of files attempted."""
        return len(self.results) + len(self.errors)

    @property
    def succeeded(self) -> int:
        """Number of files processed successfully."""
        return len(self.results)

    @property
    def failed(self) -> int:
        """Number of files that failed processing."""
        return len(self.errors)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the batch run."""
        return {
            "total_files": self.total_files,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "results": [res.summary() for res in self.results],
            "errors": [err.to_dict() for err in self.errors],
        }


class AudioProcessingPipeline:
    """Reusable Phase 2 preprocessing pipeline for single-file and batch ingestion."""

    def __init__(self, config: PipelineConfig | dict[str, Any] | None = None) -> None:
        """Initialize the pipeline with a :class:`PipelineConfig` or config dict."""
        if config is None:
            self.config = PipelineConfig()
        elif isinstance(config, dict):
            self.config = PipelineConfig.from_dict(config)
        elif isinstance(config, PipelineConfig):
            config.validate()
            self.config = config
        else:
            raise TypeError(
                f"config must be PipelineConfig, dict, or None (got {type(config).__name__})."
            )

    def process_file(
        self,
        file_path: str | Path,
        recording_id: str | None = None,
    ) -> ProcessedAudioResult:
        """Run the full preprocessing pipeline on a single audio file.

        Preserves the original multichannel waveform at ``config.target_sr`` for
        SELD, while optionally generating a separate mono derivative for CLAP.
        """
        cfg = self.config
        loaded = load_audio(file_path)
        logger.info(
            "Processing '%s' (channels=%d, sr=%d Hz, duration=%.2fs)",
            loaded.file_path,
            loaded.channels,
            loaded.sample_rate,
            loaded.duration,
        )

        # 1. Resample multichannel audio non-destructively (preserving all channels).
        resampled = resample_audio(
            loaded.audio,
            orig_sr=loaded.sample_rate,
            target_sr=cfg.target_sr,
        )

        # 2. Optional separate CLAP mono derivative (multichannel audio stays intact).
        clap_mono: np.ndarray | None = None
        clap_sr: int | None = None
        clap_segments: list[AudioSegment] | None = None

        if cfg.generate_clap_mono:
            mono_at_target = create_mono_derivative(resampled.audio, mode=cfg.mono_mode)
            desired_clap_sr = cfg.clap_target_sr or cfg.target_sr
            if desired_clap_sr != resampled.sample_rate:
                mono_resampled = resample_audio(
                    mono_at_target,
                    orig_sr=resampled.sample_rate,
                    target_sr=desired_clap_sr,
                )
                clap_mono = mono_resampled.audio
                clap_sr = mono_resampled.sample_rate
            else:
                clap_mono = mono_at_target
                clap_sr = resampled.sample_rate

            clap_segments = segment_audio(
                clap_mono,
                sample_rate=clap_sr,
                segment_duration=cfg.segment_duration,
                overlap=cfg.overlap,
                pad_last=cfg.pad_last,
            )

        # 3. Segment multichannel audio.
        mc_segments = segment_audio(
            resampled.audio,
            sample_rate=resampled.sample_rate,
            segment_duration=cfg.segment_duration,
            overlap=cfg.overlap,
            pad_last=cfg.pad_last,
        )

        # 4. Extract STFT / log-Mel features per segment.
        segment_features: list[SegmentFeatures] = []
        for idx, seg in enumerate(mc_segments):
            stft_feat = self._extract_segment_stft(seg.audio)
            log_mel_feat = self._extract_segment_log_mel(seg.audio, resampled.sample_rate)

            seg_clap_audio: np.ndarray | None = None
            seg_clap_mel: np.ndarray | None = None
            if clap_segments is not None and idx < len(clap_segments) and clap_sr is not None:
                seg_clap_audio = clap_segments[idx].audio
                if cfg.extract_log_mel_features:
                    seg_clap_mel = extract_log_mel_spectrogram(
                        seg_clap_audio,
                        sample_rate=clap_sr,
                        channel=0,
                        n_mels=cfg.n_mels,
                        n_fft=cfg.n_fft,
                        hop_length=cfg.hop_length,
                    )

            segment_features.append(
                SegmentFeatures(
                    segment=seg,
                    stft=stft_feat,
                    log_mel=log_mel_feat,
                    clap_mono_audio=seg_clap_audio,
                    clap_mono_log_mel=seg_clap_mel,
                )
            )

        return ProcessedAudioResult(
            file_path=loaded.file_path,
            original_metadata=loaded.metadata,
            resampled_sample_rate=resampled.sample_rate,
            multichannel_audio=resampled.audio,
            clap_mono_audio=clap_mono,
            clap_sample_rate=clap_sr,
            segments=segment_features,
            recording_id=recording_id or Path(loaded.file_path).stem,
        )

    def _extract_segment_stft(self, segment_audio_arr: np.ndarray) -> np.ndarray | None:
        """Extract STFT magnitude feature for a segment according to config."""
        cfg = self.config
        if not cfg.extract_stft_features:
            return None
        if cfg.extract_all_channels:
            return extract_multichannel_stft(
                segment_audio_arr,
                n_fft=cfg.n_fft,
                hop_length=cfg.hop_length,
            )
        return extract_stft(
            segment_audio_arr,
            channel=cfg.feature_channel,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
        )

    def _extract_segment_log_mel(
        self, segment_audio_arr: np.ndarray, sample_rate: int
    ) -> np.ndarray | None:
        """Extract log-Mel spectrogram feature for a segment according to config."""
        cfg = self.config
        if not cfg.extract_log_mel_features:
            return None
        if cfg.extract_all_channels:
            return extract_multichannel_log_mel(
                segment_audio_arr,
                sample_rate=sample_rate,
                n_mels=cfg.n_mels,
                n_fft=cfg.n_fft,
                hop_length=cfg.hop_length,
            )
        return extract_log_mel_spectrogram(
            segment_audio_arr,
            sample_rate=sample_rate,
            channel=cfg.feature_channel,
            n_mels=cfg.n_mels,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
        )

    def process_files(
        self,
        file_paths: Sequence[str | Path],
        fail_fast: bool = False,
    ) -> BatchProcessResult:
        """Process a sequence of audio file paths.

        Args:
            file_paths: Sequence of audio file paths.
            fail_fast: If True, re-raise on the first error. If False, record
                errors in :attr:`BatchProcessResult.errors` and continue.
        """
        batch_result = BatchProcessResult()
        for path in file_paths:
            try:
                res = self.process_file(path)
                batch_result.results.append(res)
            except Exception as exc:
                if fail_fast:
                    raise
                logger.error("Failed to process '%s': %s", path, exc)
                batch_result.errors.append(
                    BatchItemError(
                        file_path=str(path),
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )

        logger.info(
            "Batch completed: total=%d, succeeded=%d, failed=%d",
            batch_result.total_files,
            batch_result.succeeded,
            batch_result.failed,
        )
        return batch_result

    def process_directory(
        self,
        input_dir: str | Path,
        recursive: bool = False,
        extensions: tuple[str, ...] = SUPPORTED_AUDIO_EXTENSIONS,
        fail_fast: bool = False,
    ) -> BatchProcessResult:
        """Discover and process all matching audio files in ``input_dir``.

        Args:
            input_dir: Directory containing audio files.
            recursive: Whether to search subdirectories recursively.
            extensions: Case-insensitive file extensions to include.
            fail_fast: Whether to stop on the first processing error.
        """
        directory = Path(input_dir)
        if not directory.exists():
            raise FileNotFoundError(f"Input directory not found: {directory}")
        if not directory.is_dir():
            raise NotADirectoryError(f"Input path is not a directory: {directory}")

        ext_set = {ext.lower() for ext in extensions}
        iterator = directory.rglob("*") if recursive else directory.iterdir()
        files = sorted(
            p for p in iterator if p.is_file() and p.suffix.lower() in ext_set
        )
        logger.info("Discovered %d audio file(s) in '%s'.", len(files), directory)
        return self.process_files(files, fail_fast=fail_fast)

    def process_manifest(
        self,
        manifest_path: str | Path,
        path_column: str = "file_path",
        base_dir: str | Path | None = None,
        fail_fast: bool = False,
        id_column: str = "clip_id",
        audio_ext: str = ".wav",
    ) -> BatchProcessResult:
        """Process audio files listed in a CSV, JSON, or text manifest.

        Supports manifests with an explicit ``path_column`` (e.g., ``file_path``)
        as well as FSD50K-style CSV manifests containing ``id_column`` (e.g.,
        ``clip_id``), resolving ``<clip_id><audio_ext>`` against ``base_dir``.
        """
        m_path = Path(manifest_path)
        if not m_path.exists() or not m_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {m_path}")

        root = Path(base_dir) if base_dir is not None else m_path.parent
        raw_paths = _read_manifest_paths(
            m_path,
            path_column=path_column,
            id_column=id_column,
            audio_ext=audio_ext,
        )
        resolved_paths = [
            p if Path(p).is_absolute() else root / p for p in raw_paths
        ]
        logger.info(
            "Loaded %d audio path(s) from manifest '%s'.",
            len(resolved_paths),
            m_path,
        )
        return self.process_files(resolved_paths, fail_fast=fail_fast)


def _read_manifest_paths(
    manifest_path: Path,
    path_column: str,
    id_column: str = "clip_id",
    audio_ext: str = ".wav",
) -> list[str]:
    """Read file paths from a CSV, JSON, or newline-delimited text manifest."""
    suffix = manifest_path.suffix.lower()

    if suffix == ".csv":
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"CSV manifest '{manifest_path}' has no header.")
            if path_column in reader.fieldnames:
                return [row[path_column].strip() for row in reader if row[path_column].strip()]
            if id_column in reader.fieldnames:
                return [
                    f"{row[id_column].strip()}{audio_ext}"
                    for row in reader
                    if row[id_column].strip()
                ]
            raise ValueError(
                f"CSV manifest '{manifest_path}' missing required column '{path_column}' or '{id_column}'."
            )

    if suffix == ".json":
        with manifest_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list):
            raise ValueError(f"JSON manifest '{manifest_path}' must contain a list.")
        paths: list[str] = []
        for item in payload:
            if isinstance(item, str):
                if item.strip():
                    paths.append(item.strip())
            elif isinstance(item, dict) and path_column in item:
                val = str(item[path_column]).strip()
                if val:
                    paths.append(val)
            else:
                raise ValueError(
                    f"Invalid entry in JSON manifest '{manifest_path}': {item!r}"
                )
        return paths

    if suffix == ".txt":
        with manifest_path.open("r", encoding="utf-8") as handle:
            return [
                line.strip()
                for line in handle
                if line.strip() and not line.strip().startswith("#")
            ]

    raise ValueError(
        f"Unsupported manifest format '{suffix}'. Expected .csv, .json, or .txt."
    )
