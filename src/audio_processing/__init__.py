"""SonicLens Audio Processing Package (Phase 2 Pipeline)."""

from src.audio_processing.loader import AudioData, AudioMetadata, inspect_audio_metadata, load_audio
from src.audio_processing.pipeline import (
    AudioProcessingPipeline,
    BatchItemError,
    BatchProcessResult,
    PipelineConfig,
    ProcessedAudioResult,
    SegmentFeatures,
)
from src.audio_processing.segmentation import AudioSegment, segment_audio
from src.audio_processing.transforms import (
    ResampledAudio,
    create_mono_derivative,
    extract_log_mel_spectrogram,
    extract_multichannel_log_mel,
    extract_multichannel_stft,
    extract_stft,
    resample_audio,
)

__all__ = [
    "AudioData",
    "AudioMetadata",
    "AudioProcessingPipeline",
    "AudioSegment",
    "BatchItemError",
    "BatchProcessResult",
    "PipelineConfig",
    "ProcessedAudioResult",
    "ResampledAudio",
    "SegmentFeatures",
    "create_mono_derivative",
    "extract_log_mel_spectrogram",
    "extract_multichannel_log_mel",
    "extract_multichannel_stft",
    "extract_stft",
    "inspect_audio_metadata",
    "load_audio",
    "resample_audio",
    "segment_audio",
]
