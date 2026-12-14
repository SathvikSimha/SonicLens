"""SonicLens Audio Processing Package (Phase 2 Pipeline)."""

from src.audio_processing.foa_features import (
    FOA_CHANNEL_ORDER,
    OUTPUT_CHANNEL_NAMES,
    FOAConfig,
    compute_foa_intensity_vectors,
    compute_foa_log_mel,
    compute_foa_stft,
    extract_foa_features,
    validate_foa_audio,
)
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
    "FOA_CHANNEL_ORDER",
    "FOAConfig",
    "OUTPUT_CHANNEL_NAMES",
    "PipelineConfig",
    "ProcessedAudioResult",
    "ResampledAudio",
    "SegmentFeatures",
    "compute_foa_intensity_vectors",
    "compute_foa_log_mel",
    "compute_foa_stft",
    "create_mono_derivative",
    "extract_foa_features",
    "extract_log_mel_spectrogram",
    "extract_multichannel_log_mel",
    "extract_multichannel_stft",
    "extract_stft",
    "inspect_audio_metadata",
    "load_audio",
    "resample_audio",
    "segment_audio",
    "validate_foa_audio",
]
