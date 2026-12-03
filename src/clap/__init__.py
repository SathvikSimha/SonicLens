"""SonicLens CLAP (Contrastive Language-Audio Pretraining) module.

Provides configurable LAION-CLAP wrapping (lazy-loaded), mono 48 kHz audio/text
encoding helpers, curated disaster-audio prompts, cosine-similarity ranking,
and FSD50K pilot evaluation utilities.
"""

from src.clap.encoder import CLAPEncoder
from src.clap.inference import (
    CLAPInferenceResult,
    CLAPPredictor,
    compute_cosine_similarities,
    evaluate_pilot_manifest,
    rank_prompts_and_categories,
)
from src.clap.model import (
    CHECKPOINT_REGISTRY,
    DEFAULT_CHECKPOINT,
    CLAPBackend,
    CLAPConfig,
    CLAPModelWrapper,
)
from src.clap.prompts import (
    DISASTER_CATEGORIES,
    DISASTER_PROMPTS,
    NON_DISASTER_CATEGORY,
    NON_DISASTER_PROMPTS,
    PromptEntry,
    flatten_prompts,
    get_category_prompts,
    get_prompt_entries,
)
from src.clap.utils import (
    cosine_similarity_matrix,
    l2_normalize,
    load_mono_audio,
    validate_mono_audio,
)

__all__ = [
    "CHECKPOINT_REGISTRY",
    "CLAPBackend",
    "CLAPConfig",
    "CLAPEncoder",
    "CLAPInferenceResult",
    "CLAPModelWrapper",
    "CLAPPredictor",
    "DEFAULT_CHECKPOINT",
    "DISASTER_CATEGORIES",
    "DISASTER_PROMPTS",
    "NON_DISASTER_CATEGORY",
    "NON_DISASTER_PROMPTS",
    "PromptEntry",
    "compute_cosine_similarities",
    "cosine_similarity_matrix",
    "evaluate_pilot_manifest",
    "flatten_prompts",
    "get_category_prompts",
    "get_prompt_entries",
    "l2_normalize",
    "load_mono_audio",
    "rank_prompts_and_categories",
    "validate_mono_audio",
]
