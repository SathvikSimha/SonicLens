"""Configurable LAION-CLAP model wrapper with lazy loading and DI support.

Importing this module does NOT import ``torch`` or ``laion_clap``. Those
heavyweight dependencies are only imported when :meth:`CLAPModelWrapper.load`
is invoked without an injected mock/custom backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

DEFAULT_CHECKPOINT = "630k-audioset-fusion-best.pt"

CHECKPOINT_REGISTRY: dict[str, dict[str, Any]] = {
    "630k-audioset-fusion-best.pt": {
        "enable_fusion": True,
        "amodel": "HTSAT-tiny",
        "sample_rate": 48000,
        "duration_policy": "Variable-length via feature fusion",
        "domain": "LAION-Audio-630k + AudioSet",
        "recommended": True,
        "notes": "Recommended default for SonicLens; supports variable-length clips and broad environmental/emergency sounds.",
    },
    "630k-audioset-best.pt": {
        "enable_fusion": False,
        "amodel": "HTSAT-tiny",
        "sample_rate": 48000,
        "duration_policy": "< 10 s (non-fusion)",
        "domain": "LAION-Audio-630k + AudioSet",
        "recommended": False,
        "notes": "Strong fixed-window baseline when all segments are pre-chunked under 10 seconds.",
    },
    "630k-fusion-best.pt": {
        "enable_fusion": True,
        "amodel": "HTSAT-tiny",
        "sample_rate": 48000,
        "duration_policy": "Variable-length via feature fusion",
        "domain": "LAION-Audio-630k",
        "recommended": False,
        "notes": "Trained on LAION-Audio-630k without AudioSet; less general emergency/environmental coverage than audioset variant.",
    },
    "630k-best.pt": {
        "enable_fusion": False,
        "amodel": "HTSAT-tiny",
        "sample_rate": 48000,
        "duration_policy": "< 10 s (non-fusion)",
        "domain": "LAION-Audio-630k",
        "recommended": False,
        "notes": "Non-fusion LAION-Audio-630k baseline.",
    },
    "music_speech_audioset_epoch_15_esc_89.98.pt": {
        "enable_fusion": False,
        "amodel": "HTSAT-base",
        "sample_rate": 48000,
        "duration_policy": "Verify against checkpoint release notes",
        "domain": "Music + Speech + AudioSet + LAION-Audio-630k",
        "recommended": False,
        "notes": "Larger HTSAT-base backbone; higher compute/memory footprint and music/speech focus.",
    },
}


class CLAPBackend(Protocol):
    """Duck-typed interface matching ``laion_clap.CLAP_Module``."""

    def load_ckpt(self, ckpt: str | None = None, **kwargs: Any) -> Any: ...

    def get_audio_embedding_from_data(
        self, x: Any, use_tensor: bool = False
    ) -> np.ndarray: ...

    def get_audio_embedding_from_filelist(
        self, x: list[str], use_tensor: bool = False
    ) -> np.ndarray: ...

    def get_text_embedding(
        self, x: list[str], use_tensor: bool = False
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class CLAPConfig:
    """Configuration for instantiating and loading a LAION-CLAP model."""

    checkpoint_name: str = DEFAULT_CHECKPOINT
    checkpoint_path: str | Path | None = None
    enable_fusion: bool = True
    amodel: str = "HTSAT-tiny"
    device: str = "cpu"
    sample_rate: int = 48000
    normalize_embeddings: bool = True

    @classmethod
    def from_checkpoint_preset(
        cls,
        checkpoint_name: str = DEFAULT_CHECKPOINT,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        normalize_embeddings: bool = True,
    ) -> "CLAPConfig":
        """Create a :class:`CLAPConfig` from :data:`CHECKPOINT_REGISTRY`."""
        if checkpoint_name not in CHECKPOINT_REGISTRY:
            raise ValueError(
                f"Unknown checkpoint '{checkpoint_name}'. "
                f"Available presets: {sorted(CHECKPOINT_REGISTRY)}"
            )
        preset = CHECKPOINT_REGISTRY[checkpoint_name]
        return cls(
            checkpoint_name=checkpoint_name,
            checkpoint_path=checkpoint_path,
            enable_fusion=bool(preset["enable_fusion"]),
            amodel=str(preset["amodel"]),
            device=device,
            sample_rate=int(preset["sample_rate"]),
            normalize_embeddings=normalize_embeddings,
        )


class CLAPModelWrapper:
    """Lazy wrapper around ``laion_clap.CLAP_Module`` with DI support."""

    def __init__(
        self,
        config: CLAPConfig | None = None,
        backend: CLAPBackend | None = None,
        module_factory: Callable[..., CLAPBackend] | None = None,
    ) -> None:
        self.config = config or CLAPConfig()
        self._backend: CLAPBackend | None = backend
        self._module_factory = module_factory
        self._loaded: bool = backend is not None

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying CLAP backend is initialized and ready."""
        return self._loaded and self._backend is not None

    def load(self) -> CLAPBackend:
        """Initialize the CLAP backend and load checkpoint weights lazily."""
        if self.is_loaded and self._backend is not None:
            return self._backend

        if self._backend is None:
            factory = self._module_factory or self._default_module_factory
            self._backend = factory(
                enable_fusion=self.config.enable_fusion,
                amodel=self.config.amodel,
                device=self.config.device,
            )

        ckpt_arg = (
            str(self.config.checkpoint_path)
            if self.config.checkpoint_path is not None
            else None
        )
        if ckpt_arg is not None:
            self._backend.load_ckpt(ckpt=ckpt_arg)
        else:
            self._backend.load_ckpt()

        self._loaded = True
        return self._backend

    @staticmethod
    def _default_module_factory(
        enable_fusion: bool,
        amodel: str,
        device: str,
    ) -> CLAPBackend:
        """Import ``laion_clap`` lazily and construct ``CLAP_Module``."""
        try:
            import laion_clap  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "laion_clap (and PyTorch) are required for real CLAP inference. "
                "Install them in the target inference environment or pass a mocked "
                "backend to CLAPModelWrapper for unit testing."
            ) from exc

        return laion_clap.CLAP_Module(
            enable_fusion=enable_fusion,
            amodel=amodel,
            device=device,
        )

    def encode_audio_array(
        self,
        waveforms: np.ndarray | Sequence[np.ndarray],
    ) -> np.ndarray:
        """Compute raw audio embeddings for 1D or batched 2D mono waveforms."""
        backend = self.load()
        if isinstance(waveforms, np.ndarray) and waveforms.ndim == 1:
            batch = waveforms[np.newaxis, :]
        else:
            batch = np.asarray(waveforms, dtype=np.float32)
            if batch.ndim == 1:
                batch = batch[np.newaxis, :]

        embeddings = backend.get_audio_embedding_from_data(x=batch, use_tensor=False)
        return np.asarray(embeddings, dtype=np.float32)

    def encode_audio_files(self, file_paths: Sequence[str | Path]) -> np.ndarray:
        """Compute raw audio embeddings directly from audio file paths."""
        backend = self.load()
        paths = [str(p) for p in file_paths]
        if not paths:
            raise ValueError("file_paths cannot be empty.")
        embeddings = backend.get_audio_embedding_from_filelist(
            x=paths, use_tensor=False
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Compute raw text embeddings for a sequence of prompt strings."""
        backend = self.load()
        text_list = list(texts)
        if not text_list:
            raise ValueError("texts cannot be empty.")
        embeddings = backend.get_text_embedding(text_list, use_tensor=False)
        return np.asarray(embeddings, dtype=np.float32)
