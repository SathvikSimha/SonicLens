"""Configurable LAION-CLAP model wrapper with lazy loading and DI support.

Importing this module does NOT import ``torch`` or ``laion_clap``. Those
heavyweight dependencies are only imported when :meth:`CLAPModelWrapper.load`
is invoked without an injected mock/custom backend.
"""

from __future__ import annotations

import contextlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager, Protocol, Sequence

import numpy as np

LOGGER = logging.getLogger("sonic_lens.clap.model")

DEFAULT_CHECKPOINT = "630k-audioset-best.pt"
DEFAULT_LOCAL_CHECKPOINT_PATH = Path("models/clap/630k-audioset-best.pt")
_UNSET_CHECKPOINT_PATH: Any = object()

CHECKPOINT_REGISTRY: dict[str, dict[str, Any]] = {
    "630k-audioset-best.pt": {
        "enable_fusion": False,
        "amodel": "HTSAT-tiny",
        "sample_rate": 48000,
        "duration_policy": "< 10 s (non-fusion)",
        "domain": "LAION-Audio-630k + AudioSet",
        "recommended": True,
        "notes": "Verified local checkpoint (models/clap/630k-audioset-best.pt) using HTSAT-tiny with fusion disabled.",
    },
    "630k-audioset-fusion-best.pt": {
        "enable_fusion": True,
        "amodel": "HTSAT-tiny",
        "sample_rate": 48000,
        "duration_policy": "Variable-length via feature fusion",
        "domain": "LAION-Audio-630k + AudioSet",
        "recommended": False,
        "notes": "Fusion-enabled variant for variable-length clips; not downloaded locally.",
    },
    "630k-fusion-best.pt": {
        "enable_fusion": True,
        "amodel": "HTSAT-tiny",
        "sample_rate": 48000,
        "duration_policy": "Variable-length via feature fusion",
        "domain": "LAION-Audio-630k",
        "recommended": False,
        "notes": "Trained on LAION-Audio-630k without AudioSet.",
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
        "notes": "Larger HTSAT-base backbone; higher compute/memory footprint.",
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


def resolve_device(
    requested_device: str | None = "auto",
    allow_cpu_fallback: bool = True,
) -> str:
    """Resolve execution device (CUDA with optional CPU fallback).

    Args:
        requested_device: ``"auto"`` (or ``None``), ``"cpu"``, ``"cuda"``, or ``"cuda:<idx>"``.
        allow_cpu_fallback: If True, fall back to ``"cpu"`` when CUDA is unavailable.

    Returns:
        Resolved device string (e.g., ``"cuda:0"`` or ``"cpu"``).
    """
    req = (requested_device or "auto").strip().lower()
    if req == "cpu":
        return "cpu"

    if req != "auto" and not (req == "cuda" or req.startswith("cuda:")):
        raise ValueError(
            f"Unsupported device '{requested_device}'. Expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'."
        )

    cuda_available = False
    device_count = 0
    try:
        import torch  # type: ignore[import-not-found]

        cuda_available = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count()) if cuda_available else 0
    except ImportError:
        cuda_available = False
        device_count = 0

    if req == "auto":
        return "cuda:0" if (cuda_available and device_count > 0) else "cpu"

    requested_idx = 0
    if req.startswith("cuda:"):
        idx_part = req.split(":", 1)[1]
        if not idx_part.isdigit():
            raise ValueError(
                f"Invalid CUDA device index in '{requested_device}'. Expected 'cuda:<non-negative-int>'."
            )
        requested_idx = int(idx_part)

    if cuda_available and requested_idx < device_count:
        return f"cuda:{requested_idx}"

    if allow_cpu_fallback:
        if cuda_available and requested_idx >= device_count:
            LOGGER.warning(
                "CUDA device '%s' out of range (device_count=%d); falling back to CPU.",
                requested_device,
                device_count,
            )
        else:
            LOGGER.warning(
                "CUDA requested ('%s') but unavailable; falling back to CPU.",
                requested_device,
            )
        return "cpu"

    if cuda_available and requested_idx >= device_count:
        raise RuntimeError(
            f"CUDA device '{requested_device}' is out of range (available CUDA devices: {device_count})."
        )
    raise RuntimeError(f"CUDA device '{requested_device}' requested but CUDA is not available.")


def get_gpu_memory_info(device: str = "cuda:0") -> dict[str, float] | None:
    """Return CUDA memory usage in MB if CUDA is active, else None."""
    if not device.startswith("cuda"):
        return None
    try:
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return None
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(device) / (1024 * 1024), 2),
            "reserved_mb": round(torch.cuda.memory_reserved(device) / (1024 * 1024), 2),
            "max_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2),
        }
    except Exception:
        return None


def _inference_context() -> ContextManager[Any]:
    """Return ``torch.inference_mode()`` when PyTorch is available, else a no-op."""
    try:
        import torch  # type: ignore[import-not-found]

        return torch.inference_mode()
    except ImportError:
        return contextlib.nullcontext()


@dataclass(frozen=True)
class CLAPConfig:
    """Configuration for instantiating and loading a LAION-CLAP model."""

    checkpoint_name: str = DEFAULT_CHECKPOINT
    checkpoint_path: str | Path | None = _UNSET_CHECKPOINT_PATH
    enable_fusion: bool = False
    amodel: str = "HTSAT-tiny"
    device: str = "auto"
    allow_cpu_fallback: bool = True
    sample_rate: int = 48000
    normalize_embeddings: bool = True
    offline: bool = True

    def __post_init__(self) -> None:
        if self.checkpoint_path is _UNSET_CHECKPOINT_PATH:
            default_path = (
                DEFAULT_LOCAL_CHECKPOINT_PATH
                if self.checkpoint_name == DEFAULT_CHECKPOINT
                else None
            )
            object.__setattr__(self, "checkpoint_path", default_path)

    @classmethod
    def from_checkpoint_preset(
        cls,
        checkpoint_name: str = DEFAULT_CHECKPOINT,
        checkpoint_path: str | Path | None = _UNSET_CHECKPOINT_PATH,
        device: str = "auto",
        allow_cpu_fallback: bool = True,
        normalize_embeddings: bool = True,
        offline: bool = True,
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
            allow_cpu_fallback=allow_cpu_fallback,
            sample_rate=int(preset["sample_rate"]),
            normalize_embeddings=normalize_embeddings,
            offline=offline,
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
        self._resolved_device: str = self._resolve_initial_device(backend)

    def _resolve_initial_device(self, backend: CLAPBackend | None) -> str:
        """Determine device string for an injected backend or pending config."""
        if backend is not None:
            backend_dev = getattr(backend, "device", None)
            if backend_dev is not None and str(backend_dev).strip():
                return str(backend_dev).strip()
            if self.config.device != "auto":
                return self.config.device
            return "unknown"
        return self.config.device if self.config.device != "auto" else "unknown"

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying CLAP backend is initialized and ready."""
        return self._loaded and self._backend is not None

    @property
    def resolved_device(self) -> str:
        """Actual resolved device string (e.g., ``'cuda:0'`` or ``'cpu'``)."""
        return self._resolved_device

    def load(self) -> CLAPBackend:
        """Initialize the CLAP backend and load checkpoint weights lazily."""
        if self.is_loaded and self._backend is not None:
            return self._backend

        ckpt_arg: str | None = None
        if self.config.checkpoint_path is not None:
            ckpt_path = Path(self.config.checkpoint_path)
            if self._backend is None and self._module_factory is None and not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"CLAP checkpoint file not found: {ckpt_path}"
                )
            ckpt_arg = str(ckpt_path)

        if self._backend is None:
            self._resolved_device = resolve_device(
                self.config.device,
                allow_cpu_fallback=self.config.allow_cpu_fallback,
            )
            factory = self._module_factory or self._default_module_factory
            if self._module_factory is not None:
                self._backend = factory(
                    enable_fusion=self.config.enable_fusion,
                    amodel=self.config.amodel,
                    device=self._resolved_device,
                )
            else:
                self._backend = factory(
                    enable_fusion=self.config.enable_fusion,
                    amodel=self.config.amodel,
                    device=self._resolved_device,
                    offline=self.config.offline,
                )

        if ckpt_arg is not None:
            self._backend.load_ckpt(ckpt=ckpt_arg)
        else:
            self._backend.load_ckpt()

        if hasattr(self._backend, "eval"):
            self._backend.eval()

        self._loaded = True
        LOGGER.info(
            "Loaded CLAP model (amodel=%s, fusion=%s, device=%s, ckpt=%s)",
            self.config.amodel,
            self.config.enable_fusion,
            self._resolved_device,
            ckpt_arg or "default",
        )
        return self._backend

    @staticmethod
    def _default_module_factory(
        enable_fusion: bool,
        amodel: str,
        device: str,
        offline: bool = True,
    ) -> CLAPBackend:
        """Import ``laion_clap`` lazily and construct ``CLAP_Module``."""
        if offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        try:
            import laion_clap  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "laion_clap (and PyTorch) are required for real CLAP inference. "
                "Activate .venv-clap or pass a mocked backend to CLAPModelWrapper."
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

        with _inference_context():
            embeddings = backend.get_audio_embedding_from_data(x=batch, use_tensor=False)
        return np.asarray(embeddings, dtype=np.float32)

    def encode_audio_files(self, file_paths: Sequence[str | Path]) -> np.ndarray:
        """Compute raw audio embeddings directly from audio file paths."""
        backend = self.load()
        paths = [str(p) for p in file_paths]
        if not paths:
            raise ValueError("file_paths cannot be empty.")
        with _inference_context():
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
        with _inference_context():
            embeddings = backend.get_text_embedding(text_list, use_tensor=False)
        return np.asarray(embeddings, dtype=np.float32)
