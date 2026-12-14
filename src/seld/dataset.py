"""PyTorch Dataset and DataLoader factory for SonicLens STARSS23 SELD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.seld.dataset_loader import AnnotationRecord
from src.seld.targets import build_multi_accdoa_target
from src.seld.utils import FeatureStandardizer

if TYPE_CHECKING:
    from src.integration.starss23_chunking import STARSS23Chunk

FRAMES_PER_ANNOTATION: int = 5


@dataclass(frozen=True)
class ChunkIndexEntry:
    """Index pointer to a single temporal chunk within a recording."""

    sample_idx: int
    recording_id: str
    partition: str
    chunk_index: int
    start_label_frame: int
    end_label_frame: int
    valid_label_frames: int
    is_padded: bool


@dataclass(frozen=True)
class PrealignedSELDRecording:
    """Lightweight container for one aligned STARSS23 recording."""

    recording_id: str
    partition: str
    features_time_major: np.ndarray  # (T_feat, 7, 64)
    valid_annotations: Sequence[AnnotationRecord]


class STARSS23ChunkDataset(Dataset):
    """PyTorch Dataset yielding `(7, T_feat, 64)` chunks and `(T_label, 3, 3, 13)` targets."""

    def __init__(
        self,
        recordings: Sequence[PrealignedSELDRecording] = (),
        chunk_label_frames: int = 50,
        stride_label_frames: int = 25,
        pad_last: bool = True,
        num_classes: int = 13,
        max_polyphony: int = 3,
        standardizer: FeatureStandardizer | None = None,
        chunks: Sequence[STARSS23Chunk] | None = None,
    ) -> None:
        if chunk_label_frames <= 0:
            raise ValueError(f"chunk_label_frames must be > 0 (got {chunk_label_frames}).")
        if stride_label_frames <= 0:
            raise ValueError(f"stride_label_frames must be > 0 (got {stride_label_frames}).")

        self.recordings = list(recordings)
        self.chunk_label_frames = int(chunk_label_frames)
        self.stride_label_frames = int(stride_label_frames)
        self.pad_last = bool(pad_last)
        self.num_classes = int(num_classes)
        self.max_polyphony = int(max_polyphony)
        self.standardizer = standardizer
        self.chunk_feat_frames = self.chunk_label_frames * FRAMES_PER_ANNOTATION

        if chunks is not None:
            self.chunks: list[STARSS23Chunk] = list(chunks)
        else:
            from src.integration.starss23_alignment import AlignedSTARSS23Sample
            from src.integration.starss23_chunking import chunk_aligned_sample

            self.chunks = []
            for rec in self.recordings:
                t_feat = int(rec.features_time_major.shape[0])
                total_label_frames = t_feat // FRAMES_PER_ANNOTATION
                valid_anns = [
                    ann for ann in rec.valid_annotations if 0 <= ann.frame < total_label_frames
                ]
                aligned = AlignedSTARSS23Sample(
                    recording_id=rec.recording_id,
                    partition=rec.partition,
                    audio_path="",
                    annotation_path="",
                    sample_rate=24000,
                    num_samples=t_feat * 480,
                    duration_sec=total_label_frames * 0.1,
                    features=rec.features_time_major,
                    valid_annotations=valid_anns,
                    feature_frame_count=t_feat,
                    valid_annotation_frame_count=total_label_frames,
                )
                self.chunks.extend(
                    chunk_aligned_sample(
                        aligned,
                        chunk_label_frames=self.chunk_label_frames,
                        stride_label_frames=self.stride_label_frames,
                        pad_last=self.pad_last,
                    )
                )

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[STARSS23Chunk],
        chunk_label_frames: int = 50,
        stride_label_frames: int = 25,
        pad_last: bool = True,
        num_classes: int = 13,
        max_polyphony: int = 3,
        standardizer: FeatureStandardizer | None = None,
    ) -> "STARSS23ChunkDataset":
        """Construct a dataset directly from precomputed :class:`STARSS23Chunk` items."""
        return cls(
            recordings=(),
            chunk_label_frames=chunk_label_frames,
            stride_label_frames=stride_label_frames,
            pad_last=pad_last,
            num_classes=num_classes,
            max_polyphony=max_polyphony,
            standardizer=standardizer,
            chunks=chunks,
        )

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        chunk = self.chunks[idx]

        # Standardize only valid (unpadded) frames so padded tails remain exact 0.0.
        feat_valid_tcf = chunk.features[: chunk.valid_feature_frames]
        feat_cft = np.transpose(feat_valid_tcf, (1, 0, 2)).astype(np.float32)
        if self.standardizer is not None:
            feat_cft = self.standardizer.transform(feat_cft, time_major=False)

        if feat_cft.shape[1] < self.chunk_feat_frames:
            pad_width = self.chunk_feat_frames - feat_cft.shape[1]
            feat_cft = np.pad(feat_cft, ((0, 0), (0, pad_width), (0, 0)), mode="constant")

        target_np = build_multi_accdoa_target(
            records=chunk.annotations,
            num_label_frames=self.chunk_label_frames,
            num_classes=self.num_classes,
            max_polyphony=self.max_polyphony,
        )

        frame_mask = torch.zeros(self.chunk_label_frames, dtype=torch.bool)
        frame_mask[: chunk.valid_label_frames] = True

        return {
            "features": torch.from_numpy(np.ascontiguousarray(feat_cft)),
            "target": torch.from_numpy(target_np),
            "frame_mask": frame_mask,
            "meta": {
                "recording_id": chunk.recording_id,
                "partition": chunk.partition,
                "chunk_index": chunk.chunk_index,
                "start_label_frame": chunk.start_label_frame,
                "end_label_frame": chunk.end_label_frame,
                "valid_label_frames": chunk.valid_label_frames,
                "is_padded": chunk.is_padded,
                "start_time_sec": chunk.start_time_sec,
                "end_time_sec": chunk.end_time_sec,
            },
        }


def create_seld_dataloader(
    dataset: STARSS23ChunkDataset,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Create a PyTorch DataLoader for ``STARSS23ChunkDataset``."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
