"""PyTorch Dataset and DataLoader factory for SonicLens STARSS23 SELD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.seld.dataset_loader import AnnotationRecord, FRAME_DURATION_SEC
from src.seld.targets import build_multi_accdoa_target
from src.seld.utils import FeatureStandardizer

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
        recordings: Sequence[PrealignedSELDRecording],
        chunk_label_frames: int = 50,
        stride_label_frames: int = 25,
        pad_last: bool = True,
        num_classes: int = 13,
        max_polyphony: int = 3,
        standardizer: FeatureStandardizer | None = None,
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

        self.index: list[ChunkIndexEntry] = []
        self._records_by_rec_frame: list[dict[int, list[AnnotationRecord]]] = []

        for s_idx, rec in enumerate(self.recordings):
            t_feat = int(rec.features_time_major.shape[0])
            total_label_frames = t_feat // FRAMES_PER_ANNOTATION

            by_frame: dict[int, list[AnnotationRecord]] = {}
            for ann in rec.valid_annotations:
                if 0 <= ann.frame < total_label_frames:
                    by_frame.setdefault(ann.frame, []).append(ann)
            self._records_by_rec_frame.append(by_frame)

            start = 0
            chunk_idx = 0
            while start < total_label_frames:
                end = min(start + self.chunk_label_frames, total_label_frames)
                valid_len = end - start
                is_incomplete = valid_len < self.chunk_label_frames

                if is_incomplete and not self.pad_last:
                    break

                self.index.append(
                    ChunkIndexEntry(
                        sample_idx=s_idx,
                        recording_id=rec.recording_id,
                        partition=rec.partition,
                        chunk_index=chunk_idx,
                        start_label_frame=start,
                        end_label_frame=end,
                        valid_label_frames=valid_len,
                        is_padded=is_incomplete and self.pad_last,
                    )
                )
                chunk_idx += 1
                if end == total_label_frames:
                    break
                start += self.stride_label_frames

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self.index[idx]
        rec = self.recordings[entry.sample_idx]
        by_frame = self._records_by_rec_frame[entry.sample_idx]

        feat_start = entry.start_label_frame * FRAMES_PER_ANNOTATION
        feat_end = entry.end_label_frame * FRAMES_PER_ANNOTATION
        feat_slice = rec.features_time_major[feat_start:feat_end]  # (T_slice, 7, 64)

        # Transpose to model layout (7, T_slice, 64)
        feat_cft = np.transpose(feat_slice, (1, 0, 2)).astype(np.float32)
        if self.standardizer is not None:
            feat_cft = self.standardizer.transform(feat_cft, time_major=False)

        if feat_cft.shape[1] < self.chunk_feat_frames:
            pad_width = self.chunk_feat_frames - feat_cft.shape[1]
            feat_cft = np.pad(feat_cft, ((0, 0), (0, pad_width), (0, 0)), mode="constant")

        # Rebase chunk annotations to 0..valid_label_frames-1
        chunk_records: list[AnnotationRecord] = []
        for f_abs in range(entry.start_label_frame, entry.end_label_frame):
            for ann in by_frame.get(f_abs, ()):
                chunk_records.append(
                    AnnotationRecord(
                        frame=ann.frame - entry.start_label_frame,
                        class_index=ann.class_index,
                        class_name=ann.class_name,
                        source_index=ann.source_index,
                        azimuth_deg=ann.azimuth_deg,
                        elevation_deg=ann.elevation_deg,
                        distance_cm=ann.distance_cm,
                    )
                )

        target_np = build_multi_accdoa_target(
            records=chunk_records,
            num_label_frames=self.chunk_label_frames,
            num_classes=self.num_classes,
            max_polyphony=self.max_polyphony,
        )

        frame_mask = torch.zeros(self.chunk_label_frames, dtype=torch.bool)
        frame_mask[: entry.valid_label_frames] = True

        return {
            "features": torch.from_numpy(np.ascontiguousarray(feat_cft)),
            "target": torch.from_numpy(target_np),
            "frame_mask": frame_mask,
            "meta": {
                "recording_id": entry.recording_id,
                "partition": entry.partition,
                "chunk_index": entry.chunk_index,
                "start_label_frame": entry.start_label_frame,
                "end_label_frame": entry.end_label_frame,
                "valid_label_frames": entry.valid_label_frames,
                "is_padded": entry.is_padded,
                "start_time_sec": round(entry.start_label_frame * FRAME_DURATION_SEC, 3),
                "end_time_sec": round(entry.end_label_frame * FRAME_DURATION_SEC, 3),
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
