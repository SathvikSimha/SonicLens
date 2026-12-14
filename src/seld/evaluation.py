"""SELD chunk stitching, DCASE CSV export, and location-dependent evaluation metrics."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.seld.dataset_loader import AnnotationRecord
from src.seld.targets import decode_multi_accdoa_target


def stitch_chunk_predictions(
    chunk_items: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    """Reconstruct recording-level ``(T_total, 3, 3, 13)`` tensors from chunk predictions.

    Each item must provide:
        - ``recording_id``: str
        - ``predictions``: array of shape ``(T_chunk_label, max_polyphony, 3, num_classes)``
        - ``start_label_frame``: int
        - ``valid_label_frames``: int
    Overlapping frames (if any) are averaged.
    """
    max_frame_by_rec: dict[str, int] = {}
    shape_tail: tuple[int, int, int] | None = None

    for item in chunk_items:
        rec_id = str(item["recording_id"])
        pred = np.asarray(item["predictions"], dtype=np.float32)
        if pred.ndim != 4:
            raise ValueError(f"Expected 4D prediction tensor, got shape {pred.shape}.")
        if shape_tail is None:
            shape_tail = pred.shape[1:]
        start = int(item["start_label_frame"])
        valid = int(item["valid_label_frames"])
        max_frame_by_rec[rec_id] = max(max_frame_by_rec.get(rec_id, 0), start + valid)

    if shape_tail is None:
        return {}

    sums: dict[str, np.ndarray] = {
        rec_id: np.zeros((t_len, *shape_tail), dtype=np.float32)
        for rec_id, t_len in max_frame_by_rec.items()
    }
    counts: dict[str, np.ndarray] = {
        rec_id: np.zeros((t_len, 1, 1, 1), dtype=np.float32)
        for rec_id, t_len in max_frame_by_rec.items()
    }

    for item in chunk_items:
        rec_id = str(item["recording_id"])
        pred = np.asarray(item["predictions"], dtype=np.float32)
        start = int(item["start_label_frame"])
        valid = int(item["valid_label_frames"])
        if valid <= 0:
            continue
        sums[rec_id][start : start + valid] += pred[:valid]
        counts[rec_id][start : start + valid] += 1.0

    return {
        rec_id: sums[rec_id] / np.maximum(counts[rec_id], 1.0)
        for rec_id in sorted(sums)
    }


def write_dcase_prediction_csv(
    events: Sequence[Mapping[str, Any]],
    output_csv: str | Path,
) -> Path:
    """Write decoded events in DCASE submission CSV format:
    ``[frame_number], [active_class_index], [azimuth], [elevation]``.
    """
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for ev in events:
            writer.writerow(
                [
                    int(ev["frame"]),
                    int(ev["class_index"]),
                    int(ev["azimuth_deg"]),
                    int(ev["elevation_deg"]),
                ]
            )
    return out


def angular_distance_deg(az1_deg: float, el1_deg: float, az2_deg: float, el2_deg: float) -> float:
    """Compute 3D great-circle angular distance (degrees) between two DOAs."""
    az1, el1 = math.radians(az1_deg), math.radians(el1_deg)
    az2, el2 = math.radians(az2_deg), math.radians(el2_deg)
    x1, y1, z1 = math.cos(el1) * math.cos(az1), math.cos(el1) * math.sin(az1), math.sin(el1)
    x2, y2, z2 = math.cos(el2) * math.cos(az2), math.cos(el2) * math.sin(az2), math.sin(el2)
    dot = max(-1.0, min(1.0, x1 * x2 + y1 * y2 + z1 * z2))
    return math.degrees(math.acos(dot))


def _greedy_match_frame(
    pred_list: list[tuple[int, int]],
    gt_list: list[tuple[int, int]],
    doa_threshold_deg: float,
) -> tuple[int, int, int, list[float]]:
    """Greedy bipartite matching by angular distance for one (frame, class)."""
    if not pred_list and not gt_list:
        return 0, 0, 0, []
    if not pred_list:
        return 0, 0, len(gt_list), []
    if not gt_list:
        return 0, len(pred_list), 0, []

    pairs: list[tuple[float, int, int]] = []
    for p_i, (paz, pel) in enumerate(pred_list):
        for g_i, (gaz, gel) in enumerate(gt_list):
            dist = angular_distance_deg(paz, pel, gaz, gel)
            pairs.append((dist, p_i, g_i))
    pairs.sort(key=lambda t: t[0])

    matched_p: set[int] = set()
    matched_g: set[int] = set()
    all_doa_errors: list[float] = []
    tp_loc = 0

    for dist, p_i, g_i in pairs:
        if p_i in matched_p or g_i in matched_g:
            continue
        matched_p.add(p_i)
        matched_g.add(g_i)
        all_doa_errors.append(dist)
        if dist <= doa_threshold_deg:
            tp_loc += 1

    fp = len(pred_list) - tp_loc
    fn = len(gt_list) - tp_loc
    return tp_loc, fp, fn, all_doa_errors


def evaluate_seld_predictions(
    predictions_by_rec: Mapping[str, np.ndarray],
    ground_truth_by_rec: Mapping[str, Sequence[AnnotationRecord]],
    activity_threshold: float = 0.5,
    doa_threshold_deg: float = 20.0,
) -> dict[str, float]:
    """Compute DCASE 2023 location-dependent SELD metrics across recordings.

    Returns ``ER_20``, ``F_20``, ``LE_CD``, ``LR_CD``, and ``SELD_score``.
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0
    total_sed_tp = 0
    doa_errors: list[float] = []

    all_rec_ids = sorted(set(predictions_by_rec) | set(ground_truth_by_rec))
    for rec_id in all_rec_ids:
        pred_tensor = predictions_by_rec.get(rec_id)
        gt_records = ground_truth_by_rec.get(rec_id, [])

        pred_events = (
            decode_multi_accdoa_target(pred_tensor, activity_threshold=activity_threshold)
            if pred_tensor is not None
            else []
        )

        pred_by_fc: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for ev in pred_events:
            pred_by_fc.setdefault((int(ev["frame"]), int(ev["class_index"])), []).append(
                (int(ev["azimuth_deg"]), int(ev["elevation_deg"]))
            )

        gt_by_fc: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for rec in gt_records:
            gt_by_fc.setdefault((rec.frame, rec.class_index), []).append(
                (rec.azimuth_deg, rec.elevation_deg)
            )
            total_gt += 1

        for key in set(pred_by_fc) | set(gt_by_fc):
            p_list = pred_by_fc.get(key, [])
            g_list = gt_by_fc.get(key, [])
            tp_loc, fp, fn, errs = _greedy_match_frame(p_list, g_list, doa_threshold_deg)
            total_tp += tp_loc
            total_fp += fp
            total_fn += fn
            total_sed_tp += len(errs)
            doa_errors.extend(errs)

    er = (total_fp + total_fn) / total_gt if total_gt > 0 else 0.0
    denom_f = 2 * total_tp + total_fp + total_fn
    f1 = (2 * total_tp / denom_f) if denom_f > 0 else 1.0
    le = float(np.mean(doa_errors)) if doa_errors else 180.0
    lr = (total_sed_tp / total_gt) if total_gt > 0 else 1.0
    seld_score = (er + (1.0 - f1) + (le / 180.0) + (1.0 - lr)) / 4.0

    return {
        "ER_20": float(er),
        "F_20": float(f1),
        "LE_CD": float(le),
        "LR_CD": float(lr),
        "SELD_score": float(seld_score),
    }
