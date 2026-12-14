"""Zero-shot CLAP inference, category-level ranking, CSV export, and pilot evaluation."""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.clap.encoder import CLAPEncoder
from src.clap.prompts import PromptEntry, get_prompt_entries
from src.clap.utils import cosine_similarity_matrix


@dataclass(frozen=True)
class CLAPInferenceResult:
    """Structured zero-shot classification result for a single audio clip.

    Note:
        ``similarity_score`` is a cosine similarity in ``[-1, 1]`` relative to
        the supplied prompt set, NOT a calibrated posterior probability.
    """

    clip_id: str
    predicted_category: str
    matched_description: str
    similarity_score: float
    ranked_alternatives: list[dict[str, Any]]
    category_ranking: list[dict[str, Any]] = field(default_factory=list)
    inference_time_sec: float = 0.0
    device: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the canonical SonicLens Phase 2 output dictionary."""
        return {
            "clip_id": self.clip_id,
            "predicted_category": self.predicted_category,
            "matched_description": self.matched_description,
            "similarity_score": self.similarity_score,
            "ranked_alternatives": list(self.ranked_alternatives),
        }


def compute_cosine_similarities(
    audio_embedding: np.ndarray,
    text_embeddings: np.ndarray,
) -> np.ndarray:
    """Compute 1D cosine similarity vector ``(K,)`` for one audio embedding."""
    audio = np.asarray(audio_embedding, dtype=np.float32)
    if audio.ndim == 2 and audio.shape[0] == 1:
        audio = audio[0]
    if audio.ndim != 1:
        raise ValueError(
            f"Expected 1D audio embedding for single-clip inference, got {audio.shape}."
        )
    sims = cosine_similarity_matrix(audio, text_embeddings)
    return sims[0]


def rank_prompts_and_categories(
    similarities: Sequence[float] | np.ndarray,
    prompts: Sequence[PromptEntry],
    aggregation: str = "max",
    top_k_alternatives: int = 5,
) -> tuple[str, str, float, list[dict[str, Any]], list[dict[str, Any]]]:
    """Rank prompt descriptions and aggregate scores at the category level."""
    sims = np.asarray(similarities, dtype=np.float32)
    if sims.ndim != 1 or sims.shape[0] != len(prompts):
        raise ValueError(
            f"Length mismatch: similarities={sims.shape}, prompts={len(prompts)}."
        )
    if len(prompts) == 0:
        raise ValueError("prompts cannot be empty.")
    if aggregation not in {"max", "mean"}:
        raise ValueError(
            f"Unsupported category aggregation '{aggregation}'. Use 'max' or 'mean'."
        )
    if top_k_alternatives < 0:
        raise ValueError("top_k_alternatives must be >= 0.")

    sorted_indices = np.argsort(-sims, kind="stable")

    by_category: dict[str, list[tuple[int, float]]] = {}
    for idx in sorted_indices:
        idx_int = int(idx)
        entry = prompts[idx_int]
        by_category.setdefault(entry.category, []).append((idx_int, float(sims[idx_int])))

    category_ranking: list[dict[str, Any]] = []
    for category, items in by_category.items():
        scores = [s for _, s in items]
        best_idx, best_score = items[0]
        agg_score = best_score if aggregation == "max" else float(np.mean(scores))
        category_ranking.append(
            {
                "category": category,
                "score": agg_score,
                "max_similarity": best_score,
                "best_description": prompts[best_idx].description,
            }
        )

    category_ranking.sort(key=lambda item: item["score"], reverse=True)
    top_category_info = category_ranking[0]
    predicted_category = str(top_category_info["category"])

    if aggregation == "max":
        top_idx = int(sorted_indices[0])
        matched_description = prompts[top_idx].description
        similarity_score = float(sims[top_idx])
        alternative_indices = [int(i) for i in sorted_indices[1:]]
    else:
        matched_description = str(top_category_info["best_description"])
        similarity_score = float(top_category_info["score"])
        top_cat_best_idx = by_category[predicted_category][0][0]
        alternative_indices = [
            int(i) for i in sorted_indices if int(i) != top_cat_best_idx
        ]

    ranked_alternatives: list[dict[str, Any]] = []
    for rank_pos, idx_int in enumerate(alternative_indices[:top_k_alternatives], start=1):
        entry = prompts[idx_int]
        ranked_alternatives.append(
            {
                "rank": rank_pos,
                "category": entry.category,
                "description": entry.description,
                "similarity_score": float(sims[idx_int]),
            }
        )

    return (
        predicted_category,
        matched_description,
        similarity_score,
        ranked_alternatives,
        category_ranking,
    )


class CLAPPredictor:
    """End-to-end zero-shot CLAP predictor for SonicLens audio segments."""

    def __init__(
        self,
        encoder: CLAPEncoder | None = None,
        prompts: Sequence[PromptEntry] | None = None,
        include_non_disaster: bool = False,
        aggregation: str = "max",
        top_k_alternatives: int = 5,
        text_embeddings: np.ndarray | None = None,
    ) -> None:
        self.encoder = encoder or CLAPEncoder()
        self.prompts: list[PromptEntry] = (
            list(prompts)
            if prompts is not None
            else get_prompt_entries(include_non_disaster=include_non_disaster)
        )
        if not self.prompts:
            raise ValueError("CLAPPredictor requires at least one prompt.")
        self.aggregation = aggregation
        self.top_k_alternatives = top_k_alternatives
        self._text_embeddings: np.ndarray | None = (
            np.asarray(text_embeddings, dtype=np.float32)
            if text_embeddings is not None
            else None
        )

    def prepare_text_embeddings(self, force_recompute: bool = False) -> np.ndarray:
        """Compute and cache text embeddings for all configured prompts."""
        if self._text_embeddings is None or force_recompute:
            descriptions = [p.description for p in self.prompts]
            self._text_embeddings = self.encoder.encode_texts(descriptions)
        return self._text_embeddings

    def predict_from_embedding(
        self,
        clip_id: str,
        audio_embedding: np.ndarray,
        inference_time_sec: float = 0.0,
    ) -> CLAPInferenceResult:
        """Rank prompts and categories for a precomputed audio embedding."""
        text_embeddings = self.prepare_text_embeddings()
        sims = compute_cosine_similarities(audio_embedding, text_embeddings)
        (
            predicted_category,
            matched_description,
            similarity_score,
            ranked_alternatives,
            category_ranking,
        ) = rank_prompts_and_categories(
            similarities=sims,
            prompts=self.prompts,
            aggregation=self.aggregation,
            top_k_alternatives=self.top_k_alternatives,
        )
        return CLAPInferenceResult(
            clip_id=str(clip_id),
            predicted_category=predicted_category,
            matched_description=matched_description,
            similarity_score=similarity_score,
            ranked_alternatives=ranked_alternatives,
            category_ranking=category_ranking,
            inference_time_sec=inference_time_sec,
            device=self.encoder.model.resolved_device,
        )

    def predict_from_waveform(
        self,
        clip_id: str,
        waveform: np.ndarray,
        sample_rate: int = 48000,
    ) -> CLAPInferenceResult:
        """Encode a mono 48 kHz waveform and return structured inference output."""
        self.prepare_text_embeddings()
        t0 = time.perf_counter()
        audio_embedding = self.encoder.encode_audio(
            waveform=waveform,
            sample_rate=sample_rate,
        )
        elapsed = time.perf_counter() - t0
        return self.predict_from_embedding(
            clip_id=clip_id,
            audio_embedding=audio_embedding,
            inference_time_sec=round(elapsed, 6),
        )

    def predict_from_file(
        self,
        clip_id: str,
        audio_path: str | Path,
    ) -> CLAPInferenceResult:
        """Load an audio file as mono 48 kHz and return structured inference output."""
        self.prepare_text_embeddings()
        t0 = time.perf_counter()
        audio_embedding = self.encoder.encode_audio_file(audio_path)
        elapsed = time.perf_counter() - t0
        return self.predict_from_embedding(
            clip_id=clip_id,
            audio_embedding=audio_embedding,
            inference_time_sec=round(elapsed, 6),
        )


def _resolve_clip_audio_path(
    audio_dir: Path,
    clip_id: str,
    preferred_ext: str = ".wav",
) -> Path | None:
    """Resolve ``clip_id`` to an audio file inside ``audio_dir`` if present."""
    direct = audio_dir / f"{clip_id}{preferred_ext}"
    if direct.is_file():
        return direct
    for ext in (".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff"):
        candidate = audio_dir / f"{clip_id}{ext}"
        if candidate.is_file():
            return candidate
    return None


def export_predictions_csv(
    predictions: Sequence[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Export per-clip zero-shot predictions and scores to CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "clip_id",
        "target_category",
        "predicted_category",
        "top_1_match",
        "top_5_match",
        "matched_description",
        "similarity_score",
        "top_5_alternatives",
        "license",
        "uploader",
        "inference_time_sec",
        "device",
    ]
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for pred in predictions:
            writer.writerow(
                {
                    "clip_id": pred.get("clip_id", ""),
                    "target_category": pred.get("target_category", ""),
                    "predicted_category": pred.get("predicted_category", ""),
                    "top_1_match": pred.get("coarse_category_match", False),
                    "top_5_match": pred.get("top_5_category_match", False),
                    "matched_description": pred.get("matched_description", ""),
                    "similarity_score": pred.get("similarity_score", 0.0),
                    "top_5_alternatives": json.dumps(
                        pred.get("ranked_alternatives", []), ensure_ascii=False
                    ),
                    "license": pred.get("license", ""),
                    "uploader": pred.get("uploader", ""),
                    "inference_time_sec": pred.get("inference_time_sec", 0.0),
                    "device": pred.get("device", ""),
                }
            )
    return out


def _validate_recall_ks(recall_ks: Sequence[int]) -> list[int]:
    """Validate and sort positive integer K values for Recall@K evaluation."""
    if not recall_ks:
        raise ValueError("recall_ks must contain at least one positive integer.")
    validated: list[int] = []
    for k in recall_ks:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Each K in recall_ks must be a positive integer (got {k!r}).")
        if k not in validated:
            validated.append(k)
    return sorted(validated)


def evaluate_pilot_manifest(
    manifest_path: str | Path,
    audio_dir: str | Path,
    predictor: CLAPPredictor,
    audio_ext: str = ".wav",
    limit: int | None = None,
    output_csv: str | Path | None = None,
    output_summary_json: str | Path | None = None,
    recall_ks: Sequence[int] = (1, 3, 5),
) -> dict[str, Any]:
    """Run zero-shot CLAP evaluation over an FSD50K pilot manifest CSV.

    Computes Top-1, Top-5, and configurable Recall@K category accuracy over
    ``labeled_count`` (successfully processed clips with a non-empty
    ground-truth category), while tracking all processed clips in
    ``evaluated_count``, ``prediction_distribution``, and per-file timing.

    Timing semantics:
        - ``avg_inference_time_sec`` averages per-file ``predict_from_file()``
          durations, which measure audio loading, preprocessing/resampling, and
          audio embedding generation (``encode_audio_file()``). Text embeddings
          are prepared before the per-clip timer, and cosine similarity plus
          ranking occur after the timer stops.
        - ``total_evaluation_time_sec`` measures the full wall-clock duration of
          ``evaluate_pilot_manifest()``, including text embedding preparation,
          all clip processing, ranking, and metric aggregation.

    Warning:
        FSD50K ``primary_candidate_category`` labels are approximate proxy
        mappings derived from general-purpose audio tags, **not** independently
        verified disaster-event ground truth.
    """
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise FileNotFoundError(f"Pilot manifest not found: {manifest}")

    audio_root = Path(audio_dir)
    if not audio_root.is_dir():
        raise NotADirectoryError(f"Audio directory not found: {audio_root}")

    with manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if limit is not None:
        rows = rows[:limit]

    validated_recall_ks = _validate_recall_ks(recall_ks)

    eval_t0 = time.perf_counter()
    predictor.prepare_text_embeddings()

    predictions: list[dict[str, Any]] = []
    missing_clips: list[str] = []
    misclassified_samples: list[dict[str, Any]] = []
    top1_matches = 0
    top5_matches = 0
    recall_hits: dict[int, int] = {k: 0 for k in validated_recall_ks}
    per_cat_totals: Counter[str] = Counter()
    per_cat_correct: Counter[str] = Counter()
    prediction_distribution: Counter[str] = Counter()
    confusion_matrix: dict[str, dict[str, int]] = {}
    inference_times: list[float] = []

    for row in rows:
        clip_id = str(row["clip_id"]).strip()
        target_category = str(row.get("primary_candidate_category", "")).strip()
        audio_path = _resolve_clip_audio_path(
            audio_dir=audio_root,
            clip_id=clip_id,
            preferred_ext=audio_ext,
        )
        if audio_path is None:
            missing_clips.append(clip_id)
            continue

        result = predictor.predict_from_file(clip_id=clip_id, audio_path=audio_path)
        top5_categories = [c["category"] for c in result.category_ranking[:5]]

        is_top1 = bool(target_category and result.predicted_category == target_category)
        is_top5 = bool(target_category and target_category in top5_categories)

        if is_top1:
            top1_matches += 1
        elif target_category:
            misclassified_samples.append(
                {
                    "clip_id": clip_id,
                    "target_category": target_category,
                    "predicted_category": result.predicted_category,
                    "matched_description": result.matched_description,
                    "similarity_score": result.similarity_score,
                }
            )

        if is_top5:
            top5_matches += 1

        if target_category:
            ranked_categories = [c["category"] for c in result.category_ranking]
            for k in validated_recall_ks:
                if target_category in ranked_categories[:k]:
                    recall_hits[k] += 1

        if target_category:
            per_cat_totals[target_category] += 1
            if is_top1:
                per_cat_correct[target_category] += 1
            cat_row = confusion_matrix.setdefault(target_category, {})
            cat_row[result.predicted_category] = cat_row.get(result.predicted_category, 0) + 1

        prediction_distribution[result.predicted_category] += 1
        inference_times.append(result.inference_time_sec)

        record = result.to_dict()
        record["target_category"] = target_category
        record["coarse_category_match"] = is_top1
        record["top_5_category_match"] = is_top5
        record["license"] = str(row.get("license", "")).strip()
        record["uploader"] = str(row.get("uploader", "")).strip()
        record["inference_time_sec"] = result.inference_time_sec
        record["device"] = result.device
        predictions.append(record)

    total_eval_time = time.perf_counter() - eval_t0
    evaluated_count = len(predictions)
    labeled_count = sum(per_cat_totals.values())
    top1_acc = top1_matches / labeled_count if labeled_count > 0 else 0.0
    top5_acc = top5_matches / labeled_count if labeled_count > 0 else 0.0
    recall_at_k = {
        f"R@{k}": (recall_hits[k] / labeled_count if labeled_count > 0 else 0.0)
        for k in validated_recall_ks
    }
    avg_infer_time = float(np.mean(inference_times)) if inference_times else 0.0

    per_category_accuracy = {
        cat: {
            "total": per_cat_totals[cat],
            "correct": per_cat_correct[cat],
            "accuracy": round(per_cat_correct[cat] / per_cat_totals[cat], 4)
            if per_cat_totals[cat] > 0
            else 0.0,
        }
        for cat in sorted(per_cat_totals)
    }

    summary: dict[str, Any] = {
        "manifest_path": str(manifest),
        "checkpoint": predictor.encoder.model.config.checkpoint_name,
        "device": predictor.encoder.model.resolved_device,
        "total_rows": len(rows),
        "evaluated_count": evaluated_count,
        "labeled_count": labeled_count,
        "missing_count": len(missing_clips),
        "missing_clips": missing_clips,
        "coarse_category_matches": top1_matches,
        "coarse_category_match_rate": top1_acc,
        "top_1_accuracy": top1_acc,
        "top_5_matches": top5_matches,
        "top_5_accuracy": top5_acc,
        "recall_ks": validated_recall_ks,
        "recall_at_k": recall_at_k,
        "per_category_accuracy": per_category_accuracy,
        "confusion_matrix": confusion_matrix,
        "prediction_distribution": dict(prediction_distribution),
        "misclassified_samples": misclassified_samples,
        "avg_inference_time_sec": round(avg_infer_time, 6),
        "total_evaluation_time_sec": round(total_eval_time, 6),
        "predictions": predictions,
    }

    if output_csv is not None:
        csv_path = export_predictions_csv(predictions, output_csv)
        summary["output_csv"] = str(csv_path)

    if output_summary_json is not None:
        json_path = Path(output_summary_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {k: v for k, v in summary.items() if k != "predictions"}
        json_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        summary["output_summary_json"] = str(json_path)

    return summary
