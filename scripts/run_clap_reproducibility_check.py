"""Isolated real-model reproducibility check for SonicLens CLAP.

Loads the local non-fusion ``630k-audioset-best.pt`` checkpoint once, loads a
target WAV clip through SonicLens's ``load_mono_audio`` + ``CLAPEncoder``
pipeline (applying ``_prepare_audio()`` deterministic 10 s center cropping),
runs inference 10 times on the same waveform, and measures prediction and
embedding consistency across runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clap import (
    DEFAULT_CHECKPOINT,
    DEFAULT_LOCAL_CHECKPOINT_PATH,
    CLAPConfig,
    CLAPEncoder,
    CLAPModelWrapper,
    CLAPPredictor,
)
from src.clap.utils import cosine_similarity_matrix, load_mono_audio


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run isolated 10x CLAP reproducibility check on a single WAV clip."
    )
    parser.add_argument(
        "--audio-path",
        type=Path,
        default=Path("data/raw/fsd50k_pilot/251963.wav"),
        help="Path to target WAV file (default: data/raw/fsd50k_pilot/251963.wav).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_LOCAL_CHECKPOINT_PATH,
        help=f"Path to local non-fusion CLAP checkpoint (default: {DEFAULT_LOCAL_CHECKPOINT_PATH}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: 'auto', 'cuda:0', or 'cpu'.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Number of repeated inference runs on the same waveform (default: 10).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/clap_pilot/reproducibility_251963.json"),
        help="Separate output JSON path for reproducibility analysis.",
    )
    return parser


def run_reproducibility_check(
    audio_path: Path,
    checkpoint_path: Path,
    device: str = "auto",
    runs: int = 10,
    output_path: Path = Path("outputs/clap_pilot/reproducibility_251963.json"),
) -> dict[str, Any]:
    """Execute repeated CLAP inference on one waveform and save consistency metrics."""
    if runs < 2:
        raise ValueError(f"--runs must be >= 2 (got {runs}).")
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    config = CLAPConfig.from_checkpoint_preset(
        checkpoint_name=DEFAULT_CHECKPOINT,
        checkpoint_path=checkpoint_path,
        device=device,
        allow_cpu_fallback=True,
    )
    wrapper = CLAPModelWrapper(config=config)
    encoder = CLAPEncoder(model=wrapper)
    predictor = CLAPPredictor(encoder=encoder, include_non_disaster=False, top_k_alternatives=5)

    predictor.prepare_text_embeddings()
    waveform, sr = load_mono_audio(audio_path, target_sr=encoder.sample_rate)
    prepared_waveform = encoder._prepare_audio(waveform)

    clip_id = audio_path.stem
    embeddings: list[np.ndarray] = []
    run_records: list[dict[str, Any]] = []

    for run_idx in range(1, runs + 1):
        t0 = time.perf_counter()
        audio_emb = encoder.encode_audio(waveform, sample_rate=sr)
        infer_sec = time.perf_counter() - t0
        result = predictor.predict_from_embedding(
            clip_id=clip_id,
            audio_embedding=audio_emb,
            inference_time_sec=infer_sec,
        )
        embeddings.append(audio_emb)
        run_records.append(
            {
                "run": run_idx,
                "predicted_category": result.predicted_category,
                "matched_description": result.matched_description,
                "similarity_score": float(result.similarity_score),
                "inference_time_sec": round(infer_sec, 6),
                "embedding_dim": int(audio_emb.shape[0]),
                "embedding": [float(v) for v in audio_emb.tolist()],
            }
        )

    emb_matrix = np.stack(embeddings, axis=0)
    cos_matrix = cosine_similarity_matrix(emb_matrix, emb_matrix)
    pairwise_diffs = np.abs(emb_matrix[:, np.newaxis, :] - emb_matrix[np.newaxis, :, :])

    max_abs_diff = float(np.max(pairwise_diffs))
    min_cosine_sim = float(np.min(cos_matrix))
    max_cosine_sim = float(np.max(cos_matrix))

    categories = {r["predicted_category"] for r in run_records}
    descriptions = {r["matched_description"] for r in run_records}
    scores = [r["similarity_score"] for r in run_records]
    max_score_diff = float(max(scores) - min(scores))

    predictions_consistent = len(categories) == 1 and len(descriptions) == 1
    embeddings_bitwise_identical = max_abs_diff == 0.0
    embeddings_consistent = max_abs_diff <= 1e-6

    report: dict[str, Any] = {
        "audio_path": str(audio_path),
        "clip_id": clip_id,
        "checkpoint": config.checkpoint_name,
        "checkpoint_path": str(config.checkpoint_path),
        "enable_fusion": config.enable_fusion,
        "device": wrapper.resolved_device,
        "sample_rate": sr,
        "loaded_num_samples": int(waveform.shape[0]),
        "loaded_duration_sec": round(waveform.shape[0] / sr, 6),
        "prepared_num_samples": int(prepared_waveform.shape[0]),
        "prepared_duration_sec": round(prepared_waveform.shape[0] / sr, 6),
        "center_crop_applied": bool(waveform.shape[0] > prepared_waveform.shape[0]),
        "runs": runs,
        "predictions_consistent": predictions_consistent,
        "embeddings_bitwise_identical": embeddings_bitwise_identical,
        "embeddings_consistent": embeddings_consistent,
        "max_abs_embedding_diff": max_abs_diff,
        "min_embedding_cosine_similarity": min_cosine_sim,
        "max_embedding_cosine_similarity": max_cosine_sim,
        "max_similarity_score_diff": max_score_diff,
        "unique_predicted_categories": sorted(categories),
        "unique_matched_descriptions": sorted(descriptions),
        "run_records": run_records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        report = run_reproducibility_check(
            audio_path=args.audio_path,
            checkpoint_path=args.checkpoint,
            device=args.device,
            runs=args.runs,
            output_path=args.output,
        )
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("=== SonicLens CLAP Reproducibility Check ===")
    print(f"Clip                 : {report['audio_path']}")
    print(f"Checkpoint           : {report['checkpoint_path']} (fusion={report['enable_fusion']})")
    print(f"Device               : {report['device']}")
    print(
        f"Samples (loaded/crop): {report['loaded_num_samples']} -> "
        f"{report['prepared_num_samples']} (center_crop={report['center_crop_applied']})"
    )
    print(f"Runs                 : {report['runs']}")
    print(f"Predictions consistent: {report['predictions_consistent']} ({report['unique_predicted_categories']})")
    print(f"Embeddings consistent : {report['embeddings_consistent']} (bitwise={report['embeddings_bitwise_identical']})")
    print(f"Max abs emb diff      : {report['max_abs_embedding_diff']:.12g}")
    print(
        f"Emb cosine sim range  : [{report['min_embedding_cosine_similarity']:.12g}, "
        f"{report['max_embedding_cosine_similarity']:.12g}]"
    )
    print(f"Max score diff        : {report['max_similarity_score_diff']:.12g}")
    print(f"Saved report          : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
