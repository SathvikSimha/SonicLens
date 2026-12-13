"""SonicLens Phase 2 — Single-Clip Real LAION-CLAP Inference CLI.

Loads the local ``models/clap/630k-audioset-best.pt`` checkpoint (HTSAT-tiny,
fusion disabled), processes one FSD50K WAV file, computes audio and candidate
text embeddings, prints the top 5 matching descriptions and ground-truth
category (when available), and reports execution device, VRAM, and timing.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clap import (
    DEFAULT_LOCAL_CHECKPOINT_PATH,
    CLAPConfig,
    CLAPEncoder,
    CLAPModelWrapper,
    CLAPPredictor,
    get_gpu_memory_info,
)


def _lookup_manifest_row(manifest_path: Path, clip_id: str) -> dict[str, str] | None:
    if not manifest_path.is_file():
        return None
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("clip_id", "")).strip() == clip_id:
                return row
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run single-clip zero-shot LAION-CLAP inference for SonicLens."
    )
    parser.add_argument(
        "--clip-id",
        type=str,
        default=None,
        help="FSD50K clip ID to look up in --manifest and --audio-dir.",
    )
    parser.add_argument(
        "--audio-path",
        type=Path,
        default=None,
        help="Direct path to a WAV file (overrides --audio-dir/<clip_id>.wav).",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("data/raw/fsd50k_pilot"),
        help="Directory containing FSD50K pilot WAV files (default: data/raw/fsd50k_pilot).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/fsd50k_selection/pilot_manifest.csv"),
        help="Pilot manifest CSV for ground-truth metadata lookup.",
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=None,
        help="Optional explicit ground-truth category label (if not in manifest).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_LOCAL_CHECKPOINT_PATH,
        help=f"Path to local CLAP checkpoint (default: {DEFAULT_LOCAL_CHECKPOINT_PATH}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: 'auto' (CUDA with CPU fallback), 'cuda:0', or 'cpu'.",
    )
    parser.add_argument(
        "--include-non-disaster",
        action="store_true",
        help="Include competing non-disaster ambient prompts in candidate set.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.clip_id is None and args.audio_path is None:
        parser.error("Provide at least one of --clip-id or --audio-path.")

    clip_id = args.clip_id or args.audio_path.stem
    audio_path = args.audio_path or (args.audio_dir / f"{clip_id}.wav")

    manifest_row = _lookup_manifest_row(args.manifest, clip_id)
    ground_truth = args.ground_truth or (
        manifest_row.get("primary_candidate_category", "Unknown")
        if manifest_row
        else "Unknown"
    )

    try:
        config = CLAPConfig.from_checkpoint_preset(
            checkpoint_name="630k-audioset-best.pt",
            checkpoint_path=args.checkpoint,
            device=args.device,
            allow_cpu_fallback=True,
        )
        wrapper = CLAPModelWrapper(config=config)
        encoder = CLAPEncoder(model=wrapper)
        predictor = CLAPPredictor(
            encoder=encoder,
            include_non_disaster=args.include_non_disaster,
            top_k_alternatives=4,  # 1 top match + 4 alternatives = top 5 descriptions
        )

        result = predictor.predict_from_file(clip_id=clip_id, audio_path=audio_path)

        top_5 = [
            {
                "rank": 1,
                "category": result.predicted_category,
                "description": result.matched_description,
                "similarity_score": result.similarity_score,
            },
            *[
                {
                    "rank": alt["rank"] + 1,
                    "category": alt["category"],
                    "description": alt["description"],
                    "similarity_score": alt["similarity_score"],
                }
                for alt in result.ranked_alternatives
            ],
        ]

        print("=== SonicLens Single-Clip CLAP Inference ===")
        print(f"Clip ID              : {result.clip_id}")
        print(f"Audio file           : {audio_path}")
        print(f"Checkpoint           : {args.checkpoint} (HTSAT-tiny, enable_fusion=False)")
        print(f"Execution device     : {result.device}")
        vram = get_gpu_memory_info(result.device)
        if vram is not None:
            print(
                f"GPU VRAM             : allocated={vram['allocated_mb']} MB, "
                f"max_allocated={vram['max_allocated_mb']} MB"
            )
        print(f"Inference time       : {result.inference_time_sec:.4f} s")
        print(f"Ground-truth category: {ground_truth}")
        if manifest_row:
            print(f"Original FSD50K tags : {manifest_row.get('original_labels', '')}")
            print(f"Licence / Uploader   : {manifest_row.get('license', '')} ({manifest_row.get('uploader', '')})")
        print(f"Predicted category   : {result.predicted_category}")
        print("\nTop 5 Matching Descriptions (Cosine Similarity, NOT calibrated probabilities):")
        for item in top_5:
            print(
                f"  #{item['rank']} [{item['similarity_score']:+.4f}] "
                f"({item['category']}) {item['description']}"
            )
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
