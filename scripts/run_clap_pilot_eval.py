"""SonicLens Phase 2 — Pilot Manifest CLAP Evaluation CLI.

Evaluates zero-shot LAION-CLAP over ``outputs/fsd50k_selection/pilot_manifest.csv``
against ``data/raw/fsd50k_pilot/`` and exports per-clip predictions CSV and
evaluation metrics JSON (Top-1, Top-5, per-category accuracy, confusion matrix,
misclassified samples, prediction distribution, and timing).
"""

from __future__ import annotations

import argparse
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
    evaluate_pilot_manifest,
    get_gpu_memory_info,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run LAION-CLAP zero-shot evaluation on the FSD50K pilot manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/fsd50k_selection/pilot_manifest.csv"),
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("data/raw/fsd50k_pilot"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_LOCAL_CHECKPOINT_PATH,
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: 'auto' (CUDA with CPU fallback), 'cuda:0', or 'cpu'.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/clap_pilot/pilot_predictions.csv"),
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path("outputs/clap_pilot/pilot_evaluation_summary.json"),
    )
    parser.add_argument(
        "--include-non-disaster",
        action="store_true",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of clips to evaluate.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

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
            top_k_alternatives=5,
        )

        summary = evaluate_pilot_manifest(
            manifest_path=args.manifest,
            audio_dir=args.audio_dir,
            predictor=predictor,
            limit=args.limit,
            output_csv=args.output_csv,
            output_summary_json=args.output_summary,
        )

        print("=== SonicLens CLAP Pilot Evaluation Summary ===")
        print(f"Device               : {summary['device']}")
        vram = get_gpu_memory_info(summary["device"])
        if vram is not None:
            print(
                f"GPU VRAM             : allocated={vram['allocated_mb']} MB, "
                f"max_allocated={vram['max_allocated_mb']} MB"
            )
        print(f"Evaluated clips      : {summary['evaluated_count']} / {summary['total_rows']}")
        print(f"Missing clips        : {summary['missing_count']}")
        print(f"Top-1 accuracy       : {summary['top_1_accuracy']:.2%}")
        print(f"Top-5 accuracy       : {summary['top_5_accuracy']:.2%}")
        print(f"Avg inference / clip : {summary['avg_inference_time_sec']:.4f} s")
        print(f"Total eval time      : {summary['total_evaluation_time_sec']:.4f} s")
        print(f"Predictions CSV      : {summary.get('output_csv')}")
        print(f"Summary JSON         : {summary.get('output_summary_json')}")
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
