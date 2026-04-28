from __future__ import annotations

from pathlib import Path

import argparse

from .pipeline import PipelineConfig, process_dataset_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract reusable decorative Vietnamese pattern textures from Viet-Cultural-VQA style samples."
    )
    parser.add_argument("--dataset-json", type=Path, required=True, help="Path to JSON file containing sample list.")
    parser.add_argument("--images-root", type=Path, required=True, help="Root folder where image_path values are resolved.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to store extracted texture + mask images.")
    parser.add_argument(
        "--output-meta",
        type=Path,
        default=Path("outputs/pattern_metadata.jsonl"),
        help="JSONL file storing extraction metadata.",
    )
    parser.add_argument("--output-size", type=int, default=256, help="Tileable texture size.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of samples processed.")
    parser.add_argument(
        "--strong-motif-score",
        type=float,
        default=2.0,
        help="Score threshold to enable strong-motif guidance.",
    )
    parser.add_argument(
        "--prefer-grounding-on-strong",
        action="store_true",
        help="Prefer GroundingDINO when motif score is strong.",
    )
    parser.add_argument(
        "--prefer-sam2-on-strong",
        action="store_true",
        help="Prefer SAM 2 for mask refinement when motif score is strong.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    results = process_dataset_json(
        dataset_json=args.dataset_json,
        images_root=args.images_root,
        output_dir=args.output_dir,
        output_meta=args.output_meta,
        config=PipelineConfig(
            output_size=args.output_size,
            strong_motif_score_threshold=args.strong_motif_score,
            prefer_grounding_on_strong=args.prefer_grounding_on_strong,
            prefer_sam2_on_strong=args.prefer_sam2_on_strong,
        ),
        max_samples=args.max_samples,
    )

    extracted = sum(1 for item in results if item.get("status") == "extracted")
    skipped = len(results) - extracted
    print(f"Done. extracted={extracted}, skipped={skipped}, total={len(results)}")


if __name__ == "__main__":
    main()
