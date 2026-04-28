from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .pipeline import PipelineConfig, process_dataset_json


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pattern extraction using a JSON config file.")
    parser.add_argument("--config", type=Path, required=True, help="Path to JSON config.")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_json = Path(config["dataset_json"])
    images_root = Path(config["images_root"])
    output_dir = Path(config.get("output_dir", "outputs/textures"))
    output_meta = Path(config.get("output_meta", "outputs/pattern_metadata.jsonl"))
    output_size = int(config.get("output_size", 256))
    max_samples = config.get("max_samples")
    strong_motif_score_threshold = float(config.get("strong_motif_score_threshold", 2.0))
    prefer_grounding_on_strong = bool(config.get("prefer_grounding_on_strong", True))
    prefer_sam2_on_strong = bool(config.get("prefer_sam2_on_strong", True))

    results = process_dataset_json(
        dataset_json=dataset_json,
        images_root=images_root,
        output_dir=output_dir,
        output_meta=output_meta,
        config=PipelineConfig(
            output_size=output_size,
            strong_motif_score_threshold=strong_motif_score_threshold,
            prefer_grounding_on_strong=prefer_grounding_on_strong,
            prefer_sam2_on_strong=prefer_sam2_on_strong,
        ),
        max_samples=max_samples,
    )

    extracted = sum(1 for item in results if item.get("status") == "extracted")
    print(f"Done. extracted={extracted}, total={len(results)}")


if __name__ == "__main__":
    main()
