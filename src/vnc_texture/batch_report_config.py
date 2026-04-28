from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .batch_report import run_batch_report


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch report using a JSON config file.")
    parser.add_argument("--config", type=Path, required=True, help="Path to JSON config.")
    args = parser.parse_args()

    config = load_config(args.config)
    run_batch_report(
        dataset_json=Path(config["dataset_json"]),
        images_root=Path(config["images_root"]),
        output_dir=Path(config.get("output_dir", "outputs/textures")),
        output_meta=Path(config.get("output_meta", "outputs/pattern_metadata.jsonl")),
        output_size=int(config.get("output_size", 256)),
        max_samples=config.get("max_samples"),
        category_whitelist=config.get("category_whitelist"),
        preview_grid=Path(config.get("preview_grid", "outputs/preview_grid.png")),
        preview_cols=int(config.get("preview_cols", 6)),
        preview_thumb=int(config.get("preview_thumb", 128)),
        preview_limit=int(config.get("preview_limit", 48)),
        report_csv=Path(config.get("report_csv", "outputs/report.csv")),
        report_histogram=Path(config.get("report_histogram", "outputs/report_histogram.png")),
        per_category_grid_dir=Path(config.get("per_category_grid_dir", "outputs/preview_by_category")),
        per_category_cols=int(config.get("per_category_cols", 6)),
        per_category_thumb=int(config.get("per_category_thumb", 128)),
        per_category_limit=int(config.get("per_category_limit", 36)),
        per_group_grid_dir=Path(config.get("per_group_grid_dir", "outputs/preview_by_group")),
        per_group_cols=int(config.get("per_group_cols", 6)),
        per_group_thumb=int(config.get("per_group_thumb", 128)),
        per_group_limit=int(config.get("per_group_limit", 36)),
    )


if __name__ == "__main__":
    main()
