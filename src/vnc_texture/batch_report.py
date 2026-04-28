from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .pipeline import PipelineConfig, process_dataset_json
from .vision import build_preview_grid


def load_records(dataset_json: Path) -> list[dict[str, Any]]:
    with dataset_json.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if isinstance(records, dict):
        for key in ("data", "samples", "records"):
            if key in records and isinstance(records[key], list):
                return records[key]
    if not isinstance(records, list):
        raise ValueError("Dataset JSON must be a list of samples or dict with 'data/samples/records'.")
    return records


def category_of(sample: dict[str, Any]) -> str:
    return (
        str(sample.get("category") or "")
        or str(sample.get("cultural_context", {}).get("cultural_category") or "")
        or "unknown"
    )


def group_of_category(category: str, sample: dict[str, Any] | None = None) -> str:
    text = category.lower()
    keyword = ""
    if sample is not None:
        keyword = str(sample.get("keyword") or "").lower()
    haystack = f"{text} {keyword}"

    if any(token in haystack for token in ["thu_cong_my_nghe", "gốm", "gốm sứ", "ceramic", "sơn mài", "tơ tằm"]):
        return "gốm"
    if any(token in haystack for token in ["trang_phuc", "vải", "lụa", "áo dài", "trang phục", "fabric"]):
        return "vải"
    if any(token in haystack for token in ["kien_truc", "kiến trúc", "chùa", "đền", "đình", "lăng", "arch"]):
        return "kiến trúc"

    return "khác"


def slugify(text: str) -> str:
    clean = re.sub(r"[^\w\-\s]", "", text, flags=re.UNICODE).strip().lower()
    return re.sub(r"[\s]+", "_", clean) or "unknown"


def write_csv_report(
    output_path: Path,
    totals: dict[str, int],
    extracted: dict[str, int],
    metric_sums: dict[str, dict[str, float]],
    metric_counts: dict[str, int],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "category",
                "total",
                "extracted",
                "rate",
                "avg_edge_density",
                "avg_repeat_score",
                "avg_signal_ratio",
            ]
        )
        for cat in sorted(totals.keys()):
            total = totals[cat]
            ok = extracted.get(cat, 0)
            rate = ok / total if total else 0.0
            count = metric_counts.get(cat, 0)
            sums = metric_sums.get(cat, {})
            avg_edge = sums.get("edge_density", 0.0) / count if count else 0.0
            avg_repeat = sums.get("repeat_score", 0.0) / count if count else 0.0
            avg_signal = sums.get("signal_ratio", 0.0) / count if count else 0.0
            writer.writerow(
                [
                    cat,
                    total,
                    ok,
                    f"{rate:.4f}",
                    f"{avg_edge:.4f}",
                    f"{avg_repeat:.4f}",
                    f"{avg_signal:.4f}",
                ]
            )


def write_histogram(output_path: Path, totals: dict[str, int], extracted: dict[str, int]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not installed; skip histogram output")
        return

    categories = sorted(totals.keys())
    rates = []
    for cat in categories:
        total = totals[cat]
        ok = extracted.get(cat, 0)
        rates.append(ok / total if total else 0.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(max(8, len(categories) * 0.6), 4))
    plt.bar(categories, rates, color="#4C78A8")
    plt.ylim(0, 1)
    plt.ylabel("Extraction rate")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def write_category_grids(
    output_dir: Path,
    category_paths: dict[str, list[str]],
    columns: int,
    thumb_size: int,
    limit: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for category, paths in category_paths.items():
        if not paths:
            continue
        grid_path = output_dir / f"{slugify(category)}.png"
        build_preview_grid(paths[:limit], output_path=str(grid_path), columns=columns, thumb_size=thumb_size)


def run_batch_report(
    dataset_json: Path,
    images_root: Path,
    output_dir: Path,
    output_meta: Path,
    output_size: int = 256,
    max_samples: int | None = None,
    category_whitelist: list[str] | None = None,
    preview_grid: Path | None = None,
    preview_cols: int = 6,
    preview_thumb: int = 128,
    preview_limit: int = 48,
    report_csv: Path | None = None,
    report_histogram: Path | None = None,
    per_category_grid_dir: Path | None = None,
    per_category_cols: int = 6,
    per_category_thumb: int = 128,
    per_category_limit: int = 36,
    per_group_grid_dir: Path | None = None,
    per_group_cols: int = 6,
    per_group_thumb: int = 128,
    per_group_limit: int = 36,
) -> None:
    results = process_dataset_json(
        dataset_json=dataset_json,
        images_root=images_root,
        output_dir=output_dir,
        output_meta=output_meta,
        config=PipelineConfig(output_size=output_size),
        max_samples=max_samples,
    )

    records = load_records(dataset_json)
    if max_samples is not None:
        records = records[: int(max_samples)]

    totals = defaultdict(int)
    extracted = defaultdict(int)
    metric_sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    metric_counts = defaultdict(int)
    extracted_paths: list[str] = []
    per_category_paths: dict[str, list[str]] = defaultdict(list)
    per_group_paths: dict[str, list[str]] = defaultdict(list)

    whitelist = None
    if category_whitelist:
        whitelist = {str(item).strip().lower() for item in category_whitelist if str(item).strip()}

    for sample in records:
        category = category_of(sample)
        if whitelist is not None and category.lower() not in whitelist:
            continue
        totals[category] += 1

    for item in results:
        category = str(item.get("category") or "unknown")
        if whitelist is not None and category.lower() not in whitelist:
            continue
        if item.get("status") == "extracted":
            extracted[category] += 1
            metrics = item.get("validation") or {}
            if metrics:
                metric_sums[category]["edge_density"] += float(metrics.get("edge_density", 0.0))
                metric_sums[category]["repeat_score"] += float(metrics.get("repeat_score", 0.0))
                metric_sums[category]["signal_ratio"] += float(metrics.get("signal_ratio", 0.0))
                metric_counts[category] += 1
            if item.get("texture_path"):
                extracted_paths.append(item["texture_path"])
                per_category_paths[category].append(item["texture_path"])

        group = group_of_category(category)
        if item.get("status") == "extracted" and item.get("texture_path"):
            per_group_paths[group].append(item["texture_path"])

    print("\nCategory extraction rate")
    for cat in sorted(totals.keys()):
        total = totals[cat]
        ok = extracted.get(cat, 0)
        rate = ok / total if total else 0.0
        print(f"- {cat}: {ok}/{total} ({rate:.2%})")

    if report_csv is not None:
        write_csv_report(report_csv, totals, extracted, metric_sums, metric_counts)
        print(f"CSV report saved to: {report_csv}")

    if report_histogram is not None:
        write_histogram(report_histogram, totals, extracted)
        print(f"Histogram saved to: {report_histogram}")

    if preview_grid is not None and extracted_paths:
        build_preview_grid(
            extracted_paths[:preview_limit],
            output_path=str(preview_grid),
            columns=preview_cols,
            thumb_size=preview_thumb,
        )
        print(f"Preview grid saved to: {preview_grid}")

    if per_category_grid_dir is not None:
        write_category_grids(
            per_category_grid_dir,
            per_category_paths,
            columns=per_category_cols,
            thumb_size=per_category_thumb,
            limit=per_category_limit,
        )
        print(f"Per-category grids saved to: {per_category_grid_dir}")

    if per_group_grid_dir is not None:
        write_category_grids(
            per_group_grid_dir,
            per_group_paths,
            columns=per_group_cols,
            thumb_size=per_group_thumb,
            limit=per_group_limit,
        )
        print(f"Per-group grids saved to: {per_group_grid_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run extraction + report rate by category.")
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-meta", type=Path, default=Path("outputs/pattern_metadata.jsonl"))
    parser.add_argument("--output-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--category-whitelist",
        type=str,
        default=None,
        help="Comma-separated category whitelist (match against sample category).")
    parser.add_argument("--preview-grid", type=Path, default=Path("outputs/preview_grid.png"))
    parser.add_argument("--preview-cols", type=int, default=6)
    parser.add_argument("--preview-thumb", type=int, default=128)
    parser.add_argument("--preview-limit", type=int, default=48)
    parser.add_argument("--report-csv", type=Path, default=Path("outputs/report.csv"))
    parser.add_argument("--report-histogram", type=Path, default=Path("outputs/report_histogram.png"))
    parser.add_argument("--per-category-grid-dir", type=Path, default=Path("outputs/preview_by_category"))
    parser.add_argument("--per-category-cols", type=int, default=6)
    parser.add_argument("--per-category-thumb", type=int, default=128)
    parser.add_argument("--per-category-limit", type=int, default=36)
    parser.add_argument("--per-group-grid-dir", type=Path, default=Path("outputs/preview_by_group"))
    parser.add_argument("--per-group-cols", type=int, default=6)
    parser.add_argument("--per-group-thumb", type=int, default=128)
    parser.add_argument("--per-group-limit", type=int, default=36)
    args = parser.parse_args()

    whitelist = None
    if args.category_whitelist:
        whitelist = [item.strip() for item in args.category_whitelist.split(",") if item.strip()]

    run_batch_report(
        dataset_json=args.dataset_json,
        images_root=args.images_root,
        output_dir=args.output_dir,
        output_meta=args.output_meta,
        output_size=args.output_size,
        max_samples=args.max_samples,
        category_whitelist=whitelist,
        preview_grid=args.preview_grid,
        preview_cols=args.preview_cols,
        preview_thumb=args.preview_thumb,
        preview_limit=args.preview_limit,
        report_csv=args.report_csv,
        report_histogram=args.report_histogram,
        per_category_grid_dir=args.per_category_grid_dir,
        per_category_cols=args.per_category_cols,
        per_category_thumb=args.per_category_thumb,
        per_category_limit=args.per_category_limit,
        per_group_grid_dir=args.per_group_grid_dir,
        per_group_cols=args.per_group_cols,
        per_group_thumb=args.per_group_thumb,
        per_group_limit=args.per_group_limit,
    )


if __name__ == "__main__":
    main()
