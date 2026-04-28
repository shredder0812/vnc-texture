"""
extract_textures.py – Standalone entry-point for the cultural motif extraction pipeline.

Usage
-----
  # Fallback mode (no GPU models, uses Laplacian + morphology):
  conda activate vnc
  python scripts/extract_textures.py \\
    --dataset-dir data/hf_cache \\
    --split train \\
    --output-dir outputs/textures \\
    --output-meta outputs/pattern_metadata.jsonl \\
    --max-samples 20

  # Full pipeline with GroundingDINO + SAM2 on GPU:
  python scripts/extract_textures.py \\
    --dataset-dir data/hf_cache \\
    --split train \\
    --output-dir outputs/textures \\
    --output-meta outputs/pattern_metadata.jsonl \\
    --gdino-config GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \\
    --gdino-checkpoint checkpoints/groundingdino_swint_ogc.pth \\
    --sam2-checkpoint sam2/checkpoints/sam2.1_hiera_small.pt \\
    --sam2-config sam2_hiera_s \\
    --device cuda \\
    --max-samples 100 \\
    --category kien_truc trang_phuc thu_cong_my_nghe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root without PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tqdm import tqdm

from vnc_texture.filtering import PatternPresenceFilter
from vnc_texture.pipeline import PatternExtractionPipeline, PipelineConfig


# ──────────────────────────────────────────────────────────────────────────────
# Dataset loading helpers (HuggingFace datasets cache → local files)
# ──────────────────────────────────────────────────────────────────────────────

def _load_split_from_hf_cache(dataset_dir: Path, split: str) -> tuple[list[dict], Path]:
    """Load a split from HuggingFace datasets cache or from JSON split file.

    Returns (records_list, images_root).
    """
    from datasets import load_from_disk  # type: ignore

    # Try HuggingFace arrow cache structure first
    cache_candidates = list(dataset_dir.glob("**/dataset_info.json"))
    if cache_candidates:
        # Load via datasets.load_from_disk or load_dataset from cache
        from datasets import load_dataset  # type: ignore
        ds = load_dataset("Dangindev/viet-cultural-vqa", split=split, cache_dir=str(dataset_dir))
        records = [dict(r) for r in ds]
        # images are PIL objects already embedded
        images_root = Path(".")
        return records, images_root

    # Fallback: try JSON splits (from manual extraction)
    split_map = {"train": "train_data.json", "validation": "val_data.json", "test": "test_data.json"}
    split_file = split_map.get(split, f"{split}_data.json")
    json_path = dataset_dir / "splits" / split_file
    if not json_path.exists():
        raise FileNotFoundError(
            f"Cannot find split '{split}' in {dataset_dir}.\n"
            f"Run python scripts/download_dataset.py first."
        )
    with json_path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    images_root = dataset_dir
    return records, images_root


def _sample_has_embedded_image(sample: dict) -> bool:
    return "image" in sample and hasattr(sample["image"], "save")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extract Vietnamese cultural motif textures from viet-cultural-vqa dataset."
    )
    # Dataset
    p.add_argument("--dataset-dir", type=Path, default=Path("data/hf_cache"),
                   help="Root directory of HuggingFace cache or JSON splits.")
    p.add_argument("--split", type=str, default="train",
                   choices=["train", "validation", "test"],
                   help="Dataset split to process.")
    p.add_argument("--images-root", type=Path, default=None,
                   help="Override images root directory (for JSON split mode).")

    # Output
    p.add_argument("--output-dir", type=Path, default=Path("outputs/textures"),
                   help="Directory to save extracted texture PNGs.")
    p.add_argument("--output-meta", type=Path, default=Path("outputs/pattern_metadata.jsonl"),
                   help="Path to output JSONL metadata file.")
    p.add_argument("--output-size", type=int, default=256,
                   help="Output texture tile size (pixels).")

    # Filters
    p.add_argument("--max-samples", type=int, default=None,
                   help="Limit to N samples (useful for quick tests).")
    p.add_argument("--category", type=str, nargs="*", default=None,
                   help="Only process these categories (e.g. kien_truc trang_phuc).")

    # GroundingDINO
    p.add_argument("--gdino-config", type=str, default=None,
                   help="Path to GroundingDINO config .py file.")
    p.add_argument("--gdino-checkpoint", type=str, default=None,
                   help="Path to GroundingDINO .pth checkpoint.")
    p.add_argument("--gdino-box-threshold", type=float, default=0.25)
    p.add_argument("--gdino-text-threshold", type=float, default=0.20)
    p.add_argument("--no-grounding", action="store_true",
                   help="Disable GroundingDINO even if config/checkpoint provided.")

    # SAM2
    p.add_argument("--sam2-checkpoint", type=str, default=None,
                   help="Path to SAM2 .pt checkpoint.")
    p.add_argument("--sam2-config", type=str, default="sam2_hiera_s",
                   help="SAM2 config alias (e.g. sam2_hiera_s, sam2_hiera_t, sam2_hiera_l).")
    p.add_argument("--no-sam2", action="store_true",
                   help="Disable SAM2 even if checkpoint provided.")

    # Pipeline tuning
    p.add_argument("--strong-threshold", type=float, default=2.0,
                   help="Score threshold for 'strong motif' (activates GroundingDINO+SAM2).")
    p.add_argument("--device", type=str, default="cpu",
                   help="Torch device: 'cpu' or 'cuda'.")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── Build config ──────────────────────────────────────────────────────────
    gdino_config = None if args.no_grounding else args.gdino_config
    gdino_ckpt   = None if args.no_grounding else args.gdino_checkpoint
    sam2_ckpt    = None if args.no_sam2 else args.sam2_checkpoint

    config = PipelineConfig(
        output_size=args.output_size,
        strong_motif_score_threshold=args.strong_threshold,
        prefer_grounding_on_strong=gdino_config is not None,
        prefer_sam2_on_strong=sam2_ckpt is not None,
        gdino_config=gdino_config,
        gdino_checkpoint=gdino_ckpt,
        sam2_checkpoint=sam2_ckpt,
        sam2_config=args.sam2_config,
        device=args.device,
    )

    pipeline = PatternExtractionPipeline(config=config)

    # ── Load data ─────────────────────────────────────────────────────────────
    print(f"Loading '{args.split}' split from {args.dataset_dir} ...")
    records, images_root = _load_split_from_hf_cache(args.dataset_dir, args.split)

    if args.images_root:
        images_root = args.images_root

    # Category whitelist
    if args.category:
        wl = {c.lower() for c in args.category}
        records = [r for r in records if str(r.get("category", "")).lower() in wl]
        print(f"  Category filter '{args.category}': {len(records)} samples remain.")

    if args.max_samples:
        records = records[: args.max_samples]

    print(f"  Processing {len(records)} samples → {args.output_dir}")

    # ── Process ───────────────────────────────────────────────────────────────
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output_meta.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    n_extracted = 0
    n_skipped = 0

    with args.output_meta.open("w", encoding="utf-8") as meta_f:
        for sample in tqdm(records, desc="Extracting motifs", unit="img"):
            # Support both embedded PIL images (HF datasets) and file paths
            if _sample_has_embedded_image(sample):
                from pathlib import Path as _P
                import tempfile, os
                tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                sample["image"].save(tmp.name)
                tmp.close()
                image_path = Path(tmp.name)
                _cleanup = True
            else:
                image_rel = sample.get("image_path", "")
                image_path = images_root / image_rel if image_rel else None
                _cleanup = False

            if image_path is None or not image_path.exists():
                result = {
                    "image_id": sample.get("image_id", "unknown"),
                    "status": "No extractable pattern",
                    "pattern_type": None,
                    "reason": "Image not found",
                }
            else:
                try:
                    result = pipeline.process_sample(
                        sample, image_path=image_path, output_dir=args.output_dir
                    )
                except Exception as exc:
                    result = {
                        "image_id": sample.get("image_id", "unknown"),
                        "status": "No extractable pattern",
                        "pattern_type": None,
                        "reason": f"Error: {exc}",
                    }

            if _cleanup and image_path.exists():
                image_path.unlink(missing_ok=True)  # type: ignore[call-arg]

            results.append(result)
            meta_f.write(json.dumps(result, ensure_ascii=False) + "\n")
            meta_f.flush()

            if result.get("status") == "extracted":
                n_extracted += 1
            else:
                n_skipped += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"Results saved to {args.output_meta}")
    print(f"  ✅ Extracted : {n_extracted}")
    print(f"  ⏭  Skipped  : {n_skipped}")
    print(f"  Total       : {len(results)}")
    if n_extracted:
        print(f"\nTexture PNGs in: {args.output_dir}/")


if __name__ == "__main__":
    main()
