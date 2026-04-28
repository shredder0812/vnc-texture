"""
download_dataset.py – Download the Dangindev/viet-cultural-vqa dataset to local cache.

Usage
-----
  conda activate vnc
  python scripts/download_dataset.py
  python scripts/download_dataset.py --cache-dir /data/hf_cache --split train
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download viet-cultural-vqa from HuggingFace.")
    p.add_argument("--cache-dir", type=Path, default=Path("data/hf_cache"),
                   help="Directory to store HuggingFace cache.")
    p.add_argument("--split", type=str, default=None,
                   choices=["train", "validation", "test"],
                   help="If given, download only this split. Default: all splits.")
    p.add_argument("--no-verify", action="store_true",
                   help="Skip dataset verification step.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_id = "Dangindev/viet-cultural-vqa"

    args.cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading '{dataset_id}' → {args.cache_dir}")

    from datasets import load_dataset  # type: ignore

    if args.split:
        ds = load_dataset(dataset_id, split=args.split, cache_dir=str(args.cache_dir))
        splits = {args.split: ds}
    else:
        ds = load_dataset(dataset_id, cache_dir=str(args.cache_dir))
        splits = dict(ds)

    print("\n── Dataset summary ──────────────────────────────")
    for split_name, split_ds in splits.items():
        print(f"  {split_name:12s}: {len(split_ds):>6,d} samples")
        if not args.no_verify:
            # Quick sanity check: read first sample
            sample = split_ds[0]
            fields = list(sample.keys())
            print(f"              fields: {fields}")

    print("\nDownload complete ✅")
    print(f"Cache directory: {args.cache_dir.resolve()}")


if __name__ == "__main__":
    main()
