from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset


def flatten_sample(sample: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    image_id = sample.get("image_id")
    image_path = sample.get("image_path")
    category = sample.get("category")
    questions = sample.get("questions", [])
    for q in questions:
        records.append(
            {
                "image_id": image_id,
                "image_path": image_path,
                "category": category,
                "question": q.get("question"),
                "answer": q.get("answer"),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Flatten VQA samples into QA pairs JSONL.")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset = load_dataset("Dangindev/viet-cultural-vqa", split=args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as file:
        for sample in dataset:
            for record in flatten_sample(sample):
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Wrote QA pairs to {args.output}")


if __name__ == "__main__":
    main()
