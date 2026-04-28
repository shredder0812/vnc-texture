"""
train_vqa.py – Finetune a VQA model (ViLT) on viet-cultural-vqa for Vietnamese cultural understanding.

Usage
-----
  conda activate vnc
  python scripts/train_vqa.py \\
    --output-dir outputs/vqa_model \\
    --epochs 3 \\
    --max-samples 2000 \\
    --batch-size 4 \\
    --log-interval 50 \\
    --device cuda
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset  # type: ignore
from torch.utils.data import DataLoader
from transformers import ViltForQuestionAnswering, ViltProcessor  # type: ignore


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a VQA model on Viet-Cultural-VQA.")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/vqa_model"))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-samples", type=int, default=2000,
                   help="Limit training samples (None = all).")
    p.add_argument("--max-answers", type=int, default=1000,
                   help="Vocabulary size (top-K most common answers).")
    p.add_argument("--cache-dir", type=Path, default=Path("data/hf_cache"))
    p.add_argument("--split", type=str, default="train",
                   choices=["train", "validation", "test"])
    p.add_argument("--val-split", action="store_true",
                   help="Also evaluate on validation split after each epoch.")
    p.add_argument("--log-interval", type=int, default=50,
                   help="Log loss every N steps.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def build_collate_fn(processor: ViltProcessor, answer2id: dict):
    def collate(batch):
        images, questions, answers = [], [], []
        for item in batch:
            img = item["image"]
            qa = item["questions"][0]
            images.append(img)
            questions.append(qa["question"])
            answers.append(qa.get("answer", "").strip().lower())

        enc = processor(images, questions, padding="max_length", truncation=True, return_tensors="pt")
        labels = []
        for ans in answers:
            labels.append(answer2id.get(ans, -100))
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc
    return collate


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss, n_batches = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            if out.loss is not None:
                total_loss += out.loss.item()
                n_batches += 1
    model.train()
    return total_loss / max(n_batches, 1)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    print(f"Loading dataset split='{args.split}' from {args.cache_dir} ...")
    dataset = load_dataset("Dangindev/viet-cultural-vqa", split=args.split,
                           cache_dir=str(args.cache_dir))
    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    print(f"  {len(dataset)} training samples")

    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")

    # Build answer vocabulary
    answer_counter: Counter = Counter()
    for sample in dataset:
        for q in sample.get("questions", []):
            if q.get("answer"):
                answer_counter[q["answer"].strip().lower()] += 1

    common_answers = [ans for ans, _ in answer_counter.most_common(args.max_answers)]
    answer2id = {ans: idx for idx, ans in enumerate(common_answers)}
    id2answer = {idx: ans for ans, idx in answer2id.items()}
    print(f"  Answer vocabulary: {len(answer2id)} answers")

    model = ViltForQuestionAnswering.from_pretrained(
        "dandelin/vilt-b32-finetuned-vqa",
        num_labels=len(answer2id),
        id2label=id2answer,
        label2id=answer2id,
        ignore_mismatched_sizes=True,
    )
    model.to(device)
    model.train()

    collate_fn = build_collate_fn(processor, answer2id)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    val_loader = None
    if args.val_split:
        val_ds = load_dataset("Dangindev/viet-cultural-vqa", split="validation",
                              cache_dir=str(args.cache_dir))
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        running_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            running_loss += loss.item()

            if step % args.log_interval == 0:
                avg = running_loss / args.log_interval
                print(f"  Epoch {epoch+1}/{args.epochs}  step {step}  loss={avg:.4f}")
                running_loss = 0.0

        print(f"Epoch {epoch + 1} complete.")

        if val_loader:
            val_loss = evaluate(model, val_loader, device)
            print(f"  Validation loss: {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                _save(model, processor, answer2id, id2answer, args.output_dir / "best_model")
                print(f"  ✅ New best model saved to {args.output_dir / 'best_model'}")

    # Always save final model
    _save(model, processor, answer2id, id2answer, args.output_dir)
    print(f"Saved final model to {args.output_dir}")


def _save(model, processor, answer2id, id2answer, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    with (out_dir / "answer_vocab.json").open("w", encoding="utf-8") as f:
        json.dump({"answer2id": answer2id, "id2answer": id2answer}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
