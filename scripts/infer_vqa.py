"""
infer_vqa.py – Run VQA inference on a single image or a batch.

Usage (single image):
  conda activate vnc
  python scripts/infer_vqa.py \\
    --model-dir outputs/vqa_model \\
    --image /path/to/image.jpg \\
    --question "Đây là gì?" \\
    --top-k 5

Usage (batch from JSONL):
  python scripts/infer_vqa.py \\
    --model-dir outputs/vqa_model \\
    --batch-jsonl data/batch_queries.jsonl \\
    --output-json outputs/vqa_results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import ViltForQuestionAnswering, ViltProcessor  # type: ignore


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run VQA inference on one image or a batch.")
    p.add_argument("--model-dir", type=Path, required=True,
                   help="Directory of saved VQA model (from train_vqa.py).")
    p.add_argument("--image", type=Path, default=None,
                   help="Single image path.")
    p.add_argument("--question", type=str, default=None,
                   help="Question string (single-image mode).")
    p.add_argument("--batch-jsonl", type=Path, default=None,
                   help="JSONL file with {'image': ..., 'question': ...} per line.")
    p.add_argument("--output-json", type=Path, default=None,
                   help="Save all results to this JSON file.")
    p.add_argument("--top-k", type=int, default=1,
                   help="Return top-K answers with confidence scores.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_model(model_dir: Path, device: torch.device):
    processor = ViltProcessor.from_pretrained(model_dir)
    model = ViltForQuestionAnswering.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    id2answer: dict[int, str] = {}
    vocab_path = model_dir / "answer_vocab.json"
    if vocab_path.exists():
        with vocab_path.open("r", encoding="utf-8") as f:
            vocab = json.load(f)
            id2answer = {int(k): v for k, v in vocab.get("id2answer", {}).items()}

    return processor, model, id2answer


def infer_one(processor, model, id2answer, image_path: Path, question: str, top_k: int, device):
    image = Image.open(image_path).convert("RGB")
    enc = processor(image, question, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(**enc)

    logits = outputs.logits[0]
    probs = torch.softmax(logits, dim=-1)
    top_ids = probs.topk(min(top_k, len(probs))).indices.tolist()
    top_probs = probs.topk(min(top_k, len(probs))).values.tolist()

    results = []
    for idx, prob in zip(top_ids, top_probs):
        answer = id2answer.get(idx, f"id_{idx}")
        results.append({"answer": answer, "confidence": round(float(prob), 4)})
    return results


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    processor, model, id2answer = load_model(args.model_dir, device)

    all_results = []

    # ── Single image mode ──────────────────────────────────────────────────
    if args.image and args.question:
        preds = infer_one(processor, model, id2answer, args.image, args.question, args.top_k, device)
        print(f"Question : {args.question}")
        print(f"Image    : {args.image}")
        for rank, p in enumerate(preds, 1):
            print(f"  [{rank}] {p['answer']!r}  (confidence: {p['confidence']:.2%})")
        all_results.append({"image": str(args.image), "question": args.question, "predictions": preds})

    # ── Batch mode ─────────────────────────────────────────────────────────
    elif args.batch_jsonl:
        with args.batch_jsonl.open("r", encoding="utf-8") as f:
            queries = [json.loads(line) for line in f if line.strip()]

        for q in queries:
            image_path = Path(q["image"])
            question = q["question"]
            try:
                preds = infer_one(processor, model, id2answer, image_path, question, args.top_k, device)
                print(f"[OK] {image_path.name}: {preds[0]['answer']!r}")
            except Exception as exc:
                preds = [{"answer": "error", "confidence": 0.0, "error": str(exc)}]
                print(f"[ERR] {image_path.name}: {exc}")
            all_results.append({"image": str(image_path), "question": question, "predictions": preds})

    else:
        print("Provide --image + --question for single inference, or --batch-jsonl for batch mode.")
        raise SystemExit(1)

    # ── Save results ───────────────────────────────────────────────────────
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved → {args.output_json}")


if __name__ == "__main__":
    main()
