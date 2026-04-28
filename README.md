# vnc-texture

Pattern extraction pipeline for building a clean Vietnamese decorative texture dataset from Viet-Cultural-VQA style metadata + images.

## What this does

- Enforces **pattern presence filtering first** (critical hard-stop).
- Skips food/non-pattern scenes and returns `No extractable pattern`.
- Uses metadata as weak text guidance for region proposal.
- Combines proposal + unsupervised texture clustering + mask refinement.
- Validates texture quality before exporting.
- Saves tileable texture, mask, and metadata JSONL.

## Pipeline (implemented)

1. Pattern presence filtering (`main_objects`, `materials`, `overall_description`, `cultural_context`)
2. Weakly-supervised region proposal (GroundingDINO if available, fallback otherwise)
3. Unsupervised segmentation (patch features + K-means)
4. Mask refinement (SAM if available, fallback morphology)
5. Texture extraction (masked tight crop)
6. Texture validation (edge density + repetition + signal)
7. Texture cleaning (intrinsic-like reflectance emphasis)
8. Texture normalization (square + seamless edge blending)
9. Output texture/mask/metadata

## Install

```bash
conda activate vnc
pip install -r requirements.txt
```

## Download dataset

```bash
conda activate vnc
python scripts/download_dataset.py
```

## Prepare QA pairs (optional)

```bash
conda activate vnc
python scripts/prepare_vqa_pairs.py --split train --output data/vqa_train.jsonl
```

## Train (baseline VQA)

```bash
conda activate vnc
python scripts/train_vqa.py --output-dir outputs/vqa_model --epochs 1 --max-samples 500
```

Notes:
- Training builds a top-K answer vocabulary (`answer_vocab.json`) from the split.
- The baseline uses the first QA per image for simplicity.

## Inference (baseline VQA)

```bash
conda activate vnc
python scripts/infer_vqa.py --model-dir outputs/vqa_model --image /path/to/image.jpg --question "Đây là gì?"
```

## Run

```bash
PYTHONPATH=src python -m vnc_texture.cli \
	--dataset-json /path/to/splits/train_data.json \
	--images-root /path/to/dataset/root \
	--output-dir outputs/textures \
	--output-meta outputs/pattern_metadata.jsonl \
	--output-size 256
```

## Run with config

```bash
PYTHONPATH=src python -m vnc_texture.run_config --config configs/sample_config.json
```

## Batch report + preview grid

```bash
PYTHONPATH=src python -m vnc_texture.batch_report \
	--dataset-json /path/to/splits/train_data.json \
	--images-root /path/to/dataset/root \
	--output-dir outputs/textures \
	--output-meta outputs/pattern_metadata.jsonl \
	--preview-grid outputs/preview_grid.png \
	--report-csv outputs/report.csv \
	--report-histogram outputs/report_histogram.png \
	--per-category-grid-dir outputs/preview_by_category \
	--per-group-grid-dir outputs/preview_by_group
```

## Batch report with config

```bash
PYTHONPATH=src python -m vnc_texture.batch_report_config --config configs/sample_config.json
```

## Category whitelist

```bash
PYTHONPATH=src python -m vnc_texture.batch_report \
	--dataset-json /path/to/splits/train_data.json \
	--images-root /path/to/dataset/root \
	--output-dir outputs/textures \
	--category-whitelist "kien_truc,trang_phuc,thu_cong_my_nghe"
```

## Notes

- Optional heavy models are auto-used only if installed and available:
	- GroundingDINO (step 2)
	- SAM (step 4)
- Strong motif samples will prefer GroundingDINO + SAM 2 if available.
- Optional installs are documented in `docs/optional_models.md`.
- Text metadata is used as weak guidance, never as ground truth.
- If no meaningful decorative motif is detected, the sample is skipped by design.

## Tests

```bash
PYTHONPATH=src pytest -q
```



bài toán của tôi là trích xuất đặc trưng hoạ tiết văn hóa từ ảnh (dùng dataset dataset viet-cultural-vqa) (ví dụ từ 1 bình gốm có họa tiết thì trích xuất được họa tiết từ ảnh bình gốm đó thành 1 ảnh mới). tập trung cho tôi phần trích xuất họa tiết. tìm tất cả các bài báo mới nhất về cách thực hiện (ưu tiên có code). môi trường hiện đang sử dụng là conda activate vnc