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
pip install -r requirements.txt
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

## Notes

- Optional heavy models are auto-used only if installed and available:
	- GroundingDINO (step 2)
	- SAM (step 4)
- Text metadata is used as weak guidance, never as ground truth.
- If no meaningful decorative motif is detected, the sample is skipped by design.

## Tests

```bash
PYTHONPATH=src pytest -q
```



bài toán của tôi là trích xuất đặc trưng hoạ tiết văn hóa từ ảnh (dùng dataset dataset viet-cultural-vqa) (ví dụ từ 1 bình gốm có họa tiết thì trích xuất được họa tiết từ ảnh bình gốm đó thành 1 ảnh mới). tập trung cho tôi phần trích xuất họa tiết. tìm tất cả các bài báo mới nhất về cách thực hiện (ưu tiên có code). môi trường hiện đang sử dụng là conda activate vnc