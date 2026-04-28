from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .filtering import PatternPresenceFilter
from .vision import (
    GroundingRegionProposer,
    MaskRefiner,
    UnsupervisedPatternSegmenter,
    clean_texture,
    extract_texture_region,
    make_tileable,
    validate_texture,
)


@dataclass
class PipelineConfig:
    output_size: int = 256
    strong_motif_score_threshold: float = 2.0
    prefer_grounding_on_strong: bool = True
    prefer_sam2_on_strong: bool = True

    # ── local model paths (optional) ──────────────────────────────────────────
    # If None, the respective model is disabled and the fallback is used.
    gdino_config: str | None = None
    gdino_checkpoint: str | None = None
    sam2_checkpoint: str | None = None
    sam2_config: str = "sam2_hiera_s"
    device: str = "cpu"


class PatternExtractionPipeline:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.filter = PatternPresenceFilter()
        self.proposer = GroundingRegionProposer(
            gdino_config=self.config.gdino_config,
            gdino_checkpoint=self.config.gdino_checkpoint,
            device=self.config.device,
        )
        self.segmenter = UnsupervisedPatternSegmenter()
        self.refiner = MaskRefiner(
            sam2_checkpoint=self.config.sam2_checkpoint,
            sam2_config=self.config.sam2_config,
            device=self.config.device,
        )

    def process_sample(
        self,
        sample: dict[str, Any],
        image_path: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        image_id = sample.get("image_id", image_path.stem)
        output_dir.mkdir(parents=True, exist_ok=True)

        presence = self.filter.evaluate(sample)
        if not presence.has_pattern:
            return {
                "image_id": image_id,
                "status": "No extractable pattern",
                "pattern_type": None,
                "positives": presence.positives,
                "negatives": presence.negatives,
                "score": presence.score,
            }

        image = Image.open(image_path).convert("RGB")

        strong_motif = presence.score >= self.config.strong_motif_score_threshold
        use_grounding = self.config.prefer_grounding_on_strong and strong_motif
        boxes = self.proposer.propose(image, presence.prompts, use_grounding=use_grounding)
        clusters = self.segmenter.segment(image)
        cluster_masks = [candidate.mask for candidate in clusters[:4]]

        refined_mask = self.refiner.refine(
            image,
            boxes,
            cluster_masks,
            prefer_sam2=self.config.prefer_sam2_on_strong and strong_motif,
        )
        texture, mask = extract_texture_region(image, refined_mask)

        is_valid, metrics = validate_texture(texture, mask)
        if not is_valid:
            return {
                "image_id": image_id,
                "status": "No extractable pattern",
                "pattern_type": None,
                "positives": presence.positives,
                "negatives": presence.negatives,
                "score": presence.score,
                "validation": metrics,
            }

        cleaned = clean_texture(texture)
        tileable = make_tileable(cleaned, out_size=self.config.output_size)

        texture_name = f"{image_id}_texture.png"
        mask_name = f"{image_id}_mask.png"
        texture_path = output_dir / texture_name
        mask_path = output_dir / mask_name

        tileable.save(texture_path)
        mask.save(mask_path)

        pattern_type = self._infer_pattern_type(presence.positives)
        category = sample.get("category") or sample.get("cultural_context", {}).get("cultural_category")
        return {
            "image_id": image_id,
            "status": "extracted",
            "pattern_type": pattern_type,
            "category": category,
            "texture_path": str(texture_path),
            "mask_path": str(mask_path),
            "guidance_prompts": presence.prompts,
            "positives": presence.positives,
            "negatives": presence.negatives,
            "score": presence.score,
            "validation": metrics,
        }

    @staticmethod
    def _infer_pattern_type(positives: list[str]) -> str:
        joined = " ".join(positives)
        if "gốm" in joined or "ceramic" in joined:
            return "ceramic_motif"
        if "vải" in joined or "áo dài" in joined or "lụa" in joined:
            return "fabric_pattern"
        if "chạm khắc" in joined or "khắc" in joined:
            return "carved_ornament"
        return "decorative_pattern"


def process_dataset_json(
    dataset_json: Path,
    images_root: Path,
    output_dir: Path,
    output_meta: Path,
    config: PipelineConfig | None = None,
    max_samples: int | None = None,
    category_whitelist: list[str] | None = None,
) -> list[dict[str, Any]]:
    with dataset_json.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if isinstance(records, dict):
        for key in ("data", "samples", "records"):
            if key in records and isinstance(records[key], list):
                records = records[key]
                break

    if not isinstance(records, list):
        raise ValueError("Dataset JSON must be a list of samples or dict with 'data/samples/records'.")

    # Apply optional category whitelist
    if category_whitelist:
        wl = {c.lower() for c in category_whitelist}
        records = [
            r for r in records
            if str(r.get("category", "")).lower() in wl
        ]

    pipeline = PatternExtractionPipeline(config=config)
    results: list[dict[str, Any]] = []

    if max_samples is not None:
        records = records[: int(max_samples)]

    for sample in records:
        image_rel = sample.get("image_path")
        if not image_rel:
            results.append(
                {
                    "image_id": sample.get("image_id", "unknown"),
                    "status": "No extractable pattern",
                    "pattern_type": None,
                    "reason": "Missing image_path",
                }
            )
            continue

        image_path = images_root / image_rel
        if not image_path.exists():
            results.append(
                {
                    "image_id": sample.get("image_id", Path(image_rel).stem),
                    "status": "No extractable pattern",
                    "pattern_type": None,
                    "reason": "Image file not found",
                }
            )
            continue

        try:
            result = pipeline.process_sample(sample, image_path=image_path, output_dir=output_dir)
        except Exception as exc:
            result = {
                "image_id": sample.get("image_id", Path(image_rel).stem),
                "status": "No extractable pattern",
                "pattern_type": None,
                "reason": f"Processing error: {exc}",
            }
        results.append(result)

    output_meta.parent.mkdir(parents=True, exist_ok=True)
    with output_meta.open("w", encoding="utf-8") as file:
        for item in results:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    return results
