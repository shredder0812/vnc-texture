from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class PatternPresenceResult:
    has_pattern: bool
    score: float
    positives: list[str]
    negatives: list[str]
    prompts: list[str]
    reason: str


class PatternPresenceFilter:
    """Metadata-first gate to stop processing non-pattern images."""

    POSITIVE_OBJECT_HINTS = {
        "đồ gốm",
        "gốm",
        "trống đồng",
        "áo dài",
        "vải",
        "kiến trúc",
        "chạm khắc",
        "gạch",
        "hoa văn",
        "ornament",
        "motif",
        "texture",
    }

    POSITIVE_KEYWORDS = {
        "hoa văn",
        "họa tiết",
        "pattern",
        "motif",
        "ornament",
        "texture",
        "trang trí",
        "engraving",
        "carving",
        "khắc",
    }

    POSITIVE_MATERIALS = {
        "ceramic",
        "gốm",
        "fabric",
        "vải",
        "lụa",
        "wood",
        "gỗ",
        "wood carving",
        "metal",
        "đồng",
        "bronze",
        "engraving",
        "carved",
    }

    NEGATIVE_HINTS = {
        "bánh chưng",
        "nấu ăn",
        "nguyên liệu",
        "food",
        "ẩm thực",
        "rau",
        "thịt",
        "trái cây",
        "natural",
        "cây",
        "bầu trời",
        "mặt nước",
        "flat color",
        "màu trơn",
        "plain",
    }

    PROMPT_BY_HINT = {
        "gốm": "decorative pattern on ceramic surface",
        "đồ gốm": "decorative pattern on ceramic surface",
        "vải": "traditional Vietnamese fabric motif",
        "lụa": "traditional Vietnamese fabric motif",
        "áo dài": "traditional Vietnamese fabric motif",
        "chạm khắc": "ornamental carving",
        "kiến trúc": "ornamental carving on architecture",
        "trống đồng": "engraved bronze motif",
        "hoa văn": "traditional Vietnamese decorative pattern",
        "họa tiết": "traditional Vietnamese decorative pattern",
    }

    def evaluate(self, sample: dict[str, Any]) -> PatternPresenceResult:
        main_objects = self._to_text(sample.get("image_analysis", {}).get("main_objects", []))
        materials = self._to_text(
            sample.get("image_analysis", {}).get("visual_details", {}).get("materials", [])
        )
        overall_description = self._normalize(sample.get("image_analysis", {}).get("overall_description", ""))
        cultural_context = self._normalize(self._flatten(sample.get("cultural_context", {})))

        joined = " ".join([main_objects, materials, overall_description, cultural_context]).strip()

        positives = sorted(self._find_hits(joined, self.POSITIVE_OBJECT_HINTS | self.POSITIVE_KEYWORDS))
        material_hits = sorted(self._find_hits(materials, self.POSITIVE_MATERIALS))
        positives.extend([f"material:{m}" for m in material_hits])
        negatives = sorted(self._find_hits(joined, self.NEGATIVE_HINTS))

        score = float(len(positives) * 1.4 - len(negatives) * 1.8)
        has_pattern = score >= 1.0 and len(positives) >= 1

        prompts = self._build_prompts(positives)
        reason = (
            "Pattern indicators found in metadata"
            if has_pattern
            else "No extractable pattern"
        )

        return PatternPresenceResult(
            has_pattern=has_pattern,
            score=score,
            positives=positives,
            negatives=negatives,
            prompts=prompts,
            reason=reason,
        )

    def _build_prompts(self, positive_hits: list[str]) -> list[str]:
        prompts: list[str] = []
        for hit in positive_hits:
            raw_hit = hit.replace("material:", "")
            for key, prompt in self.PROMPT_BY_HINT.items():
                if key in raw_hit and prompt not in prompts:
                    prompts.append(prompt)

        if not prompts:
            prompts.append("traditional Vietnamese decorative pattern")
        return prompts

    @staticmethod
    def _find_hits(text: str, lexicon: set[str]) -> set[str]:
        normalized = text.lower()
        return {token for token in lexicon if token in normalized}

    @staticmethod
    def _to_text(value: Any) -> str:
        if isinstance(value, list):
            return " ".join(PatternPresenceFilter._normalize(str(v)) for v in value)
        return PatternPresenceFilter._normalize(str(value))

    @staticmethod
    def _flatten(value: Any) -> str:
        if isinstance(value, dict):
            return " ".join(PatternPresenceFilter._flatten(v) for v in value.values())
        if isinstance(value, list):
            return " ".join(PatternPresenceFilter._flatten(v) for v in value)
        return str(value)

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().split())
