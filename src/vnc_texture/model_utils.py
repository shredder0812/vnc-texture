"""
model_utils.py – helpers to load local GroundingDINO and SAM2 models.

Both loaders are lazy: they only fail at call-time, not at import-time.
The caller should wrap in try/except and fall back to the CPU alternative.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# GroundingDINO (local package from GroundingDINO/ folder)
# ──────────────────────────────────────────────────────────────────────────────

def load_groundingdino(
    config_path: str | Path,
    checkpoint_path: str | Path,
    device: str = "cuda",
) -> Any:
    """Load GroundingDINO from the *local* groundingdino package.

    Returns the model object (ready for ``groundingdino.util.inference.predict``).
    Raises ``ImportError`` if the package is not installed or checkpoint missing.
    """
    config_path = Path(config_path)
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"GroundingDINO checkpoint not found: {checkpoint_path}\n"
            "Run:  bash scripts/download_checkpoints.sh"
        )

    try:
        from groundingdino.util.inference import load_model  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "groundingdino package not found. "
            "Run:  bash scripts/setup_env.sh"
        ) from exc

    model = load_model(str(config_path), str(checkpoint_path), device=device)
    return model


def groundingdino_predict(
    model: Any,
    image_pil: Any,  # PIL.Image
    prompts: list[str],
    box_threshold: float = 0.25,
    text_threshold: float = 0.20,
) -> list[tuple[int, int, int, int]]:
    """Run GroundingDINO prediction and return boxes as (x1,y1,x2,y2) int tuples."""
    import numpy as np
    import torch
    from PIL import Image  # noqa: F401

    try:
        from groundingdino.util.inference import predict  # type: ignore
        import groundingdino.datasets.transforms as T  # type: ignore
    except ImportError:
        return []

    # Build transform consistent with GroundingDINO demo
    transform = T.Compose(
        [
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    caption = ". ".join(prompts).lower().strip()
    if not caption.endswith("."):
        caption += "."

    image_transformed, _ = transform(image_pil, None)

    boxes, logits, phrases = predict(
        model=model,
        image=image_transformed,
        caption=caption,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
    )

    # boxes are cx,cy,w,h (normalised) → convert to x1,y1,x2,y2 absolute pixels
    W, H = image_pil.size
    result: list[tuple[int, int, int, int]] = []
    for box in boxes.cpu().numpy():
        cx, cy, bw, bh = box
        x1 = int((cx - bw / 2) * W)
        y1 = int((cy - bh / 2) * H)
        x2 = int((cx + bw / 2) * W)
        y2 = int((cy + bh / 2) * H)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 > x1 and y2 > y1:
            result.append((x1, y1, x2, y2))

    return result


# ──────────────────────────────────────────────────────────────────────────────
# SAM2 (local package from sam2/ folder)
# ──────────────────────────────────────────────────────────────────────────────

# Map short config names to the hydra config yaml names used by SAM2
SAM2_CONFIG_MAP: dict[str, str] = {
    "sam2_hiera_t": "sam2.1_hiera_t.yaml",
    "sam2_hiera_tiny": "sam2.1_hiera_t.yaml",
    "sam2_hiera_s": "sam2.1_hiera_s.yaml",
    "sam2_hiera_small": "sam2.1_hiera_s.yaml",
    "sam2_hiera_b+": "sam2.1_hiera_b+.yaml",
    "sam2_hiera_b_plus": "sam2.1_hiera_b+.yaml",
    "sam2_hiera_l": "sam2.1_hiera_l.yaml",
    "sam2_hiera_large": "sam2.1_hiera_l.yaml",
}


def load_sam2_predictor(
    checkpoint_path: str | Path,
    config_name: str = "sam2_hiera_s",
    device: str = "cuda",
) -> Any:
    """Load SAM2 image predictor from the *local* sam2 package.

    ``config_name`` can be a short alias (e.g. ``'sam2_hiera_s'``) or a full
    yaml name (e.g. ``'sam2.1_hiera_s.yaml'``).

    Returns a ``SAM2ImagePredictor`` instance or raises on failure.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"SAM2 checkpoint not found: {checkpoint_path}\n"
            "Run:  bash scripts/download_checkpoints.sh"
        )

    # Resolve short alias
    config_yaml = SAM2_CONFIG_MAP.get(config_name, config_name)
    if not config_yaml.endswith(".yaml"):
        config_yaml += ".yaml"

    try:
        from sam2.build_sam import build_sam2  # type: ignore
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "sam2 package not found. Run:  bash scripts/setup_env.sh"
        ) from exc

    model = build_sam2(config_yaml, str(checkpoint_path), device=device)
    predictor = SAM2ImagePredictor(model)
    return predictor
