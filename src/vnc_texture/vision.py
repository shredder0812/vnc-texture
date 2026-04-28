from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans


# ──────────────────────────────────────────────────────────────────────────────
# Data types
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TextureCandidate:
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    repeat_score: float


# ──────────────────────────────────────────────────────────────────────────────
# Region Proposal: local GroundingDINO with Laplacian fallback
# ──────────────────────────────────────────────────────────────────────────────

class GroundingRegionProposer:
    """Weakly-supervised region proposal.

    Priority:
      1. Local GroundingDINO (from ``GroundingDINO/`` folder) when
         ``gdino_config`` and ``gdino_checkpoint`` are provided and the
         ``groundingdino`` package is installed.
      2. Laplacian-gradient fallback (no model required).
    """

    def __init__(
        self,
        gdino_config: str | None = None,
        gdino_checkpoint: str | None = None,
        device: str = "cpu",
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> None:
        self._model = None
        self._box_threshold = box_threshold
        self._text_threshold = text_threshold

        if gdino_config and gdino_checkpoint:
            try:
                from .model_utils import load_groundingdino  # local import
                self._model = load_groundingdino(gdino_config, gdino_checkpoint, device=device)
                print(f"[GroundingDINO] Loaded from {gdino_checkpoint}")
            except Exception as exc:
                print(f"[GroundingDINO] Could not load model ({exc}). Using fallback.")
                self._model = None

    def propose(
        self,
        image: Image.Image,
        prompts: list[str],
        use_grounding: bool = True,
    ) -> list[tuple[int, int, int, int]]:
        if self._model is not None and use_grounding:
            boxes = self._propose_local_gdino(image, prompts)
            if boxes:
                return boxes
        return self._fallback_propose(image)

    def _propose_local_gdino(
        self,
        image: Image.Image,
        prompts: list[str],
    ) -> list[tuple[int, int, int, int]]:
        try:
            from .model_utils import groundingdino_predict
            return groundingdino_predict(
                self._model,
                image,
                prompts,
                box_threshold=self._box_threshold,
                text_threshold=self._text_threshold,
            )
        except Exception as exc:
            print(f"[GroundingDINO] predict failed ({exc}). Using fallback.")
            return []

    @staticmethod
    def _fallback_propose(image: Image.Image) -> list[tuple[int, int, int, int]]:
        arr = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        grad = cv2.Laplacian(gray, cv2.CV_32F)
        grad_abs = np.abs(grad)
        thresh = np.percentile(grad_abs, 85)
        texture_map = (grad_abs >= thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(texture_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, int, int, int]] = []
        h, w = gray.shape
        min_area = (h * w) * 0.03
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw * bh < min_area:
                continue
            boxes.append((x, y, x + bw, y + bh))
        return boxes[:6]


# ──────────────────────────────────────────────────────────────────────────────
# Unsupervised Pattern Segmentation (K-means on patch features)
# ──────────────────────────────────────────────────────────────────────────────

class UnsupervisedPatternSegmenter:
    def __init__(self, patch_size: int = 14, n_clusters: int = 4) -> None:
        self.patch_size = patch_size
        self.n_clusters = n_clusters

    def segment(self, image: Image.Image) -> list[TextureCandidate]:
        arr = np.array(image.convert("RGB"))
        features, grid = self._extract_patch_features(arr)
        if len(features) < self.n_clusters:
            return []

        labels = KMeans(n_clusters=self.n_clusters, random_state=42, n_init="auto").fit_predict(features)
        patch_mask = labels.reshape(grid)

        candidates: list[TextureCandidate] = []
        for cluster_id in range(self.n_clusters):
            binary = (patch_mask == cluster_id).astype(np.uint8)
            upsampled = cv2.resize(
                binary,
                (arr.shape[1], arr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            if upsampled.sum() < arr.shape[0] * arr.shape[1] * 0.02:
                continue
            repeat_score = self._repetition_score(arr, upsampled)
            if repeat_score < 0.15:
                continue
            bbox = self._mask_bbox(upsampled)
            candidates.append(
                TextureCandidate(mask=upsampled.astype(bool), bbox=bbox, repeat_score=repeat_score)
            )

        return sorted(candidates, key=lambda item: item.repeat_score, reverse=True)

    def _extract_patch_features(self, rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        h, w, _ = rgb.shape
        ph = h // self.patch_size
        pw = w // self.patch_size
        rgb = rgb[: ph * self.patch_size, : pw * self.patch_size]
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        feats = []
        for iy in range(ph):
            for ix in range(pw):
                y1, y2 = iy * self.patch_size, (iy + 1) * self.patch_size
                x1, x2 = ix * self.patch_size, (ix + 1) * self.patch_size
                patch_lab = lab[y1:y2, x1:x2]
                patch_gray = gray[y1:y2, x1:x2]
                mean = patch_lab.mean(axis=(0, 1))
                std = patch_lab.std(axis=(0, 1))
                gx = cv2.Sobel(patch_gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(patch_gray, cv2.CV_32F, 0, 1, ksize=3)
                grad_mean = np.mean(np.sqrt(gx**2 + gy**2))
                feats.append(np.concatenate([mean, std, [grad_mean]], axis=0))
        return np.asarray(feats, dtype=np.float32), (ph, pw)

    @staticmethod
    def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
        ys, xs = np.where(mask > 0)
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    @staticmethod
    def _repetition_score(rgb: np.ndarray, mask: np.ndarray) -> float:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        roi = gray * (mask > 0)
        roi = roi.astype(np.float32)
        if roi.sum() == 0:
            return 0.0

        f = np.fft.fft2(roi)
        p = np.abs(f) ** 2
        ac = np.fft.ifft2(p).real
        ac = np.fft.fftshift(ac)
        cy, cx = ac.shape[0] // 2, ac.shape[1] // 2
        peak = ac[cy, cx] + 1e-6
        ring = ac[max(cy - 6, 0) : cy + 7, max(cx - 6, 0) : cx + 7]
        sidelobe = (ring.sum() - ac[cy, cx]) / max(ring.size - 1, 1)
        return float(max(0.0, min(1.0, sidelobe / peak * 4.0)))


# ──────────────────────────────────────────────────────────────────────────────
# Mask Refinement: SAM2 (local) with morphological fallback
# ──────────────────────────────────────────────────────────────────────────────

class MaskRefiner:
    """Combine boxes + clusters then optionally refine with local SAM2.

    SAM2 is attempted first when ``prefer_sam2=True`` and a predictor is
    available.  Falls back to morphological closing otherwise.
    """

    def __init__(
        self,
        sam2_checkpoint: str | None = None,
        sam2_config: str = "sam2_hiera_s",
        device: str = "cpu",
    ) -> None:
        self._sam2_predictor = None

        if sam2_checkpoint:
            try:
                from .model_utils import load_sam2_predictor
                self._sam2_predictor = load_sam2_predictor(
                    sam2_checkpoint, sam2_config, device=device
                )
                print(f"[SAM2] Loaded from {sam2_checkpoint}")
            except Exception as exc:
                print(f"[SAM2] Could not load model ({exc}). Using morphological fallback.")
                self._sam2_predictor = None

    def refine(
        self,
        image: Image.Image,
        boxes: list[tuple[int, int, int, int]],
        candidate_masks: list[np.ndarray],
        prefer_sam2: bool = False,
    ) -> np.ndarray:
        h, w = image.height, image.width
        combined = np.zeros((h, w), dtype=np.uint8)

        for box in boxes:
            x1, y1, x2, y2 = box
            combined[y1:y2, x1:x2] = 1

        for mask in candidate_masks:
            combined = np.maximum(combined, mask.astype(np.uint8))

        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        if prefer_sam2 and self._sam2_predictor is not None:
            return self._refine_sam2(image, boxes, combined)

        return combined.astype(bool)

    def _refine_sam2(
        self,
        image: Image.Image,
        boxes: list[tuple[int, int, int, int]],
        combined: np.ndarray,
    ) -> np.ndarray:
        if self._sam2_predictor is None:
            return combined.astype(bool)

        import torch
        import numpy as np

        arr = np.array(image.convert("RGB"))
        try:
            self._sam2_predictor.set_image(arr)
        except Exception as exc:
            print(f"[SAM2] set_image failed ({exc}).")
            return combined.astype(bool)

        best_mask = combined.astype(bool)
        for box in boxes[:3]:
            x1, y1, x2, y2 = box
            box_np = np.array([[x1, y1, x2, y2]], dtype=np.float32)
            try:
                masks, scores, _ = self._sam2_predictor.predict(
                    box=box_np,
                    multimask_output=True,
                )
                idx = int(np.argmax(scores))
                best_mask = np.logical_or(best_mask, masks[idx])
            except Exception as exc:
                print(f"[SAM2] predict failed for box {box}: {exc}")
                continue

        return best_mask


# ──────────────────────────────────────────────────────────────────────────────
# Texture helpers
# ──────────────────────────────────────────────────────────────────────────────

def build_preview_grid(
    texture_paths: list[str],
    output_path: str,
    columns: int = 6,
    thumb_size: int = 128,
) -> None:
    if not texture_paths:
        return

    images = []
    for path in texture_paths:
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            continue
        images.append(img.resize((thumb_size, thumb_size)))

    if not images:
        return

    cols = max(1, columns)
    rows = (len(images) + cols - 1) // cols
    grid = Image.new("RGB", (cols * thumb_size, rows * thumb_size), (20, 20, 20))

    for idx, img in enumerate(images):
        x = (idx % cols) * thumb_size
        y = (idx // cols) * thumb_size
        grid.paste(img, (x, y))

    grid.save(output_path)


def extract_texture_region(image: Image.Image, mask: np.ndarray) -> tuple[Image.Image, Image.Image]:
    arr = np.array(image.convert("RGB"))
    mask_u8 = (mask > 0).astype(np.uint8)
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        empty = Image.new("RGB", (1, 1), (0, 0, 0))
        return empty, Image.fromarray(mask_u8 * 255)

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())

    crop = arr[y1 : y2 + 1, x1 : x2 + 1]
    crop_mask = mask_u8[y1 : y2 + 1, x1 : x2 + 1]
    isolated = crop.copy()
    isolated[crop_mask == 0] = 0

    return Image.fromarray(isolated), Image.fromarray(crop_mask * 255)


def validate_texture(texture_img: Image.Image, mask_img: Image.Image) -> tuple[bool, dict[str, float]]:
    texture = np.array(texture_img.convert("RGB"))
    mask = np.array(mask_img.convert("L")) > 0

    if mask.sum() < 100:
        return False, {"edge_density": 0.0, "repeat_score": 0.0, "signal_ratio": 0.0}

    gray = cv2.cvtColor(texture, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160) > 0
    edge_density = float(edges[mask].mean()) if mask.any() else 0.0

    signal_ratio = float(np.std(gray[mask]) / (np.std(gray) + 1e-6))

    f = np.fft.fft2(gray.astype(np.float32) * mask.astype(np.float32))
    p = np.abs(f) ** 2
    ac = np.fft.ifft2(p).real
    ac = np.fft.fftshift(ac)
    cy, cx = ac.shape[0] // 2, ac.shape[1] // 2
    center = ac[cy, cx] + 1e-6
    neighborhood = ac[max(0, cy - 8) : cy + 9, max(0, cx - 8) : cx + 9]
    sidelobe = float((neighborhood.sum() - center) / max(neighborhood.size - 1, 1))
    repeat_score = max(0.0, min(1.0, sidelobe / center * 4.0))

    valid = edge_density >= 0.04 and repeat_score >= 0.12 and signal_ratio >= 0.35
    metrics = {
        "edge_density": edge_density,
        "repeat_score": repeat_score,
        "signal_ratio": signal_ratio,
    }
    return valid, metrics


def clean_texture(texture_img: Image.Image) -> Image.Image:
    arr = np.array(texture_img.convert("RGB"))
    arr = cv2.bilateralFilter(arr, d=5, sigmaColor=30, sigmaSpace=30)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32) + 1.0
    shading = cv2.GaussianBlur(gray, (0, 0), sigmaX=11, sigmaY=11) + 1.0
    reflectance = np.clip(gray / shading * 128.0, 0, 255).astype(np.uint8)

    refl_rgb = cv2.cvtColor(reflectance, cv2.COLOR_GRAY2RGB)
    blended = cv2.addWeighted(arr, 0.6, refl_rgb, 0.4, 0)
    return Image.fromarray(blended)


def make_tileable(texture_img: Image.Image, out_size: int = 256) -> Image.Image:
    arr = np.array(texture_img.convert("RGB"))
    h, w, _ = arr.shape
    side = min(h, w)
    y1 = max(0, (h - side) // 2)
    x1 = max(0, (w - side) // 2)
    square = arr[y1 : y1 + side, x1 : x1 + side]
    square = cv2.resize(square, (out_size, out_size), interpolation=cv2.INTER_CUBIC)

    blend = square.copy().astype(np.float32)
    alpha = 0.08

    blend[: int(out_size * alpha), :, :] = (
        blend[: int(out_size * alpha), :, :] * 0.5
        + blend[-int(out_size * alpha) :, :, :] * 0.5
    )
    blend[:, : int(out_size * alpha), :] = (
        blend[:, : int(out_size * alpha), :] * 0.5
        + blend[:, -int(out_size * alpha) :, :] * 0.5
    )

    return Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8))
