from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import importlib

import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans


@dataclass
class TextureCandidate:
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    repeat_score: float


class GroundingRegionProposer:
    """Weakly-supervised proposal with optional GroundingDINO backend."""

    def __init__(self) -> None:
        self._backend = None
        try:
            transformers = importlib.import_module("transformers")
            AutoModelForZeroShotObjectDetection = getattr(
                transformers, "AutoModelForZeroShotObjectDetection"
            )
            AutoProcessor = getattr(transformers, "AutoProcessor")

            model_id = "IDEA-Research/grounding-dino-base"
            self._processor = AutoProcessor.from_pretrained(model_id)
            self._backend = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        except Exception:
            self._backend = None

    def propose(self, image: Image.Image, prompts: list[str], min_conf: float = 0.2) -> list[tuple[int, int, int, int]]:
        if self._backend is not None:
            return self._propose_grounding_dino(image, prompts, min_conf)
        return self._fallback_propose(image)

    def _propose_grounding_dino(
        self,
        image: Image.Image,
        prompts: list[str],
        min_conf: float,
    ) -> list[tuple[int, int, int, int]]:
        import torch

        text = ". ".join(prompts)
        inputs = self._processor(images=image, text=text, return_tensors="pt")
        with torch.no_grad():
            outputs = self._backend(**inputs)

        target_sizes = torch.tensor([image.size[::-1]])
        detections = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=min_conf,
            text_threshold=min_conf,
            target_sizes=target_sizes,
        )

        boxes = []
        for box in detections[0]["boxes"].cpu().numpy().astype(int):
            x1, y1, x2, y2 = map(int, box.tolist())
            boxes.append((x1, y1, x2, y2))
        return boxes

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


class MaskRefiner:
    """Combine boxes + clusters and optionally refine with SAM."""

    def __init__(self) -> None:
        self._sam_predictor = None
        try:
            segment_anything = importlib.import_module("segment_anything")
            SamPredictor = getattr(segment_anything, "SamPredictor")
            sam_model_registry = getattr(segment_anything, "sam_model_registry")

            model = sam_model_registry["vit_b"](checkpoint="sam_vit_b_01ec64.pth")
            self._sam_predictor = SamPredictor(model)
        except Exception:
            self._sam_predictor = None

    def refine(
        self,
        image: Image.Image,
        boxes: list[tuple[int, int, int, int]],
        candidate_masks: list[np.ndarray],
    ) -> np.ndarray:
        h, w = image.height, image.width
        combined = np.zeros((h, w), dtype=np.uint8)

        for box in boxes:
            x1, y1, x2, y2 = box
            combined[y1:y2, x1:x2] = 1

        for mask in candidate_masks:
            combined = np.maximum(combined, mask.astype(np.uint8))

        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        if self._sam_predictor is None:
            return combined.astype(bool)

        arr = np.array(image.convert("RGB"))
        self._sam_predictor.set_image(arr)
        best_mask = combined.astype(bool)

        for box in boxes[:3]:
            x1, y1, x2, y2 = box
            box_np = np.array([x1, y1, x2, y2])
            masks, scores, _ = self._sam_predictor.predict(box=box_np, multimask_output=True)
            idx = int(np.argmax(scores))
            best_mask = np.logical_or(best_mask, masks[idx])

        return best_mask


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
