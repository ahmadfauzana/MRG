"""
Normal-calibrated component-aligned matching for SceneVAD.

This branch is intentionally different from generic component saliency:
- It compares query components only against normal components with similar
  geometry/position/color descriptors.
- It calibrates raw component residuals using normal-vs-normal leave-one-out
  residuals, so normal texture/color variation is not treated as anomaly.
- It returns both an image-level calibrated component score and a spatial map.

The module is category-agnostic. It is most useful for multi-component or
thin-object MVTec/VisA classes where global patch-NN can match an abnormal
patch to a visually similar normal patch from the wrong object part.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, List, Dict
import math
import numpy as np
import cv2


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _safe_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8)


def _resize_mask(mask: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    H, W = hw
    m = np.asarray(mask)
    if m.shape[:2] != (H, W):
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    return m.astype(bool)


def _foreground_fallback(image: np.ndarray) -> list[np.ndarray]:
    """Simple object mask fallback for lean/noisy segmentation modes."""
    img = np.asarray(image)
    if img.ndim == 2:
        gray = img.astype(np.uint8)
    else:
        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    # Prefer non-background regions. Handles both bright and dark backgrounds.
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    try:
        _, th1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, th2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        cand = []
        for th in (th1, th2):
            ratio = float((th > 0).mean())
            if 0.03 <= ratio <= 0.85:
                cand.append(th > 0)
        if not cand:
            return []
        m = min(cand, key=lambda z: abs(float(z.mean()) - 0.35))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k, iterations=1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2).astype(bool)
        return [m]
    except Exception:
        return []


def _clean_masks(masks: Sequence[np.ndarray] | None, image_shape: Tuple[int, int],
                 min_area_frac: float = 0.002, max_area_frac: float = 0.85,
                 max_masks: int = 12) -> list[np.ndarray]:
    H, W = image_shape
    out: list[np.ndarray] = []
    for m in masks or []:
        if m is None:
            continue
        mm = _resize_mask(m, (H, W))
        area = float(mm.mean())
        if area < min_area_frac or area > max_area_frac:
            continue
        # Remove tiny speckles while preserving small defects/components.
        try:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mm = cv2.morphologyEx(mm.astype(np.uint8), cv2.MORPH_OPEN, k, iterations=1).astype(bool)
        except Exception:
            pass
        if mm.any():
            out.append(mm)
    # Remove near-duplicates; keep larger masks first.
    out = sorted(out, key=lambda z: int(z.sum()), reverse=True)
    keep: list[np.ndarray] = []
    for m in out:
        duplicate = False
        for km in keep:
            inter = float((m & km).sum())
            union = float((m | km).sum()) + 1e-8
            if inter / union > 0.85:
                duplicate = True
                break
        if not duplicate:
            keep.append(m)
        if len(keep) >= max_masks:
            break
    return keep


def _mask_to_patch(mask: np.ndarray, grid_hw: Tuple[int, int]) -> np.ndarray:
    H, W = grid_hw
    pm = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    return pm


def _descriptor(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    H, W = mask.shape[:2]
    ys, xs = np.where(mask)
    if ys.size == 0:
        return np.zeros(10, np.float32)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    area = float(mask.mean())
    cx = float(xs.mean() / max(W - 1, 1))
    cy = float(ys.mean() / max(H - 1, 1))
    bw = float((x1 - x0) / max(W, 1))
    bh = float((y1 - y0) / max(H, 1))
    aspect = float(np.log((bw + 1e-6) / (bh + 1e-6)))
    fill = float(mask[y0:y1, x0:x1].mean())
    try:
        lab = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        vals = lab[mask]
        mean_lab = vals.mean(0) / np.array([255.0, 255.0, 255.0], np.float32)
        std_l = np.array([vals[:, 0].std() / 255.0], np.float32)
    except Exception:
        mean_lab = np.zeros(3, np.float32)
        std_l = np.zeros(1, np.float32)
    return np.array([area, cx, cy, bw, bh, aspect, fill,
                     mean_lab[0], mean_lab[1], mean_lab[2]], np.float32)


def _descriptor_distance(a: np.ndarray, b: np.ndarray) -> float:
    # Geometry/position matter more than color; color helps avoid comparing
    # blue cable parts to green/red parts when foreground components repeat.
    w = np.array([2.0, 0.9, 0.9, 1.2, 1.2, 0.6, 0.5, 0.35, 0.35, 0.35], np.float32)
    d = (np.asarray(a, np.float32) - np.asarray(b, np.float32)) * w
    return float(np.sqrt(np.mean(d * d)))


def _topk_mean(vals: np.ndarray, ratio: float) -> float:
    vals = np.asarray(vals, np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    k = max(1, int(round(vals.size * float(ratio))))
    k = min(k, vals.size)
    return float(np.partition(vals, -k)[-k:].mean())


@dataclass
class ComponentRecord:
    image_id: int
    desc: np.ndarray
    patch_feats: np.ndarray      # (N,C) normalized DINO patch features in this component
    patch_indices: np.ndarray    # flat indices in patch grid for this component
    grid_hw: Tuple[int, int]
    mask_area: float


class ComponentAlignedBank:
    def __init__(self,
                 max_components_per_image: int = 12,
                 min_patch_count: int = 4,
                 top_ratio: float = 0.05,
                 candidate_k: int = 5,
                 calibration_percentile: float = 97.5):
        self.max_components_per_image = int(max_components_per_image)
        self.min_patch_count = int(min_patch_count)
        self.top_ratio = float(top_ratio)
        self.candidate_k = int(candidate_k)
        self.calibration_percentile = float(calibration_percentile)
        self.records: list[ComponentRecord] = []
        self.normal_scores: np.ndarray = np.zeros(0, np.float32)
        self.center: float = 0.0
        self.scale: float = 1.0
        self.enabled: bool = False
        self.info: dict = {}

    def build(self, images: Sequence[np.ndarray], feature_extractor, segmentation,
              category: str, max_images: int = 32) -> bool:
        self.records.clear()
        imgs = list(images or [])[:max(1, int(max_images))]
        for image_id, img in enumerate(imgs):
            try:
                tensor = feature_extractor.preprocess_image(img)
                feats = feature_extractor.extract_patch_features(tensor).astype(np.float32)
                gh, gw = feats.shape[:2]
                feats_flat = _safe_norm(feats.reshape(-1, feats.shape[-1]), axis=1)
                try:
                    masks, _, _ = segmentation.segment(img, category)
                except Exception:
                    masks = []
                clean = _clean_masks(masks, img.shape[:2], max_masks=self.max_components_per_image)
                if not clean:
                    clean = _foreground_fallback(img)
                for m in clean[:self.max_components_per_image]:
                    pm = _mask_to_patch(m, (gh, gw))
                    idx = np.flatnonzero(pm.ravel())
                    if idx.size < self.min_patch_count:
                        continue
                    desc = _descriptor(img, m)
                    self.records.append(ComponentRecord(
                        image_id=image_id,
                        desc=desc.astype(np.float32),
                        patch_feats=feats_flat[idx].astype(np.float32),
                        patch_indices=idx.astype(np.int32),
                        grid_hw=(gh, gw),
                        mask_area=float(m.mean()),
                    ))
            except Exception:
                continue

        self._calibrate()
        self.enabled = len(self.records) >= 4 and self.normal_scores.size >= 6
        self.info = {
            "n_records": len(self.records),
            "n_normal_scores": int(self.normal_scores.size),
            "center": float(self.center),
            "scale": float(self.scale),
            "enabled": bool(self.enabled),
        }
        return self.enabled

    def _candidate_records(self, desc: np.ndarray, exclude_image_id: Optional[int] = None) -> list[ComponentRecord]:
        candidates = []
        for r in self.records:
            if exclude_image_id is not None and r.image_id == exclude_image_id:
                continue
            candidates.append((_descriptor_distance(desc, r.desc), r))
        if not candidates:
            return []
        candidates.sort(key=lambda x: x[0])
        # Hard-ish descriptor gate around the nearest distance. This prevents
        # comparing a component to a totally different part when enough normals exist.
        best = candidates[0][0]
        selected = [r for d, r in candidates if d <= max(best * 1.75, best + 0.08)]
        return selected[:max(1, self.candidate_k)]

    def _raw_score_against(self, feats: np.ndarray, desc: np.ndarray,
                           exclude_image_id: Optional[int] = None) -> Tuple[float, np.ndarray]:
        feats = _safe_norm(feats, axis=1)
        cands = self._candidate_records(desc, exclude_image_id=exclude_image_id)
        if not cands or feats.size == 0:
            return 0.0, np.zeros(feats.shape[0], np.float32)
        # Compare to matched normal components only, not the global patch bank.
        ref = np.concatenate([c.patch_feats for c in cands], axis=0).astype(np.float32)
        ref = _safe_norm(ref, axis=1)
        # cosine distance to nearest matched normal component patch
        sims = feats @ ref.T
        d = 1.0 - sims.max(axis=1)
        d = np.maximum(d.astype(np.float32), 0.0)
        return _topk_mean(d, self.top_ratio), d

    def _calibrate(self) -> None:
        vals: list[float] = []
        for r in self.records:
            if len({x.image_id for x in self.records}) < 2:
                continue
            raw, _ = self._raw_score_against(r.patch_feats, r.desc, exclude_image_id=r.image_id)
            if raw > 0.0 and np.isfinite(raw):
                vals.append(float(raw))
        self.normal_scores = np.asarray(vals, np.float32)
        if self.normal_scores.size >= 6:
            self.center = float(np.percentile(self.normal_scores, self.calibration_percentile))
            p50 = float(np.percentile(self.normal_scores, 50.0))
            p90 = float(np.percentile(self.normal_scores, 90.0))
            # sigmoid scale: enough to separate above-normal tail but not explode.
            self.scale = max((self.center - p50) * 0.75, (p90 - p50) * 0.5, 0.015)
        elif self.normal_scores.size > 0:
            self.center = float(np.percentile(self.normal_scores, 99.0))
            self.scale = max(float(np.std(self.normal_scores)) * 2.0, 0.03)
        else:
            self.center = 0.0
            self.scale = 1.0

    def score(self, image: np.ndarray, query_patch_feats: np.ndarray,
              masks: Sequence[np.ndarray] | None) -> Tuple[np.ndarray, float, Dict[str, float]]:
        gh, gw = query_patch_feats.shape[:2]
        H, W = image.shape[:2]
        qflat = _safe_norm(query_patch_feats.reshape(-1, query_patch_feats.shape[-1]), axis=1)
        clean = _clean_masks(masks, image.shape[:2], max_masks=self.max_components_per_image)
        if not clean:
            clean = _foreground_fallback(image)
        patch_map = np.zeros((gh, gw), np.float32)
        raw_scores: list[float] = []
        calibrated_scores: list[float] = []
        n_used = 0
        for m in clean[:self.max_components_per_image]:
            pm = _mask_to_patch(m, (gh, gw))
            idx = np.flatnonzero(pm.ravel())
            if idx.size < self.min_patch_count:
                continue
            desc = _descriptor(image, m)
            raw, d = self._raw_score_against(qflat[idx], desc, exclude_image_id=None)
            if d.size == idx.size:
                # Use maximum because multiple components may overlap in the patch grid.
                cur = patch_map.ravel()
                cur[idx] = np.maximum(cur[idx], d.astype(np.float32))
            if raw > 0.0 and np.isfinite(raw):
                raw_scores.append(float(raw))
                cal = _sigmoid((float(raw) - self.center) / max(self.scale, 1e-6))
                calibrated_scores.append(float(cal))
                n_used += 1
        if raw_scores:
            # Top component score; use max after normal calibration, not raw saliency.
            score = float(max(calibrated_scores))
            raw_max = float(max(raw_scores))
        else:
            score = 0.0
            raw_max = 0.0
        # Resize to image size for fusion/visualization/px metrics.
        full_map = cv2.resize(patch_map, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        info = {
            "score": score,
            "raw_max": raw_max,
            "center": float(self.center),
            "scale": float(self.scale),
            "n_components": float(n_used),
            "n_bank_records": float(len(self.records)),
            "enabled": float(self.enabled),
        }
        return full_map, score, info
