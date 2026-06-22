"""
Spatially constrained, normal-calibrated patch matching for SceneVAD.

Why this exists
---------------
Global patch nearest-neighbour matching is too permissive: an abnormal patch can
match a visually similar normal patch from a different object part.  This is a
common failure mode for cable/capsule-like classes and it creates low anomaly
scores and misplaced heatmaps.

This module compares query patches only to normal patches that live in a similar
image-grid location.  It then calibrates the raw residual with normal-vs-normal
leave-one-image-out residuals.  The result is a structural score/map that is
safer than raw saliency or per-image normalized heatmaps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple, Dict, Optional
import numpy as np
import cv2


def _safe_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _topk_mean(vals: np.ndarray, ratio: float) -> float:
    vals = np.asarray(vals, np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    k = max(1, int(round(vals.size * float(ratio))))
    k = min(k, vals.size)
    return float(np.partition(vals, -k)[-k:].mean())


def _grid_coords(h: int, w: int) -> np.ndarray:
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    return np.stack([yy, xx], axis=-1).reshape(-1, 2)


@dataclass
class NormalPatchRecord:
    image_id: int
    grid_hw: Tuple[int, int]
    feats: np.ndarray      # (H*W,C), L2-normalized
    coords: np.ndarray     # (H*W,2), normalized y/x


class SpatialCalibratedPatchBank:
    def __init__(
        self,
        max_normal_images: int = 32,
        radius: float = 0.14,
        fallback_radius: float = 0.24,
        top_ratio: float = 0.03,
        knn: int = 1,
        calibration_percentile: float = 97.5,
        min_normals: int = 4,
    ):
        self.max_normal_images = int(max_normal_images)
        self.radius = float(radius)
        self.fallback_radius = float(fallback_radius)
        self.top_ratio = float(top_ratio)
        self.knn = max(1, int(knn))
        self.calibration_percentile = float(calibration_percentile)
        self.min_normals = int(min_normals)
        self.records: list[NormalPatchRecord] = []
        self.normal_scores: np.ndarray = np.zeros(0, np.float32)
        self.center: float = 0.0
        self.scale: float = 1.0
        self.enabled: bool = False
        self.info: dict = {}

    def build(self, images: Sequence[np.ndarray], feature_extractor, max_images: Optional[int] = None) -> bool:
        self.records.clear()
        imgs = list(images or [])[: int(max_images or self.max_normal_images)]
        for image_id, img in enumerate(imgs):
            try:
                t = feature_extractor.preprocess_image(img)
                feats = feature_extractor.extract_patch_features(t).astype(np.float32)
                h, w, c = feats.shape
                flat = _safe_norm(feats.reshape(-1, c), axis=1)
                coords = _grid_coords(h, w)
                self.records.append(NormalPatchRecord(image_id=image_id, grid_hw=(h, w), feats=flat, coords=coords))
            except Exception:
                continue
        self._calibrate()
        n_imgs = len({r.image_id for r in self.records})
        self.enabled = n_imgs >= self.min_normals and self.normal_scores.size >= max(4, self.min_normals)
        self.info = {
            "enabled": bool(self.enabled),
            "n_records": len(self.records),
            "n_normal_scores": int(self.normal_scores.size),
            "center": float(self.center),
            "scale": float(self.scale),
            "radius": float(self.radius),
        }
        return self.enabled

    def _reference_arrays(self, exclude_image_id: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        feats = []
        coords = []
        for r in self.records:
            if exclude_image_id is not None and r.image_id == exclude_image_id:
                continue
            feats.append(r.feats)
            coords.append(r.coords)
        if not feats:
            return np.zeros((0, 1), np.float32), np.zeros((0, 2), np.float32)
        return np.concatenate(feats, axis=0).astype(np.float32), np.concatenate(coords, axis=0).astype(np.float32)

    def _score_flat(
        self,
        q_feats: np.ndarray,
        q_coords: np.ndarray,
        exclude_image_id: Optional[int] = None,
    ) -> np.ndarray:
        q_feats = _safe_norm(q_feats, axis=1)
        ref_feats, ref_coords = self._reference_arrays(exclude_image_id=exclude_image_id)
        if ref_feats.size == 0:
            return np.zeros(q_feats.shape[0], np.float32)
        out = np.zeros(q_feats.shape[0], np.float32)
        # Patch grids are small (e.g. 32x32), so per-query coordinate filtering
        # keeps memory low and avoids all-pairs distance over large pools.
        r2 = float(self.radius) ** 2
        r2_fb = float(max(self.fallback_radius, self.radius)) ** 2
        for i, (qf, qc) in enumerate(zip(q_feats, q_coords)):
            dc = np.sum((ref_coords - qc[None, :]) ** 2, axis=1)
            idx = np.flatnonzero(dc <= r2)
            if idx.size < 8:
                idx = np.flatnonzero(dc <= r2_fb)
            if idx.size == 0:
                idx = np.arange(ref_feats.shape[0])
            sims = ref_feats[idx] @ qf.astype(np.float32)
            if self.knn <= 1 or sims.size <= self.knn:
                sim = float(np.max(sims))
            else:
                sim = float(np.partition(sims, -self.knn)[-self.knn:].mean())
            out[i] = max(0.0, 1.0 - sim)
        return out

    def _calibrate(self) -> None:
        vals = []
        if len({r.image_id for r in self.records}) < 2:
            self.normal_scores = np.zeros(0, np.float32)
            self.center = 0.0
            self.scale = 1.0
            return
        for r in self.records:
            try:
                d = self._score_flat(r.feats, r.coords, exclude_image_id=r.image_id)
                raw = _topk_mean(d, self.top_ratio)
                if raw > 0.0 and np.isfinite(raw):
                    vals.append(float(raw))
            except Exception:
                continue
        self.normal_scores = np.asarray(vals, np.float32)
        if self.normal_scores.size >= 4:
            p50 = float(np.percentile(self.normal_scores, 50.0))
            p90 = float(np.percentile(self.normal_scores, 90.0))
            pc = float(np.percentile(self.normal_scores, self.calibration_percentile))
            self.center = pc
            self.scale = max((pc - p50) * 0.75, (p90 - p50) * 0.5, float(np.std(self.normal_scores)) * 0.5, 0.01)
        else:
            self.center = 0.0
            self.scale = 1.0

    def score(self, image: np.ndarray, query_patch_feats: np.ndarray) -> Tuple[np.ndarray, float, Dict[str, float]]:
        h, w, c = query_patch_feats.shape
        q = _safe_norm(query_patch_feats.reshape(-1, c), axis=1)
        coords = _grid_coords(h, w)
        d = self._score_flat(q, coords, exclude_image_id=None)
        raw = _topk_mean(d, self.top_ratio)
        score = _sigmoid((float(raw) - self.center) / max(self.scale, 1e-6))
        grid = d.reshape(h, w).astype(np.float32)
        H, W = image.shape[:2]
        full = cv2.resize(grid, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        info = {
            "score": float(score),
            "raw": float(raw),
            "center": float(self.center),
            "scale": float(self.scale),
            "n_normal_scores": float(self.normal_scores.size),
            "enabled": float(self.enabled),
        }
        return full, float(score), info
