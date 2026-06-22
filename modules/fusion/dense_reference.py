"""
Dense normal-reference residual scoring for SceneVAD.

This module is training-free: it uses frozen features and normal train/good
images only as a calibrated reference set. No parameters are optimized.

Why this branch exists
----------------------
Patch-NN in semantic feature space can miss structural defects when an abnormal
patch is visually close to a normal patch from a wrong part/component. This is
common in cable/capsule-like classes. DenseReferenceResidualBank compares the
query image to the most similar normal reference images after simple
photometric alignment, then calibrates the residual with normal-vs-normal
leave-one-out scores.

It is safer than raw color/edge saliency because final score lift requires the
query residual to exceed the normal-reference residual tail.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple, Dict, Optional
import numpy as np
import cv2


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -50.0, 50.0))
    return float(1.0 / (1.0 + np.exp(-x)))


def _safe_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8)


def _topk_mean(vals: np.ndarray, ratio: float) -> float:
    vals = np.asarray(vals, np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    k = max(1, int(round(vals.size * float(ratio))))
    k = min(k, vals.size)
    return float(np.partition(vals, -k)[-k:].mean())


def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img)
    if x.ndim == 2:
        x = cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if x.dtype != np.uint8:
        x = np.clip(x, 0, 255).astype(np.uint8)
    if x.shape[-1] == 4:
        x = x[..., :3]
    return x


def _object_mask_rgb(img: np.ndarray) -> np.ndarray:
    """Category-agnostic foreground estimate used only for robust statistics."""
    rgb = _to_uint8_rgb(img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    masks = []
    for typ in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        try:
            _, th = cv2.threshold(blur, 0, 255, typ + cv2.THRESH_OTSU)
            m = th > 0
            r = float(m.mean())
            if 0.03 <= r <= 0.90:
                masks.append(m)
        except Exception:
            pass
    if not masks:
        return np.ones(gray.shape, bool)
    # Prefer a non-trivial foreground mask, but avoid tiny defect-only masks.
    m = min(masks, key=lambda z: abs(float(z.mean()) - 0.45))
    try:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k, iterations=2)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1).astype(bool)
    except Exception:
        m = m.astype(bool)
    if float(m.mean()) < 0.02:
        return np.ones(gray.shape, bool)
    return m


def _robust_stats(x: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, np.float32)
    if mask is not None and mask.shape[:2] == x.shape[:2] and mask.any():
        vals = x[mask]
    else:
        vals = x.reshape(-1, x.shape[-1])
    med = np.median(vals, axis=0).astype(np.float32)
    q25 = np.percentile(vals, 25.0, axis=0).astype(np.float32)
    q75 = np.percentile(vals, 75.0, axis=0).astype(np.float32)
    iqr = np.maximum(q75 - q25, 1.0).astype(np.float32)
    return med, iqr


def _photometric_align_ref_to_query(ref_lab: np.ndarray, q_lab: np.ndarray,
                                    ref_mask: np.ndarray, q_mask: np.ndarray) -> np.ndarray:
    """Robust per-channel Lab alignment: reference -> query statistics."""
    rm, rs = _robust_stats(ref_lab, ref_mask)
    qm, qs = _robust_stats(q_lab, q_mask)
    out = (ref_lab.astype(np.float32) - rm[None, None, :]) / rs[None, None, :]
    out = out * qs[None, None, :] + qm[None, None, :]
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def _gradient_mag(l_channel: np.ndarray) -> np.ndarray:
    l = l_channel.astype(np.float32)
    gx = cv2.Sobel(l, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l, cv2.CV_32F, 0, 1, ksize=3)
    g = cv2.magnitude(gx, gy)
    return g / (float(np.percentile(g, 99.0)) + 1e-6)


def _residual_map(q_rgb: np.ndarray, r_rgb: np.ndarray) -> np.ndarray:
    q = _to_uint8_rgb(q_rgb)
    r = _to_uint8_rgb(r_rgb)
    if r.shape[:2] != q.shape[:2]:
        r = cv2.resize(r, (q.shape[1], q.shape[0]), interpolation=cv2.INTER_AREA)
    q_lab = cv2.cvtColor(q, cv2.COLOR_RGB2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(r, cv2.COLOR_RGB2LAB).astype(np.float32)
    q_mask = _object_mask_rgb(q)
    r_mask = _object_mask_rgb(r)
    r_aligned = _photometric_align_ref_to_query(r_lab, q_lab, r_mask, q_mask)

    # Separate luminance/chroma; chroma catches colored component swaps, gradient
    # catches boundary/segmentation defects, but both are normal-calibrated later.
    d_l = np.abs(q_lab[..., 0] - r_aligned[..., 0]) / 255.0
    d_ab = np.linalg.norm(q_lab[..., 1:3] - r_aligned[..., 1:3], axis=-1) / 360.0
    gq = _gradient_mag(q_lab[..., 0])
    gr = _gradient_mag(r_aligned[..., 0])
    d_g = np.abs(gq - gr)
    res = 0.35 * d_l + 0.45 * d_ab + 0.20 * d_g

    # Suppress broad exposure/background variation. Keep compact positive peaks.
    try:
        broad = cv2.GaussianBlur(res.astype(np.float32), (0, 0), sigmaX=max(q.shape[:2]) / 18.0)
        res = np.maximum(res - 0.45 * broad, 0.0)
    except Exception:
        pass
    return res.astype(np.float32)


@dataclass
class DenseReferenceRecord:
    image_id: int
    rgb: np.ndarray          # resized RGB
    global_feat: np.ndarray  # normalized global DINO descriptor


class DenseReferenceResidualBank:
    def __init__(
        self,
        image_size: int = 448,
        max_normal_images: int = 32,
        select_k: int = 5,
        top_ratio: float = 0.02,
        calibration_percentile: float = 97.5,
        min_normals: int = 4,
    ):
        self.image_size = int(image_size)
        self.max_normal_images = int(max_normal_images)
        self.select_k = int(max(1, select_k))
        self.top_ratio = float(top_ratio)
        self.calibration_percentile = float(calibration_percentile)
        self.min_normals = int(min_normals)
        self.records: list[DenseReferenceRecord] = []
        self.normal_scores: np.ndarray = np.zeros(0, np.float32)
        self.center: float = 0.0
        self.scale: float = 1.0
        self.enabled: bool = False
        self.info: Dict[str, float] = {}

    def _resize(self, img: np.ndarray) -> np.ndarray:
        rgb = _to_uint8_rgb(img)
        return cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)

    def _global_feat(self, image: np.ndarray, feature_extractor) -> np.ndarray:
        t = feature_extractor.preprocess_image(image)
        feats = feature_extractor.extract_patch_features(t).astype(np.float32)
        g = feats.reshape(-1, feats.shape[-1]).mean(axis=0)
        return _safe_norm(g.reshape(1, -1), axis=1)[0].astype(np.float32)

    def build(self, images: Sequence[np.ndarray], feature_extractor, max_images: Optional[int] = None) -> bool:
        self.records.clear()
        imgs = list(images or [])[: int(max_images or self.max_normal_images)]
        for image_id, img in enumerate(imgs):
            try:
                rgb = self._resize(img)
                gf = self._global_feat(img, feature_extractor)
                self.records.append(DenseReferenceRecord(image_id=image_id, rgb=rgb, global_feat=gf))
            except Exception:
                continue
        self._calibrate()
        n = len(self.records)
        self.enabled = n >= self.min_normals and self.normal_scores.size >= max(4, self.min_normals)
        self.info = {
            "enabled": float(self.enabled),
            "n_records": float(n),
            "n_normal_scores": float(self.normal_scores.size),
            "center": float(self.center),
            "scale": float(self.scale),
        }
        return self.enabled

    def _select_refs(self, q_feat: np.ndarray, exclude_image_id: Optional[int] = None) -> list[DenseReferenceRecord]:
        cands = []
        q = _safe_norm(np.asarray(q_feat, np.float32).reshape(1, -1), axis=1)[0]
        for r in self.records:
            if exclude_image_id is not None and r.image_id == exclude_image_id:
                continue
            sim = float(np.dot(q, r.global_feat))
            cands.append((sim, r))
        cands.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in cands[: self.select_k]]

    def _score_rgb_against_refs(self, q_rgb: np.ndarray, refs: list[DenseReferenceRecord]) -> Tuple[float, np.ndarray]:
        if not refs:
            return 0.0, np.zeros(q_rgb.shape[:2], np.float32)
        maps = []
        for r in refs:
            try:
                maps.append(_residual_map(q_rgb, r.rgb))
            except Exception:
                continue
        if not maps:
            return 0.0, np.zeros(q_rgb.shape[:2], np.float32)
        stack = np.stack(maps, axis=0).astype(np.float32)
        # Best matching normal reference per pixel. This avoids penalizing normal
        # layout/color variation that is covered by at least one normal image.
        m = np.min(stack, axis=0)
        fg = _object_mask_rgb(q_rgb)
        vals = m[fg] if fg.shape == m.shape and fg.any() else m.reshape(-1)
        raw = _topk_mean(vals, self.top_ratio)
        return float(raw), m.astype(np.float32)

    def _calibrate(self) -> None:
        vals = []
        if len(self.records) < 2:
            self.normal_scores = np.zeros(0, np.float32)
            self.center = 0.0
            self.scale = 1.0
            return
        for r in self.records:
            refs = self._select_refs(r.global_feat, exclude_image_id=r.image_id)
            raw, _ = self._score_rgb_against_refs(r.rgb, refs)
            if raw > 0.0 and np.isfinite(raw):
                vals.append(float(raw))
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

    def score(self, image: np.ndarray, query_patch_feats: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float, Dict[str, float]]:
        q_rgb = self._resize(image)
        if query_patch_feats is not None:
            g = query_patch_feats.reshape(-1, query_patch_feats.shape[-1]).mean(axis=0).astype(np.float32)
            q_feat = _safe_norm(g.reshape(1, -1), axis=1)[0]
        else:
            # fallback: use first reference descriptor shape; selection becomes less precise
            q_feat = self.records[0].global_feat if self.records else np.zeros(1, np.float32)
        refs = self._select_refs(q_feat, exclude_image_id=None)
        raw, small_map = self._score_rgb_against_refs(q_rgb, refs)
        score = _sigmoid((float(raw) - self.center) / max(self.scale, 1e-6))
        H, W = image.shape[:2]
        full = cv2.resize(small_map, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        info = {
            "score": float(score),
            "raw": float(raw),
            "center": float(self.center),
            "scale": float(self.scale),
            "n_refs": float(len(refs)),
            "n_normal_scores": float(self.normal_scores.size),
            "enabled": float(self.enabled),
        }
        return full, float(score), info
