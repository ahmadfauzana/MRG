"""
Component-consistency structural scoring for SceneVAD.

This module is intentionally category-agnostic. It is designed for cases where
high-level patch-NN distance is only moderate but the anomaly is localized inside
one object/component, e.g. cable/capsule defects, cuts, missing inner structures,
or local color/texture damage.

It does NOT use labels or ground truth. It only asks whether a connected
foreground component contains a compact map/low-level outlier relative to the
rest of the image/components.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
import cv2


def _as_float(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    if x.ndim == 3:
        x = x[..., 0]
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _robust_stats(vals: np.ndarray, eps: float = 1e-6) -> Tuple[float, float, float]:
    vals = np.asarray(vals, np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 0.0, 1.0
    p25, med, p75 = np.percentile(vals, [25, 50, 75])
    return float(med), float(max(p75 - p25, eps)), float(np.percentile(vals, 99.0))


def _build_fg(masks: Sequence[np.ndarray] | None, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    H, W = hw
    fg = np.zeros((H, W), dtype=bool)
    for m in masks or []:
        if m is None:
            continue
        mm = np.asarray(m)
        if mm.shape[:2] != (H, W):
            mm = cv2.resize(mm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        fg |= mm.astype(bool)
    ratio = float(fg.mean())
    if ratio < 0.01 or ratio > 0.995:
        return None
    return fg


def _clean_component_masks(masks: Sequence[np.ndarray] | None, hw: Tuple[int, int]) -> list[np.ndarray]:
    H, W = hw
    out: list[np.ndarray] = []
    area_total = float(H * W)
    for m in masks or []:
        if m is None:
            continue
        mm = np.asarray(m)
        if mm.shape[:2] != (H, W):
            mm = cv2.resize(mm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        mm = mm.astype(bool)
        ar = float(mm.sum()) / max(area_total, 1.0)
        # Ignore tiny SAM fragments and almost-full-frame masks.
        if 0.002 <= ar <= 0.85:
            out.append(mm)
    return out


def lowlevel_saliency(image: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Robust local low-level saliency from Lab color + gradient residuals."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.dtype != np.uint8:
        im = np.clip(img, 0, 255).astype(np.uint8)
    else:
        im = img
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    grad = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) ** 2
    grad = np.sqrt(grad)
    chroma = np.sqrt((A - np.median(A)) ** 2 + (B - np.median(B)) ** 2)

    maps = []
    for x in (L, A, B, grad, chroma):
        x = x.astype(np.float32)
        # Remove broad illumination / color field, keep local residual.
        sigma = max(3.0, min(x.shape[:2]) / 32.0)
        k = int(sigma * 6) | 1
        smooth = cv2.GaussianBlur(x, (k, k), sigma)
        r = np.abs(x - smooth)
        vals = r[valid] if valid is not None else r.ravel()
        med, iqr, _ = _robust_stats(vals)
        z = np.clip((r - med) / (iqr + 1e-6), 0.0, 8.0) / 8.0
        if valid is not None:
            z = np.where(valid, z, 0.0)
        maps.append(z.astype(np.float32))
    return np.maximum.reduce(maps).astype(np.float32)


def topk_mean(x: np.ndarray, mask: Optional[np.ndarray], ratio: float) -> float:
    x = _as_float(x)
    vals = x[mask] if mask is not None else x.ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    k = max(1, int(round(vals.size * ratio)))
    return float(np.partition(vals.astype(np.float32), -k)[-k:].mean())


def component_consistency_score(
    image: np.ndarray,
    anomaly_map: np.ndarray,
    masks: Sequence[np.ndarray] | None,
    top_ratio: float = 0.03,
) -> tuple[np.ndarray, float, dict]:
    """
    Returns (component_map, component_score, info).

    The score is high only when a component contains compact, locally exceptional
    evidence in both the current anomaly map and low-level residual map.  This
    avoids broad image-wide heatmaps while recovering defects that DINO patch-NN
    under-scores.
    """
    amap = _as_float(anomaly_map)
    H, W = amap.shape[:2]
    fg = _build_fg(masks, (H, W))
    comps = _clean_component_masks(masks, (H, W))
    low = lowlevel_saliency(image, fg)

    # Normalize anomaly map robustly; preserve relative component evidence.
    vals = amap[fg] if fg is not None else amap.ravel()
    med, iqr, _ = _robust_stats(vals)
    az = np.clip((amap - med) / (iqr + 1e-6), 0.0, 8.0) / 8.0
    if fg is not None:
        az = np.where(fg, az, 0.0)

    fused = np.maximum(az, 0.85 * low).astype(np.float32)

    if not comps:
        sc = topk_mean(fused, fg, 0.005)
        return fused, float(np.clip(_sigmoid((sc - 0.32) / 0.08), 0.0, 1.0)), {"n_components": 0, "top_component": -1}

    comp_scores = []
    for i, cm in enumerate(comps):
        # Compact component score: very small top tail inside component.
        c_top = topk_mean(fused, cm, top_ratio)
        c_micro = topk_mean(fused, cm, max(0.002, top_ratio * 0.20))
        c_med = float(np.median(fused[cm])) if cm.any() else 0.0
        compact = float(np.clip((c_micro - c_med) / (c_top - c_med + 1e-6), 0.0, 4.0) / 4.0)
        comp_scores.append((i, 0.70 * c_top + 0.30 * c_micro, compact))

    arr = np.array([s for _, s, _ in comp_scores], dtype=np.float32)
    med_c, iqr_c, _ = _robust_stats(arr)
    best_i, best_raw, best_compact = max(comp_scores, key=lambda t: t[1])
    inter_z = (best_raw - med_c) / (iqr_c + 1e-6)

    # Require both absolute saliency and component outlierness.  With a single
    # component, inter_z is uninformative, so rely more on absolute compactness.
    abs_score = float(_sigmoid((best_raw - 0.28) / 0.08))
    if len(comps) >= 2:
        outlier_score = float(_sigmoid((inter_z - 0.75) / 0.55))
        score = abs_score * (0.45 + 0.55 * outlier_score) * (0.65 + 0.35 * best_compact)
    else:
        score = abs_score * (0.75 + 0.25 * best_compact)

    cm = comps[int(best_i)]
    comp_map = 0.35 * fused
    comp_map = np.where(cm, np.maximum(comp_map, fused), comp_map).astype(np.float32)
    if fg is not None:
        comp_map = np.where(fg, comp_map, 0.0)

    info = {
        "n_components": int(len(comps)),
        "top_component": int(best_i),
        "component_raw": float(best_raw),
        "component_inter_z": float(inter_z),
        "component_compact": float(best_compact),
    }
    return comp_map.astype(np.float32), float(np.clip(score, 0.0, 1.0)), info
