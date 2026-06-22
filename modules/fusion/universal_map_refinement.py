"""
Universal anomaly-map refinement utilities for SceneVAD.

Design goals:
- Keep large/diffuse anomalies strong.
- Recover tiny/focal anomalies that are washed out by patch-grid smoothing.
- Suppress visually strong maps on normal images by score-aware gating.
- Avoid category-specific rules and avoid per-image min-max normalization for raw maps.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
import cv2


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def _as_float_map(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    if x.ndim == 3:
        x = x[..., 0]
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x.astype(np.float32, copy=False)


def robust_iqr(x: np.ndarray, eps: float = 1e-6) -> Tuple[float, float, float]:
    vals = np.asarray(x, np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 0.0, 1.0
    p25, p50, p75 = np.percentile(vals, [25, 50, 75])
    return float(p25), float(p50), float(max(p75 - p25, eps))


def foreground_inner_mask(
    masks: Sequence[np.ndarray] | None,
    hw: Tuple[int, int],
    min_ratio: float = 0.02,
    max_ratio: float = 0.98,
    erode_ratio: float = 0.010,
) -> Optional[np.ndarray]:
    """Return an eroded foreground mask when segmentation is meaningful; otherwise None."""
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
    if ratio < min_ratio or ratio > max_ratio:
        return None

    r = max(1, int(round(min(H, W) * erode_ratio)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    inner = cv2.erode(fg.astype(np.uint8), kernel, iterations=1).astype(bool)
    return inner if inner.any() else fg


def _masked_values(x: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    vals = x[mask] if mask is not None else x.ravel()
    vals = vals[np.isfinite(vals)]
    return vals.astype(np.float32, copy=False)


def robust_z_map(x: np.ndarray, mask: Optional[np.ndarray] = None, z_clip: float = 8.0) -> np.ndarray:
    """Positive robust z-map. It is scale-stable and does not use min-max stretching."""
    x = _as_float_map(x)
    vals = _masked_values(x, mask)
    if vals.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    _, med, iqr = robust_iqr(vals)
    z = (x - med) / (iqr + 1e-6)
    z = np.clip(z, 0.0, z_clip) / z_clip
    if mask is not None:
        z = np.where(mask, z, 0.0)
    return z.astype(np.float32)


def local_contrast_map(raw_map: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Broad-object suppression: keep local elevations above local background."""
    x = _as_float_map(raw_map)
    H, W = x.shape[:2]
    sigma = max(3.0, min(H, W) / 18.0)
    k = int(sigma * 6) | 1

    if valid_mask is None:
        smooth = cv2.GaussianBlur(x, (k, k), sigma)
    else:
        v = valid_mask.astype(np.float32)
        num = cv2.GaussianBlur(x * v, (k, k), sigma)
        den = cv2.GaussianBlur(v, (k, k), sigma) + 1e-6
        smooth = num / den

    residual = np.maximum(x - smooth, 0.0).astype(np.float32)
    if valid_mask is not None:
        residual *= valid_mask.astype(np.float32)
    return residual


def micro_anomaly_map(raw_map: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Tiny/focal-anomaly branch.

    It extracts compact peaks with multiple Difference-of-Gaussian scales. This is
    intentionally category-agnostic: it only asks whether a pixel/region is locally
    exceptional relative to its neighborhood. It complements the raw map; it does
    not replace it, so large defects are preserved by the raw/local branches.
    """
    x = _as_float_map(raw_map)
    H, W = x.shape[:2]
    if H < 8 or W < 8:
        return np.zeros_like(x, dtype=np.float32)

    z = robust_z_map(x, valid_mask, z_clip=8.0)
    base = max(1.0, min(H, W) / 256.0)
    # Covers sub-patch/fine, medium, and broader focal defects.
    sigma_pairs = [
        (0.8 * base, 3.0 * base),
        (1.5 * base, 6.0 * base),
        (3.0 * base, 12.0 * base),
        (5.0 * base, 20.0 * base),
    ]

    peaks = []
    for s_small, s_large in sigma_pairs:
        ks = max(3, int(s_small * 6) | 1)
        kl = max(3, int(s_large * 6) | 1)
        small = cv2.GaussianBlur(z, (ks, ks), max(0.6, float(s_small)))
        large = cv2.GaussianBlur(z, (kl, kl), max(1.5, float(s_large)))
        dog = np.maximum(small - large, 0.0).astype(np.float32)
        peaks.append(robust_z_map(dog, valid_mask, z_clip=6.0))

    micro = np.maximum.reduce(peaks).astype(np.float32)

    # Morphological white top-hat on the robust z-map catches small scratches/dots
    # that DoG may attenuate after interpolation.
    try:
        r = max(1, int(round(min(H, W) / 128.0)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        th = cv2.morphologyEx(z, cv2.MORPH_TOPHAT, kernel)
        micro = np.maximum(micro, robust_z_map(th, valid_mask, z_clip=6.0))
    except Exception:
        pass

    if valid_mask is not None:
        micro *= valid_mask.astype(np.float32)
    return np.clip(micro, 0.0, 1.0).astype(np.float32)


def topk_mean(x: np.ndarray, mask: Optional[np.ndarray] = None, ratio: float = 0.01) -> float:
    vals = _masked_values(_as_float_map(x), mask)
    if vals.size == 0:
        return 0.0
    k = max(1, int(round(vals.size * ratio)))
    return float(np.partition(vals, -k)[-k:].mean())


def _compactness_score(x: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """High when the extreme tail is much stronger than the broader high tail."""
    vals = _masked_values(_as_float_map(x), mask)
    if vals.size < 16:
        return 0.0
    p999 = float(np.percentile(vals, 99.9))
    p99 = float(np.percentile(vals, 99.0))
    p95 = float(np.percentile(vals, 95.0))
    tail_ratio = (p999 - p95) / (p99 - p95 + 1e-6)
    # Uniform/broad maps: ratio near 1. Compact peaks: ratio > 1.5-2.
    return float(np.clip(sigmoid((tail_ratio - 1.35) / 0.35), 0.0, 1.0))


def universal_map_score(
    raw_map: np.ndarray,
    masks: Sequence[np.ndarray] | None = None,
    top_ratio: float = 0.01,
) -> float:
    """
    Image-level score from spatial map evidence.

    It combines distributed evidence and compact micro evidence. The compact term
    is crucial for tiny defects; the distributed term keeps large defects strong.
    """
    x = _as_float_map(raw_map)
    valid = foreground_inner_mask(masks or [], x.shape[:2])
    vals = _masked_values(x, valid)
    if vals.size == 0:
        return 0.0

    _, med, iqr = robust_iqr(vals)
    tk = topk_mean(x, valid, top_ratio)
    z_top = (tk - med) / (iqr + 1e-6)
    distributed = float(np.clip(sigmoid((z_top - 2.5) / 0.9), 0.0, 1.0))

    micro = micro_anomaly_map(x, valid)
    micro_tk = topk_mean(micro, valid, ratio=max(0.001, top_ratio * 0.25))
    compact = _compactness_score(micro, valid)
    micro_score = float(np.clip(sigmoid((micro_tk - 0.28) / 0.08) * compact, 0.0, 1.0))

    return float(np.clip(max(distributed, 0.75 * micro_score + 0.25 * distributed), 0.0, 1.0))


def _resize_aux_maps(aux_maps: Sequence[np.ndarray] | None, hw: Tuple[int, int]) -> list[np.ndarray]:
    H, W = hw
    out: list[np.ndarray] = []
    for m in aux_maps or []:
        if m is None:
            continue
        mm = _as_float_map(m)
        if mm.shape[:2] != (H, W):
            mm = cv2.resize(mm, (W, H), interpolation=cv2.INTER_LINEAR)
        out.append(mm.astype(np.float32))
    return out


def refine_anomaly_map_universal(
    raw_map: np.ndarray,
    masks: Sequence[np.ndarray] | None = None,
    image_score_gate: Optional[float] = None,
    gate_threshold: float = 0.45,
    gate_temperature: float = 0.08,
    local_weight: float = 0.45,
    micro_weight: float = 0.35,
    min_normal_gain: float = 0.03,
    aux_maps: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """
    Returns refined_map, map_score, gate, micro_map.

    refined_map is not min-max normalized. It preserves cross-image scale, but the
    micro branch gives tiny defects a sparse, localized boost when they are truly
    exceptional.
    """
    x = _as_float_map(raw_map)
    valid = foreground_inner_mask(masks or [], x.shape[:2])

    # If unsmoothed/alternative maps are available, use them for micro evidence.
    # This helps tiny defects that are blurred in the final smoothed map.
    aux = _resize_aux_maps(aux_maps, x.shape[:2])
    micro_sources = [x] + aux
    micro = np.maximum.reduce([micro_anomaly_map(m, valid) for m in micro_sources]).astype(np.float32)

    local = local_contrast_map(x, valid)
    map_score = universal_map_score(np.maximum(x, micro * max(float(np.percentile(x, 99.0)), 1e-6)), masks or [])

    raw_weight = max(0.0, 1.0 - local_weight - micro_weight)

    # Adaptive branch weighting.
    # Compact/tiny defects should not be drowned by the broad raw patch map.
    # Large/diffuse defects, however, still need the raw branch.  The compactness
    # estimate lets the same implementation work for both cases without category
    # rules.
    compact = _compactness_score(micro, valid)
    raw_weight_eff = raw_weight * (1.0 - 0.65 * compact)
    local_weight_eff = local_weight + raw_weight * 0.35 * compact
    micro_weight_eff = micro_weight + raw_weight * 0.30 * compact
    norm_w = raw_weight_eff + local_weight_eff + micro_weight_eff + 1e-8
    raw_weight_eff /= norm_w
    local_weight_eff /= norm_w
    micro_weight_eff /= norm_w

    raw_scale = max(float(np.percentile(x, 99.0)), 1e-6)
    local_scale = max(float(np.percentile(local, 99.0)), raw_scale * 0.45, 1e-6)
    micro_scaled = (micro ** 1.45) * local_scale

    blended = (
        raw_weight_eff * x +
        local_weight_eff * local +
        micro_weight_eff * micro_scaled
    )

    if valid is not None:
        # Strongly suppress pixels outside foreground when a meaningful foreground
        # mask exists.  This avoids the yellow/global background maps observed on
        # cable/capsule while still retaining a tiny residual for imperfect masks.
        blended = np.where(valid, blended, 0.02 * blended)

    # Gate must be driven by the already-pruned image score, not by map_score.
    # Otherwise noisy map_score can inflate final_score/map intensity and recreate
    # false-positive broad heatmaps.  map_score is diagnostic by default.
    gate_input = map_score if image_score_gate is None else float(image_score_gate)
    gate = float(sigmoid((gate_input - gate_threshold) / gate_temperature))
    gain = min_normal_gain + (1.0 - min_normal_gain) * gate
    refined = (gain * blended).astype(np.float32)
    return refined, float(map_score), gate, micro.astype(np.float32)


def noisy_or_score(*scores: float, weights: Optional[list[float]] = None) -> float:
    """Monotonic score fusion: any strong evidence can raise the image score."""
    if weights is None:
        weights = [1.0] * len(scores)
    out = 0.0
    for s, w in zip(scores, weights):
        s = float(np.clip(s, 0.0, 1.0))
        w = float(np.clip(w, 0.0, 1.0))
        out = 1.0 - (1.0 - out) * (1.0 - w * s)
    return float(np.clip(out, 0.0, 1.0))
