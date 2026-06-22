"""
Anomaly-map focusing and calibration.
=====================================
Single-reference patch-NN maps suffer from a high *foreground floor*: with one
reference image, every object patch sits at some baseline cosine distance
(pose / illumination / texture differ from the lone reference), so the whole
object lights up and a tiny defect is not the maximum. Per-image min–max
normalisation then makes the problem worse for *display*: it stretches every
map — normal or anomalous — to fill [0, 1], so a flat normal map renders as
"all red" exactly like an anomalous one.

This module provides the two transforms that fix both issues:

  * `highpass_residual` — subtract the smooth, slowly-varying background
    (large-σ Gaussian) and keep only locally-elevated structure. This removes
    the uniform foreground floor, so a tiny defect becomes a sharp peak and a
    genuinely normal (flat) object collapses toward zero.

  * `localized_shape` / `focus_display` — turn the residual into a display map
    that is bright at real local deviations and dim on normal content, scaled
    by a *robust* quantity (a high percentile, optionally gated by the
    image-level anomaly score) rather than the per-image max. A genuinely flat
    normal map returns ≈0 (cool), while an anomaly's defect peaks toward 1.

  * `robust_calibrated_map` — for *scoring*: the same non-saturating calibration
    the paper applies at the image level (Level 3), applied per patch:
        s_i = 1 - exp(-max(0, m_i - μ) / λ),  λ = max(η|μ|, κ·MAD, τ0)
    Normal patches (m ≈ μ) → ≈0; defect patches (m ≫ μ) → →1. The top-k% of this
    calibrated map is far better separated between normal and anomalous images
    than the top-k% of the raw distance map.

Display transforms are safe (they do not change any score). The scoring
transform changes auroc_px / auroc_sp and is therefore opt-in.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except Exception:                                   # pragma: no cover
    _HAS_CV2 = False


def _as_2d(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, np.float32)
    if m.ndim == 2:
        return m
    if m.ndim > 2:
        return m.reshape(m.shape[0], -1)
    return m[None, :]


def highpass_residual(m: np.ndarray, sigma_frac: float = 0.2) -> np.ndarray:
    """
    Remove the slowly-varying background (foreground floor) and keep only
    locally-elevated structure. σ ≈ sigma_frac × max(H, W) averages over the
    object body while preserving local defect peaks.
    """
    m = _as_2d(m)
    h, w = m.shape[:2]
    if not _HAS_CV2 or min(h, w) < 4:
        # No cv2 (or tiny grid): fall back to subtracting the global mean.
        return np.clip(m - float(m.mean()), 0.0, None)
    sigma = max(h, w) * float(sigma_frac)
    k = int(sigma * 6) | 1                       # odd kernel, ~6σ wide
    smooth = cv2.GaussianBlur(m, (k, k), sigma)
    return np.clip(m - smooth, 0.0, None)


def localized_shape(m: np.ndarray, sigma_frac: float = 0.2,
                    pct: float = 99.0) -> np.ndarray:
    """
    High-pass residual normalised by a robust high percentile (not the max, so
    a single hot pixel cannot rescale the whole map). A genuinely flat map
    (normal object) yields ≈0 everywhere — it is NOT amplified, unlike min–max.

    The high-pass step amplifies the object/background *boundary* (a step edge
    between the elevated object floor and the cool background). We suppress that
    ring with a foreground gate: estimate the object via Otsu on the raw map,
    erode it by ~σ so the boundary itself is excluded, and keep the residual
    only inside. This concentrates the result on genuine *interior* local
    deviations (the defect) rather than the silhouette.

    Returns a [0, 1] *shape* map (localisation only, magnitude not yet applied).
    """
    m2 = _as_2d(m)
    res = highpass_residual(m2, sigma_frac)
    if res.size == 0:
        return res

    # Foreground gate to kill the boundary ring (best-effort; skips on failure).
    if _HAS_CV2 and min(res.shape[:2]) >= 8:
        try:
            rmin, rmax = float(m2.min()), float(m2.max())
            if rmax - rmin > 1e-6:
                u8 = ((m2 - rmin) / (rmax - rmin) * 255).astype(np.uint8)
                _th, fg = cv2.threshold(u8, 0, 255,
                                        cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                fg = (fg > 0).astype(np.uint8)
                if 0 < fg.sum() < fg.size:        # a real fg/bg split exists
                    er = max(3, int(max(res.shape) * sigma_frac * 0.5)) | 1
                    fg = cv2.erode(fg, np.ones((er, er), np.uint8))
                    if fg.sum() > 0:
                        res = res * fg.astype(np.float32)
        except Exception:
            pass

    hi = float(np.percentile(res, pct))
    if hi <= 1e-8:
        # Flat → no local structure → cool map (key difference from min–max,
        # which would blow tiny noise up to full scale).
        return np.zeros_like(res)
    return np.clip(res / hi, 0.0, 1.0)


def focus_display(m: np.ndarray, score: float | None = None,
                  sigma_frac: float = 0.2, floor: float = 0.0) -> np.ndarray:
    """
    Display map: localised shape (high-pass) gated by the image-level anomaly
    score so the OVERALL brightness reflects normal-vs-anomaly while the SHAPE
    reflects where the deviation is.

      * normal image  → low score → whole map dimmed toward 0 (renders cool)
      * anomalous img → high score → defect peak renders hot, background stays low

    `score` is typically the per-signal value for that map (e.g. the structural
    or final score). When None, only the localised shape is used.
    """
    shape = localized_shape(m, sigma_frac)
    if score is not None:
        g = float(np.clip(score, 0.0, 1.0))
        g = floor + (1.0 - floor) * g
        shape = shape * g
    return np.clip(shape, 0.0, 1.0)


def robust_calibrated_map(raw: np.ndarray,
                          fg_mask: np.ndarray | None = None,
                          highpass: bool = True,
                          sigma_frac: float = 0.2,
                          eta: float = 0.5,
                          kappa: float = 6.0,
                          tau0: float = 1e-4) -> np.ndarray:
    """
    Per-patch non-saturating calibration against a robust baseline (median/MAD
    over the foreground), mirroring the paper's image-level Level-3 map.

        s_i = 1 - exp(-max(0, m_i - μ) / λ),  λ = max(η|μ|, κ·MAD, τ0)

    Use for SCORING (e.g. top-k% of the returned map → image score, or as the
    pixel map for auroc_px). Changes the numbers, so wire behind an opt-in flag
    and re-validate. Returns a [0, 1] map.
    """
    m = highpass_residual(raw, sigma_frac) if highpass else _as_2d(raw)
    if fg_mask is not None and np.asarray(fg_mask).shape == m.shape:
        vals = m[np.asarray(fg_mask) > 0]
        if vals.size == 0:
            vals = m.ravel()
    else:
        vals = m.ravel()
    mu  = float(np.median(vals))
    mad = float(np.median(np.abs(vals - mu))) * 1.4826
    lam = max(eta * abs(mu), kappa * mad, tau0)
    cal = 1.0 - np.exp(-np.clip(m - mu, 0.0, None) / (lam + 1e-12))
    return np.clip(cal, 0.0, 1.0)
