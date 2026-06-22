"""
Defect-focusing transform for anomaly maps.
===========================================
Raw single-reference patch-distance maps tend to light up an entire textured
object (a speckled pill, a metallic bracket) because every patch differs a
little from the lone reference — pose, illumination, and surface texture
elevate the *whole* object roughly uniformly, while a tiny real defect adds only
a small *local* bump on top. Per-image min–max display then stretches that
uniform glow to full colour, so even a normal image looks "hot" and the defect
never stands out.

`focus_map` fixes this with two ideas:

  1. **High-pass (local-contrast) suppression** — subtract a large-sigma blur of
     the map. The slow, object-wide elevation (the nuisance "glow") cancels;
     only locally-elevated patches (defect edges) survive. This is what makes
     the map *focus* on the defect instead of the whole object.

  2. **Floored, fixed-scale normalisation** — divide by
     `max(floor_frac * dynamic_range, residual_peak)` instead of the per-image
     residual max. For an ANOMALY the residual peak dominates → it maps to 1.0
     (bright, localised). For a NORMAL image the residual is tiny → it stays
     below the floor → the map renders *dim*. This is what makes a map strong on
     anomalies and weak on normals (and, when used for scoring, makes the image
     score follow the same way).

Optionally a `baseline` (e.g. the reference self-distance) is subtracted first as
a deadband, and a `power` sharpens the peaks.

cv2-only; pure function; safe to call on any 2-D map.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except Exception:                                   # pragma: no cover
    _HAS_CV2 = False


def focus_map(m: np.ndarray,
              highpass: bool = True,
              sigma_frac: float = 0.18,
              baseline: Optional[float] = None,
              baseline_pct: float = 50.0,
              power: float = 1.3,
              floor_frac: float = 0.55,
              eps: float = 1e-8) -> np.ndarray:
    """
    Convert a raw anomaly map into a defect-focused, magnitude-aware map in [0,1].

    Parameters
    ----------
    m            : (H, W) raw anomaly map (any scale).
    highpass     : subtract a large-sigma blur to remove the object-wide glow.
    sigma_frac   : blur sigma as a fraction of max(H, W) (~0.18 ≈ 18%).
    baseline     : optional scalar deadband subtracted before normalisation
                   (e.g. the reference self-distance). If None and
                   `baseline_pct` > 0, the given percentile of the residual is
                   used as an automatic texture-noise floor.
    baseline_pct : percentile used for the automatic deadband when
                   `baseline is None` (0 disables it).
    power        : >1 sharpens (concentrates energy on strong peaks).
    floor_frac   : the normalising scale is floored at
                   `floor_frac * dynamic_range`; raising it makes normal images
                   dimmer (less sensitive), lowering it makes faint defects
                   brighter (more sensitive). This floor is what keeps a normal
                   image dim instead of being stretched to full range.

    Returns
    -------
    (H, W) float32 in [0, 1].
    """
    m = np.asarray(m, dtype=np.float32)
    if m.ndim != 2:
        m = np.squeeze(m)
    if m.ndim != 2 or m.size == 0:
        return np.zeros_like(m, dtype=np.float32)

    rng = float(m.max() - m.min())
    if rng < eps:                       # perfectly flat map → nothing to show
        return np.zeros_like(m, dtype=np.float32)

    work = m.copy()

    # 1) high-pass: remove the slow object-wide elevation
    if highpass and _HAS_CV2:
        H, W = work.shape
        sigma = max(1.0, sigma_frac * max(H, W))
        k = int(sigma * 6) | 1
        smooth = cv2.GaussianBlur(work, (k, k), sigma)
        work = work - smooth
    work = np.clip(work, 0.0, None)

    # 2) deadband (texture-noise floor)
    if baseline is not None:
        work = np.clip(work - float(baseline), 0.0, None)
    elif baseline_pct and baseline_pct > 0:
        thr = float(np.percentile(work, baseline_pct))
        work = np.clip(work - thr, 0.0, None)

    # 3) floored fixed-scale normalisation (dim-normal / bright-anomaly)
    peak  = float(work.max())
    scale = max(floor_frac * rng, peak, eps)
    norm  = np.clip(work / scale, 0.0, 1.0)

    # 4) peak sharpening
    if power and power != 1.0:
        norm = np.power(norm, float(power), dtype=np.float32)

    return norm.astype(np.float32)


def focus_score(m: np.ndarray, top_k_pct: float = 0.01, **kw) -> float:
    """
    Image-level score derived from the focused map: mean of the top-k% focused
    pixels. Because `focus_map` leaves normal images near zero and puts a sharp
    bright peak on a real defect, this score is naturally low on normals and
    high on anomalies — the same property requested for the maps.
    """
    f = focus_map(m, **kw).ravel()
    if f.size == 0:
        return 0.0
    k = max(1, int(f.size * top_k_pct))
    return float(np.sort(f)[-k:].mean())
