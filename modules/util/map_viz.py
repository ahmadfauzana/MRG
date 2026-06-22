"""
Intermediate anomaly-map visualization.

Saves compact heatmap overlays for the maps that participate in the final
decision. Display normalization is score-aware and avoids per-image min-max
stretching, so normal-image noise is not rendered as a strong anomaly map.
"""

from __future__ import annotations

import os
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False


def _normalize_for_display(m: np.ndarray, score: Optional[float] = None) -> np.ndarray:
    x = np.asarray(m, np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0.0)
    # Remove broad baseline before display scaling.  This is not per-image
    # min-max normalization; it is robust tail visualization. It prevents a
    # nearly uniform map from appearing yellow/hot everywhere.
    base = float(np.nanpercentile(x, 75.0))
    p995 = float(np.nanpercentile(x, 99.5))
    denom = p995 - base
    if denom <= 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    norm = np.clip((x - base) / (denom + 1e-8), 0.0, 1.0)
    if score is not None:
        gate = 1.0 / (1.0 + np.exp(-(float(score) - 0.50) / 0.08))
        norm *= 0.05 + 0.95 * gate
    return norm.astype(np.float32)


def _heat_overlay(query_rgb: np.ndarray, m: Optional[np.ndarray], alpha: float = 0.5,
                  score: Optional[float] = None) -> np.ndarray:
    H, W = query_rgb.shape[:2]
    if m is None:
        m = np.zeros((H, W), np.float32)
    m = np.asarray(m, np.float32)
    if m.ndim == 2 and m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_CUBIC)
    norm = _normalize_for_display(m, score=score)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)  # BGR
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (alpha * heat + (1.0 - alpha) * query_rgb).astype(np.uint8)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_three_maps(query_rgb: np.ndarray,
                    structural: Optional[np.ndarray],
                    logical: Optional[np.ndarray],
                    fusion: Optional[np.ndarray],
                    out_prefix: str,
                    score: Optional[float] = None) -> bool:
    """
    Write {prefix}_structural.png, optional _logical.png, _fusion.png and
    _triptych.png. query_rgb: HxWx3 uint8 (RGB). Returns True on success.
    """
    if not _HAS_CV2:
        logger.warning("cv2 unavailable; cannot save anomaly maps.")
        return False
    try:
        os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
        q = np.asarray(query_rgb)
        if q.dtype != np.uint8:
            q = np.clip(q, 0, 255).astype(np.uint8)
        if q.ndim == 2:
            q = np.stack([q] * 3, axis=-1)

        panels = []
        for name, m in (("structural", structural), ("logical", logical), ("fusion", fusion)):
            ov = _heat_overlay(q, m, score=score)
            cv2.imwrite(out_prefix + f"_{name}.png", ov[:, :, ::-1])  # RGB -> BGR for cv2
            panels.append(_label(ov, name + ("" if name != "fusion" or score is None
                                             else f"  score={score:.3f}")))
        gap = np.full((panels[0].shape[0], 6, 3), 255, np.uint8)
        trip = np.concatenate([panels[0], gap, panels[1], gap, panels[2]], axis=1)
        cv2.imwrite(out_prefix + "_triptych.png", trip[:, :, ::-1])
        return True
    except Exception as exc:
        logger.warning("save_three_maps failed: %s", exc)
        return False
