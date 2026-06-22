"""
foreground_pc1.py
═══════════════════════════════════════════════════════════════════════
Training-free foreground grounding from the frozen backbone alone.

The shipped ForegroundAwareScorer relied on SAM's largest mask. In the lean
configuration SAM is not loaded, so foreground grounding is derived directly
from the query's DINOv2 patch features via the leading principal direction
(PC1), recovered with a few power iterations of X^T X. Border / background
patches collapse onto the low side of PC1; object patches onto the high side.
We turn that projection into a soft per-patch weight in [w_min, 1] and pool the
largest foreground-weighted nearest-neighbour distances. No segmentation
network and no training are involved.

Interface mirrors ForegroundAwareScorer so UniversalScorer can use it as a
drop-in when fg_mode == "pc1":  fit(aug_bank), .is_fitted, score_pc1(q_flat).
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Object-on-background categories where discounting background patches helps.
# (Full-frame textures and medical scans have no background to discount and are
# intentionally absent, so the scorer stays inert there.)
FOREGROUND_PC1_CATEGORIES = {
    "bracket_black", "bracket_brown", "bracket_white",
    "connector", "metal_plate", "tubes", "screw",
}


def _power_iteration(gram: np.ndarray, iters: int = 32, seed: int = 0) -> np.ndarray:
    """Leading eigenvector of a symmetric PSD matrix via power iteration."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(gram.shape[0]).astype(np.float64)
    v /= np.linalg.norm(v) + 1e-12
    for _ in range(iters):
        v = gram @ v
        n = np.linalg.norm(v)
        if n < 1e-12:
            break
        v /= n
    return v


def pc1_foreground_weight(
    q_patches: np.ndarray,                 # (N, C) query patch features
    grid_hw: Optional[Tuple[int, int]] = None,  # (H', W') for border orientation
    w_min: float = 0.30,
) -> np.ndarray:
    """Per-patch foreground weight in [w_min, 1] from the query's PC1."""
    X = q_patches.astype(np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    n = X.shape[0]
    if n < 4:
        return np.ones(n, dtype=np.float32)

    v1 = _power_iteration(X.T @ X)
    p = X @ v1                                       # (N,) projection onto PC1

    # Orient the sign so background sits on the low side. If we know the patch
    # grid, use the image border (overwhelmingly background) as the anchor;
    # otherwise assume the larger cluster (around the median) is background.
    if grid_hw is not None and grid_hw[0] * grid_hw[1] == n:
        H, W = grid_hw
        pg = p.reshape(H, W)
        border = np.concatenate([pg[0], pg[-1], pg[:, 0], pg[:, -1]])
        if border.mean() > p.mean():
            p = -p
    elif np.median(p) > p.mean():
        p = -p

    lo, hi = np.percentile(p, 5), np.percentile(p, 95)
    if hi - lo < 1e-8:
        return np.ones(n, dtype=np.float32)
    phat = np.clip((p - lo) / (hi - lo), 0.0, 1.0)
    # Sharpen so background (phat -> 0) is discounted hard while keeping a soft
    # floor (an imperfect estimate down-weights rather than hard-masks).
    w = w_min + (1.0 - w_min) * (phat ** 1.5)
    return w.astype(np.float32)


class ForegroundPC1Scorer:
    """Drop-in foreground scorer for UniversalScorer (fg_mode='pc1')."""

    def __init__(self, w_min: float = 0.15, top_k_pct: float = 0.02, knn: int = 3,
                 lam: float = 2.5, scale_floor: float = 0.05, margin: float = 0.02):
        self._bank: Optional[np.ndarray] = None
        self._w_min = float(w_min)
        self._top_k_pct = float(top_k_pct)
        self._knn = int(knn)
        self._lam = float(lam)
        self._scale_floor = float(scale_floor)
        self._margin = float(margin)
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, aug_bank: np.ndarray) -> None:
        """Store the L2-normalised augmented reference bank (closed-form)."""
        b = np.asarray(aug_bank, dtype=np.float32)
        if b.ndim != 2 or b.shape[0] == 0:
            self._fitted = False
            return
        self._bank = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        self._fitted = True

    def score_pc1(
        self,
        q_flat: np.ndarray,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> float:
        """Foreground-weighted top-k NN distance, calibrated against the bulk.

        A uniformly-normal query has its worst foreground-weighted distances
        sitting in the bulk of the distribution, giving a score near 0. The
        score rises only when a subset of foreground patches lies well beyond
        the robust median/MAD scale of the rest.
        """
        if not self._fitted or self._bank is None:
            return 0.0
        q = np.asarray(q_flat, dtype=np.float32)
        if q.ndim != 2 or q.shape[0] == 0:
            return 0.0
        d = self._nn_dist(q)                                  # (N,)
        w = pc1_foreground_weight(q, grid_hw=grid_hw, w_min=self._w_min)
        # Restrict the decision to the high-saliency (object) patches: compare
        # the worst foreground distances against the typical foreground distance.
        # Background patches fall below the weight median and never enter the
        # statistic, so benign background variation cannot inflate the score.
        fg = d[w >= np.median(w)]
        if fg.size < 4:
            fg = d
        med = float(np.median(fg))
        mad = float(np.median(np.abs(fg - med))) * 1.4826
        k = max(1, int(len(fg) * 0.05))
        top = float(np.sort(fg)[-k:].mean())
        # Floored scale (avoids MAD->0 blow-up on near-perfect reference fits) and
        # an absolute cosine-distance margin (worst foreground patch must clear the
        # typical one by a real amount, not just noise).
        denom = max(mad, self._scale_floor)
        z = max(0.0, (top - med - self._margin) / denom)
        return float(np.clip(1.0 - np.exp(-z / self._lam), 0.0, 1.0))

    def _nn_dist(self, q: np.ndarray, chunk: int = 2048) -> np.ndarray:
        qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        out = np.empty(qn.shape[0], dtype=np.float32)
        for i in range(0, qn.shape[0], chunk):
            sims = qn[i:i + chunk] @ self._bank.T
            if self._knn <= 1:
                m = sims.max(axis=1)
            else:
                kk = min(self._knn, sims.shape[1])
                m = np.partition(sims, -kk, axis=1)[:, -kk:].mean(axis=1)
            out[i:i + chunk] = 1.0 - m
        return out
