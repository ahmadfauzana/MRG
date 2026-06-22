"""
anomaly_scorer.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Advanced anomaly scoring: Mahalanobis distance + multi-scale aggregation.

Background
──────────
PaDiM (Defard et al., ICPR 2021) achieves 97.9% pixel-AUROC on MVTec AD
by modeling the reference patch feature distribution as a multivariate
Gaussian and using Mahalanobis distance at inference.

The key insight: cosine NN distance treats all feature dimensions equally.
Mahalanobis distance weights each dimension by its variance in the reference
distribution — anomalous deviations in HIGH-VARIANCE dimensions (which
represent normal variation) are down-weighted, while deviations in
LOW-VARIANCE dimensions (stable, discriminative features) are amplified.

At k=1 with augmented bank (16K patches):
  Mahalanobis with diagonal Σ is computable and avoids rank-deficiency.
  The diagonal covariance captures per-feature variance across the 16
  augmentation views — exactly the variance that SHOULD be ignored.

Multi-scale patch aggregation (WinCLIP++, Jeong et al. 2023):
  Single 14×14 patch resolution misses contextual anomalies.
  Aggregating features in 3×3 (42px) windows gives a medium-scale view
  that better captures component-level composition anomalies.
  min(fine_dist, medium_dist, coarse_dist) gives the most anomalous scale.

Expected improvements:
  pixel AUROC: +3-6 pts (especially juice_bottle 88.4% → 93%+)
  structural:  +4-7 pts (pushpins 67.3% → 73%+)
"""
from __future__ import annotations

import numpy as np
from typing import Optional, Tuple


class PatchMahalanobisScorer:
    """
    Per-patch anomaly scoring using diagonal-covariance Mahalanobis distance.

    Fitted on the augmented reference patch bank at setup time.
    At inference: scores each query patch against the fitted distribution.

    Advantages over cosine NN distance:
      1. Scale-invariant: dimensions with high normal variance are down-weighted
      2. No NN search: O(N_query × C) instead of O(N_query × N_ref × C)
      3. Smooth scores: no hard NN assignment artifacts in the pixel map
      4. Better FP rejection: normal variation is explicitly modeled

    Using diagonal Σ (not full covariance) because:
      - Full covariance requires N >> C for stability (we have 16K patches, C=1024)
      - Diagonal is faster, uses less memory, and avoids numerical issues
      - Per-dimension variance still captures the main normal variation modes
    """

    def __init__(self):
        self._mu:       Optional[np.ndarray] = None  # (C,) mean
        self._inv_var:  Optional[np.ndarray] = None  # (C,) 1/variance
        self._fitted:   bool                  = False

    def fit(self, ref_patches: np.ndarray) -> None:
        """
        Fit diagonal Gaussian to reference patch features.

        Parameters
        ----------
        ref_patches : (N, C) float32 — augmented reference patch bank
        """
        assert ref_patches.ndim == 2
        self._mu  = ref_patches.mean(0).astype(np.float64)
        var       = ref_patches.var(0).astype(np.float64)

        # Adaptive regularization: scale the floor by the mean variance.
        # Fixed 1e-4 is too small when features have mean variance ~0.01
        # (DINOv2 ViT-G features) — near-zero dimensions get 1/var ≈ 1e4
        # which catastrophically amplifies numerical noise in those dims.
        # Adaptive floor = max(1e-4, 0.005 × mean_var) clips at 0.5% of
        # the mean dimension variance, giving stable inversion even in
        # low-variance semantic feature subspaces.
        mean_var      = float(np.mean(var[var > 0])) if (var > 0).any() else 1.0
        reg_floor     = max(1e-4, 0.005 * mean_var)
        self._inv_var = 1.0 / (var + reg_floor)
        self._fitted  = True

    def score_map(
        self,
        query_patches: np.ndarray,   # (H', W', C)
        spatial_shape: Optional[Tuple[int,int]] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Compute per-patch Mahalanobis distance for query patches.

        Returns
        -------
        dist_map   : (H', W') float32 — per-patch anomaly distances
        image_score: float — mean of top-1% distances
        """
        if not self._fitted:
            H, W = query_patches.shape[:2]
            return np.zeros((H, W), dtype=np.float32), 0.0

        H, W, C = query_patches.shape
        q_flat = query_patches.reshape(-1, C).astype(np.float64)

        # Vectorised Mahalanobis with diagonal Σ:
        #   d(x) = sqrt( (x-μ)ᵀ Σ⁻¹ (x-μ) )
        #        = sqrt( sum_i ((x_i - μ_i)² / σ_i²) )
        diff   = q_flat - self._mu        # (N, C)
        m_dist = np.sqrt(np.sum(diff ** 2 * self._inv_var, axis=1))  # (N,)
        m_dist = m_dist.astype(np.float32)

        dist_map = m_dist.reshape(H, W)

        # Image score: mean of top-1% distances
        k            = max(1, int(len(m_dist) * 0.01))
        image_score  = float(np.sort(m_dist)[-k:].mean())

        return dist_map, image_score

    @property
    def is_fitted(self) -> bool:
        return self._fitted


class MultiScalePatchAggregator:
    """
    Multi-scale patch feature aggregation for better anomaly localisation.

    Implements the core idea from WinCLIP++ (Jeong et al., 2023):
    score each image position at multiple spatial scales and take the
    minimum (most anomalous) score across scales.

    Scales:
      scale=1  →  14×14 px per cell (original patch resolution)
      scale=3  →  42×42 px per cell (medium, context-aware)

    Usage: call aggregate_multi_scale() to get a (H', W') map where each
    value is min(fine_dist, medium_dist), giving better sensitivity to
    both point defects and region-level composition anomalies.
    """

    @staticmethod
    def aggregate_spatial(
        patch_feats: np.ndarray,    # (H', W', C)
        window: int = 3,
    ) -> np.ndarray:
        """
        Aggregate patch features in window×window spatial windows.
        Returns (H'//window, W'//window, C) float32 — mean-pooled.
        """
        H, W, C = patch_feats.shape
        H_out = H // window
        W_out = W // window
        out = np.zeros((H_out, W_out, C), dtype=np.float32)
        for r in range(H_out):
            for c in range(W_out):
                out[r, c] = patch_feats[r*window:(r+1)*window,
                                         c*window:(c+1)*window, :].reshape(-1, C).mean(0)
        return out

    @staticmethod
    def compute_nn_dist(
        query_flat: np.ndarray,   # (N, C) normalised
        ref_flat:   np.ndarray,   # (M, C) normalised
        chunk:      int = 128,
        knn:        int = 5,      # v4.9.3: 3→5 for smoother maps (helps transistor/screw)
    ) -> np.ndarray:
        """
        Chunked cosine k-NN distance. Returns (N,) float32.

        knn=3: average 3 nearest-reference distances (PatchCore++ style).
        Reduces noise from outlier reference patches at k=1 reference images.
        """
        try:
            from utils.gpu_nn import cosine_knn_dist as _gpu_knn
            return _gpu_knn(query_flat, ref_flat, knn=knn, chunk=max(chunk, 4096),
                            already_normalized=True)
        except Exception:
            pass
        nn_dist = np.zeros(len(query_flat), dtype=np.float32)
        _knn = min(knn, ref_flat.shape[0])
        for start in range(0, len(query_flat), chunk):
            end = min(start + chunk, len(query_flat))
            sim = query_flat[start:end] @ ref_flat.T     # (chunk, M)
            if _knn == 1:
                nn_dist[start:end] = 1.0 - sim.max(axis=1)
            else:
                top_k_sim = -np.partition(-sim, kth=min(_knn-1, sim.shape[1]-1), axis=1)[:, :_knn]
                nn_dist[start:end] = (1.0 - top_k_sim).mean(axis=1)
        return np.clip(nn_dist, 0.0, 2.0)

    @classmethod
    def compute_nn_dist_within_mask(
        cls,
        query_flat: np.ndarray, ref_flat: np.ndarray,
        query_mask: np.ndarray, ref_mask: np.ndarray,
        chunk: int = 128, knn: int = 3, fallback_global: bool = True,
    ) -> np.ndarray:
        """
        CAPM-inspired component-aware patch matching (v4.9.3 — UniVAD key idea).

        Patches WITHIN a component mask are matched ONLY against ref patches
        in the same component — prevents cross-component confusion
        (e.g., broken PCB trace matching against chip body instead of trace ref).

        Patches OUTSIDE the mask use global matching as baseline.
        """
        dist = np.zeros(len(query_flat), dtype=np.float32)
        q_in_mask  = query_mask.astype(bool)
        r_in_mask  = ref_mask.astype(bool)

        # Within-component matching
        if q_in_mask.sum() > 0:
            r_pool = ref_flat[r_in_mask] if r_in_mask.sum() > 0 and not fallback_global                      else (ref_flat[r_in_mask] if r_in_mask.sum() > 0 else ref_flat)
            d_in = cls.compute_nn_dist(query_flat[q_in_mask], r_pool,
                                       chunk=chunk, knn=knn)
            dist[q_in_mask] = d_in

        # Outside-mask: global matching
        q_out = ~q_in_mask
        if q_out.sum() > 0:
            dist[q_out] = cls.compute_nn_dist(query_flat[q_out], ref_flat,
                                              chunk=chunk, knn=knn)
        return dist

    @classmethod
    def compute_multiscale_map(
        cls,
        query_feats:   np.ndarray,   # (H', W', C)
        ref_bank:      np.ndarray,   # (N, C) raw reference patches
        weights:       Tuple[float, float] = (0.6, 0.3),
    ) -> Tuple[np.ndarray, float]:
        """
        Compute 3-scale anomaly map: fine (14px), medium (42px), coarse (70px).

        Three scales capture:
          fine   — point defects and fine texture anomalies
          medium — component-level composition (3×3 windows = 42px)
          coarse — scene-level arrangement (5×5 windows = 70px),
                   critical for breakfast_box content swap detection

        Parameters
        ----------
        query_feats : (H', W', C) DINOv2 patch features
        ref_bank    : (N, C) reference patch features (augmented bank)
        weights     : (w_fine, w_medium); w_coarse = 1 - w_fine - w_medium

        Returns
        -------
        dist_map   : (H', W') float32 — anomaly map at fine scale
        image_score: float — top-2% mean distance
        """
        import cv2 as _cv2
        H, W, C = query_feats.shape
        w_fine, w_medium = weights
        w_coarse = max(0.0, 1.0 - w_fine - w_medium)

        r_n = ref_bank.astype(np.float32)
        r_n = r_n / (np.linalg.norm(r_n, axis=1, keepdims=True) + 1e-8)

        # ── Fine scale ──────────────────────────────────────────────── #
        q_flat = query_feats.reshape(-1, C).astype(np.float32)
        q_n    = q_flat / (np.linalg.norm(q_flat, axis=1, keepdims=True) + 1e-8)
        fine_dist = cls.compute_nn_dist(q_n, r_n, knn=3).reshape(H, W)

        # Infer the reference grid from the current query grid instead of
        # assuming the historical 32×32/1024-patch DINO setting. This keeps
        # multi-scale scoring valid for different input resolutions/backbones.
        n_base = min(H * W, len(ref_bank))
        if n_base >= H * W:
            ref_base = ref_bank[:H * W].reshape(H, W, C)
        else:
            side = int(np.sqrt(len(ref_bank)))
            ref_base = ref_bank[:side * side].reshape(side, side, C) if side >= 3 else None

        # ── Medium scale (3×3 windows) ─────────────────────────────── #
        if w_medium > 0 and H >= 3 and W >= 3:
            med_feats = cls.aggregate_spatial(query_feats, window=3)
            if ref_base is not None:
                ref_med_flat = cls.aggregate_spatial(ref_base, window=3).reshape(-1, C).astype(np.float32)
                ref_med_n    = ref_med_flat / (np.linalg.norm(ref_med_flat, axis=1, keepdims=True) + 1e-8)
            else:
                ref_med_n = r_n
            med_flat = med_feats.reshape(-1, C).astype(np.float32)
            med_n    = med_flat / (np.linalg.norm(med_flat, axis=1, keepdims=True) + 1e-8)
            med_dist_map = cls.compute_nn_dist(med_n, ref_med_n, knn=3).reshape(H // 3, W // 3)
            med_up = _cv2.resize(med_dist_map.astype(np.float32), (W, H), interpolation=_cv2.INTER_LINEAR)
        else:
            med_up = np.zeros((H, W), dtype=np.float32)
            w_medium = 0.0

        # ── Coarse scale (5×5 windows = 70px) ─────────────────────── #
        if w_coarse > 0 and H >= 5 and W >= 5:
            coarse_feats = cls.aggregate_spatial(query_feats, window=5)
            if ref_base is not None and ref_base.shape[0] >= 5 and ref_base.shape[1] >= 5:
                ref_coarse_flat = cls.aggregate_spatial(ref_base, window=5).reshape(-1, C).astype(np.float32)
                ref_coarse_n    = ref_coarse_flat / (np.linalg.norm(ref_coarse_flat, axis=1, keepdims=True) + 1e-8)
            else:
                ref_coarse_n = r_n
            coarse_flat = coarse_feats.reshape(-1, C).astype(np.float32)
            coarse_n    = coarse_flat / (np.linalg.norm(coarse_flat, axis=1, keepdims=True) + 1e-8)
            coarse_dist_map = cls.compute_nn_dist(coarse_n, ref_coarse_n, knn=3).reshape(H // 5, W // 5)
            coarse_up = _cv2.resize(coarse_dist_map.astype(np.float32), (W, H), interpolation=_cv2.INTER_LINEAR)
        else:
            coarse_up = np.zeros((H, W), dtype=np.float32)
            w_coarse = 0.0

        w_total = w_fine + w_medium + w_coarse
        if w_total < 1e-8:
            w_fine, w_medium, w_coarse, w_total = 1.0, 0.0, 0.0, 1.0
        combined = (w_fine * fine_dist + w_medium * med_up + w_coarse * coarse_up) / w_total

        # Image score: top-2% covers multi-patch anomaly regions
        k = max(1, int(combined.size * 0.02))
        image_score = float(np.sort(combined.ravel())[-k:].mean())

        return combined, image_score


def normalize_score_map(
    dist_map: np.ndarray,
    p_low:  float = 1.0,
    p_high: float = 99.0,
) -> np.ndarray:
    """
    Percentile-based normalisation of anomaly score map to [0, 1].
    Robust to outlier patches. Used for better pixel-level visualisation.
    """
    lo  = float(np.percentile(dist_map, p_low))
    hi  = float(np.percentile(dist_map, p_high))
    if hi <= lo:
        return np.zeros_like(dist_map, dtype=np.float32)
    return np.clip((dist_map - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

class PCAWhiteningScorer:
    """
    STRATEGY F: PCA Whitening for improved Mahalanobis distance.
    ─────────────────────────────────────────────────────────────────
    Replaces diagonal-covariance Mahalanobis with whitened NN distance.

    Why PCA whitening > diagonal Mahalanobis:
    ─────────────────────────────────────────
    DINOv2 ViT-G (1024-dim) features have strong inter-dimension correlations.
    Diagonal Mahalanobis ignores these correlations → high-variance CORRELATED
    subspaces (e.g. first few PCA components = lighting/background variation)
    dominate the distance computation.

    PCA whitening:
      1. Projects features to top-k principal components (k=384)
      2. Normalizes each PC to unit variance (whitening)
      3. After whitening: cosine distance = Mahalanobis distance with full Σ⁻¹
         because all dimensions now have equal variance and are uncorrelated

    Practical benefits at k=1 with 16K augmented patches:
      - First few PCs capture normal photometric variation (lighting, contrast)
        → after whitening, these dimensions have unit variance → anomalous
        COLOR SHIFTS appear clearly in the remaining semantic dimensions
      - Avoids catastrophic amplification of near-zero variance dimensions
        (common failure mode of diagonal Mahalanobis with small ref banks)
      - n_components=384: keeps 37.5% of dimensions, discards noise

    Reference: PaDiM (Defard et al., ICPR 2021) uses full covariance;
    PCA whitening gives equivalent results with O(k²) vs O(d²) complexity.

    Expected gain: +0.5-1.5% structural_px on all LOCO categories.
    """

    def __init__(self, n_components: int = 384):
        self.n_components = n_components
        self._pca         = None
        self._fitted      = False
        self._mu          = None   # (n_components,) float64 mean in whitened space
        self._ref_score   = None   # float — self-comparison reference score

    def fit(self, ref_patches: np.ndarray) -> None:
        """
        Fit PCA whitening transform on reference patch features.

        Parameters
        ----------
        ref_patches : (N, C) float32 — augmented reference patch bank (N >= n_components)
        """
        if ref_patches.shape[0] < self.n_components or ref_patches.shape[1] < self.n_components:
            self._fitted = False
            return
        try:
            from sklearn.decomposition import PCA
            n_comp = min(self.n_components, ref_patches.shape[0] - 1, ref_patches.shape[1])
            self._pca = PCA(n_components=n_comp, whiten=True, random_state=42)
            whitened  = self._pca.fit_transform(ref_patches.astype(np.float32))
            self._mu  = whitened.mean(0).astype(np.float64)

            # Self-comparison score: top-1% of reference distances
            diff    = whitened.astype(np.float64) - self._mu
            dists   = np.sqrt(np.sum(diff ** 2, axis=1))
            k       = max(1, int(len(dists) * 0.01))
            self._ref_score = float(np.sort(dists)[-k:].mean())
            self._fitted    = True
        except Exception as e:
            import logging as _log
            _log.getLogger(__name__).debug(f"PCAWhiteningScorer.fit failed: {e}")
            self._fitted = False

    def score_map(
        self,
        query_patches: np.ndarray,   # (H', W', C) or (N, C)
    ) -> tuple:
        """
        Compute PCA-whitened distance map.

        Returns (dist_map (H', W') or (N,), image_score float).
        Falls back gracefully if not fitted.
        """
        if not self._fitted or self._pca is None:
            if query_patches.ndim == 3:
                H, W = query_patches.shape[:2]
                return np.zeros((H, W), dtype=np.float32), 0.0
            else:
                return np.zeros(len(query_patches), dtype=np.float32), 0.0

        is_spatial = query_patches.ndim == 3
        if is_spatial:
            H, W, C = query_patches.shape
            q_flat  = query_patches.reshape(-1, C).astype(np.float32)
        else:
            q_flat = query_patches.astype(np.float32)

        try:
            q_white = self._pca.transform(q_flat).astype(np.float64)
            diff    = q_white - self._mu
            dists   = np.sqrt(np.sum(diff ** 2, axis=1)).astype(np.float32)

            if is_spatial:
                dist_map = dists.reshape(H, W)
            else:
                dist_map = dists

            k            = max(1, int(len(dists) * 0.01))
            image_score  = float(np.sort(dists)[-k:].mean())
            return dist_map, image_score

        except Exception:
            if is_spatial:
                return np.zeros((H, W), dtype=np.float32), 0.0
            return np.zeros(len(q_flat), dtype=np.float32), 0.0

    def calibrate(
        self,
        raw_score: float,
        bracket_lo: float = 0.85,
        bracket_hi: float = 1.45,
    ) -> float:
        """
        Normalize raw Mahalanobis score relative to reference self-score.
        Maps [bracket_lo × ref_score, bracket_hi × ref_score] -> [0, 1].
        """
        if not self._fitted or self._ref_score is None or self._ref_score < 1e-8:
            return 0.0
        lo  = self._ref_score * bracket_lo
        hi  = self._ref_score * bracket_hi
        return float(np.clip((raw_score - lo) / (hi - lo + 1e-9), 0.0, 1.0))

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def ref_score(self) -> Optional[float]:
        return self._ref_score
