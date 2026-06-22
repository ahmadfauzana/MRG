"""
universal_scorer.py
═══════════════════════════════════════════════════════════════════════
UniversalScorer — Unified container for the three universal signals
of SceneVAD: MRG, FFT, and Foreground-Aware scoring.

Design
──────
All three signals share a common lifecycle:
  1. fit(ref_image, ref_bank, sam_masks, category)   — once at setup
  2. score(query_image, query_patch_feats)            — at every inference

This class encapsulates all three so that main.py interacts with
a single, clean interface instead of managing three independent
nullable objects with scattered try/except blocks.

OOP principles applied
──────────────────────
- Single Responsibility: each inner scorer handles one signal type
- Open/Closed: new universal signals can be added without touching main.py
- Dependency Inversion: main.py depends on this interface, not implementations
- Fail-safe: every signal degrades gracefully; score() never raises
- Immutability after fit: fitted state is read-only at inference time

Thread-safety: read-only after fit() completes → safe for multi-threaded inference.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from modules.fusion.mutual_grounding import MutualReferenceGrounding
try:
    from modules.fusion.fft_scorer import FFTMagnitudeScorer, FFT_CATEGORIES
except Exception:  # quarantined in lean configuration
    FFTMagnitudeScorer = None
    FFT_CATEGORIES = set()
try:
    from modules.fusion.foreground_pc1 import (
        ForegroundPC1Scorer, FOREGROUND_PC1_CATEGORIES,
    )
except Exception:
    ForegroundPC1Scorer = None
    FOREGROUND_PC1_CATEGORIES = set()
try:
    from modules.fusion.foreground_scorer import (
        ForegroundAwareScorer,
        extract_foreground_mask,
        FOREGROUND_CATEGORIES,
    )
except Exception:  # removed in lean build; PC1 foreground is the only path
    ForegroundAwareScorer = None
    extract_foreground_mask = None
    FOREGROUND_CATEGORIES = set()

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UniversalScores:
    """
    Immutable result object returned by UniversalScorer.score().

    All values are in [0, 1]; 0.0 means the signal was inactive or
    returned a baseline (normal) score.
    """
    mrg_score:      float = 0.0   # bidirectional coverage anomaly score
    mrg_forward:    float = 0.0   # forward coverage (query→ref) calibrated
    mrg_backward:   float = 0.0   # backward coverage (ref→query) calibrated
    mrg_asymmetry:  float = 0.0   # signed asymmetry ∈ [−1,1]: +→extra, −→missing
    mrg_suppress:   float = 0.0   # ∈ [0,1]: high → benign global shift, veto borderline FP
    fft_score:      float = 0.0   # phase-invariant texture frequency score
    fg_score:       float = 0.0   # foreground-restricted patch score

    def any_active(self) -> bool:
        return any([self.mrg_score, self.fft_score, self.fg_score])

    def suppression(self) -> float:
        """Distributional-shift veto strength in [0,1] (from MRG signed asymmetry)."""
        return self.mrg_suppress

    def max_score(self, mrg_w: float = 0.90,
                  fft_w: float = 0.88,
                  fg_w: float = 0.92) -> float:
        """
        Weighted maximum over active universal signals.
        Used by main.py to update structural_score via a single call.
        """
        return max(
            mrg_w * self.mrg_score,
            fft_w * self.fft_score,
            fg_w  * self.fg_score,
        )


class UniversalScorer:
    """
    Unified interface for all three universal anomaly detection signals.

    Usage
    ─────
        scorer = UniversalScorer()
        scorer.fit(ref_image, aug_bank, sam_masks, category)

        # At inference:
        scores = scorer.score(query_image, query_patch_feats)
        structural_score = max(existing_score, scores.max_score())
    """

    def __init__(
        self,
        mrg_n_ref_samples: int = 1024,
        mrg_knn:           int = 3,
        mrg_gamma:         float = 1.2,
        fft_n_bands:       int = 32,
        fg_min_area:       float = 0.05,
        fg_max_area:       float = 0.92,
        mrg_enabled:         bool = True,   # ablation: turn MRG off entirely
        mrg_use_backward:    bool = True,   # ablation: backward coverage signal
        mrg_use_signed_asym: bool = True,   # ablation: directional amplification
        mrg_use_suppression: bool = True,   # ablation: shift self-suppression + veto
        mrg_count_aware:     bool = False,  # EXPERIMENTAL count term
        fg_mode:             str  = "sam",   # 'sam' (mask-based) or 'pc1' (lean, no SAM)
        fft_enabled:         bool = True,    # lean config sets False
    ) -> None:
        self._mrg:        Optional[MutualReferenceGrounding] = None
        self._fft:        Optional[FFTMagnitudeScorer]       = None
        self._fg:         Optional[ForegroundAwareScorer]    = None

        # Calibration baselines (set during fit)
        self._mrg_ref_fwd: float = 0.05
        self._mrg_ref_bwd: float = 0.05
        self._fft_noise:   float = 0.03

        # Constructor params stored for potential re-fit
        self._mrg_enabled = mrg_enabled
        self._mrg_params = dict(
            n_ref_samples=mrg_n_ref_samples, knn=mrg_knn, gamma=mrg_gamma,
            use_backward=mrg_use_backward,
            use_signed_asym=mrg_use_signed_asym,
            use_suppression=mrg_use_suppression,
            count_aware=mrg_count_aware,
        )
        self._fft_n_bands   = fft_n_bands
        self._fg_min_area   = fg_min_area
        self._fg_max_area   = fg_max_area
        self._fg_mode = str(fg_mode).lower()
        self._fft_enabled = bool(fft_enabled)

        self._category: str = ""
        self._fitted:   bool = False

    # ─────────────────────────────────────────────────────────────────── #
    #  Setup                                                               #
    # ─────────────────────────────────────────────────────────────────── #

    def fit(
        self,
        ref_image:   np.ndarray,          # (H, W, 3) uint8
        aug_bank:    np.ndarray,           # (N, C) float32 augmented patches
        sam_masks:   list,                 # SAM mask list (may be empty)
        category:    str,
    ) -> None:
        """
        Initialise all three universal scorers from a single reference image.

        Training-free guarantee
        ───────────────────────
        Every operation in this method is a closed-form computation on
        the provided reference data — no gradient descent, no optimizer,
        no labeled anomaly data is required at any point:

          MRG:     stores L2-normalised reference patches; computes
                   kNN self-similarity statistics via _chunked_knn()
          FFT:     computes FFT spectrum of reference image (analytical)
          Foreground: extracts largest SAM mask; filters bank patches

        All three operations are independent; a failure in one does not
        prevent the others from completing.

        Parameters
        ----------
        ref_image  : reference RGB image (uint8)
        aug_bank   : domain-adaptive augmented patch bank from AugBankBuilder
        sam_masks  : SAM instance masks (used for foreground extraction only)
        category   : dataset category name (controls which signals activate)
        """
        self._category = category
        self._fitted   = False

        self._fit_mrg(aug_bank)
        self._fit_fft(ref_image, category)
        self._fit_foreground(aug_bank, sam_masks, category)

        self._fitted = True
        logger.info(
            "UniversalScorer fitted [%s]: MRG=%s, FFT=%s, FG=%s",
            category,
            "✓" if self._mrg is not None else "✗",
            "✓" if self._fft is not None else "✗",
            "✓" if self._fg  is not None else "✗",
        )

    def _fit_mrg(self, aug_bank: np.ndarray) -> None:
        """Fit MRG on the augmented reference bank."""
        if not self._mrg_enabled:
            logger.debug("MRG disabled by ablation flag; skipping fit.")
            return
        if len(aug_bank) < 64:
            logger.debug("MRG: bank too small (%d patches), skipping.", len(aug_bank))
            return
        try:
            mrg = MutualReferenceGrounding(**self._mrg_params)
            mrg.fit(aug_bank)
            self._mrg_ref_fwd, self._mrg_ref_bwd = mrg.reference_baseline(n_samples=256)
            self._mrg = mrg
            logger.debug(
                "MRG fitted: %d patches, ref_fwd=%.4f, ref_bwd=%.4f",
                len(aug_bank), self._mrg_ref_fwd, self._mrg_ref_bwd,
            )
        except Exception as exc:
            logger.warning("MRG fit failed for '%s': %s", self._category, exc)
            self._mrg = None

    def _fit_fft(self, ref_image: np.ndarray, category: str) -> None:
        """Fit FFT scorer only for periodic-texture categories."""
        if not self._fft_enabled or FFTMagnitudeScorer is None:
            return
        if category not in FFT_CATEGORIES:
            return
        try:
            fft = FFTMagnitudeScorer(n_bands=self._fft_n_bands)
            fft.fit(ref_image)
            self._fft_noise = fft.noise_baseline(ref_image)
            self._fft = fft
            logger.debug(
                "FFT scorer fitted [%s]: self_noise=%.4f", category, self._fft_noise
            )
        except Exception as exc:
            logger.warning("FFT fit failed for '%s': %s", category, exc)
            self._fft = None

    def _fit_foreground(
        self,
        aug_bank:  np.ndarray,
        sam_masks: list,
        category:  str,
    ) -> None:
        """Fit foreground scorer for metallic/complex-background categories."""
        if self._fg_mode == "pc1":
            if ForegroundPC1Scorer is None or category not in FOREGROUND_PC1_CATEGORIES:
                return
            try:
                fg = ForegroundPC1Scorer()
                fg.fit(aug_bank)
                if fg.is_fitted:
                    self._fg = fg
                    logger.debug("FG(pc1) scorer fitted [%s].", category)
            except Exception as exc:
                logger.warning("FG(pc1) fit failed for '%s': %s", category, exc)
                self._fg = None
            return
        if extract_foreground_mask is None or ForegroundAwareScorer is None:
            return
        if category not in FOREGROUND_CATEGORIES:
            return
        try:
            fg_mask = extract_foreground_mask(
                sam_masks,
                min_area_fraction=self._fg_min_area,
                max_area_fraction=self._fg_max_area,
            )
            if fg_mask is None:
                logger.debug("FG scorer: no valid foreground mask for '%s'.", category)
                return
            fg = ForegroundAwareScorer()
            fg.fit(aug_bank, fg_mask)
            if fg.is_fitted:
                self._fg = fg
                logger.debug(
                    "FG scorer fitted [%s]: %.1f%% patches in fg.",
                    category, 100.0 * fg_mask.mean(),
                )
        except Exception as exc:
            logger.warning("FG fit failed for '%s': %s", category, exc)
            self._fg = None

    # ─────────────────────────────────────────────────────────────────── #
    #  Inference                                                           #
    # ─────────────────────────────────────────────────────────────────── #

    def score(
        self,
        query_image:       np.ndarray,    # (H, W, 3) uint8
        query_patch_feats: np.ndarray,    # (H', W', C) or (N, C) float32
    ) -> UniversalScores:
        """
        Compute all active universal signals for a query image.

        Always returns a valid UniversalScores object; individual signals
        default to 0.0 if inactive or if computation fails.

        Parameters
        ----------
        query_image       : query RGB image (for FFT)
        query_patch_feats : DINOv2 patch features (for MRG and FG)

        Returns
        -------
        UniversalScores — immutable result with all signal values
        """
        mrg_score = mrg_fwd = mrg_bwd = mrg_asym = mrg_supp = 0.0
        fft_score = fg_score = 0.0

        # Flatten patch features for MRG and FG (handle both 3D and 2D input)
        if query_patch_feats.ndim == 3:
            q_flat = query_patch_feats.reshape(-1, query_patch_feats.shape[-1])
        else:
            q_flat = query_patch_feats

        mrg_fwd, mrg_bwd, mrg_asym, mrg_score, mrg_supp = self._score_mrg(q_flat)
        fft_score                               = self._score_fft(query_image)
        fg_score                                = self._score_foreground(q_flat)

        return UniversalScores(
            mrg_score    = mrg_score,
            mrg_forward  = mrg_fwd,
            mrg_backward = mrg_bwd,
            mrg_asymmetry= mrg_asym,
            mrg_suppress = mrg_supp,
            fft_score    = fft_score,
            fg_score     = fg_score,
        )

    def _score_mrg(
        self, q_flat: np.ndarray
    ) -> Tuple[float, float, float, float, float]:
        """Returns (fwd_cal, bwd_cal, signed_asymmetry, mrg_score, suppress)."""
        if self._mrg is None or not self._mrg.is_fitted:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        try:
            return self._mrg.score_calibrated(
                q_flat,
                ref_fwd=self._mrg_ref_fwd,
                ref_bwd=self._mrg_ref_bwd,
                amplify=5.0,
            )
        except Exception as exc:
            logger.debug("MRG score failed: %s", exc)
            return 0.0, 0.0, 0.0, 0.0, 0.0

    def _score_fft(self, query_image: np.ndarray) -> float:
        if self._fft is None or not self._fft.is_fitted:
            return 0.0
        try:
            return float(self._fft.score_normalized(
                query_image, ref_self_score=self._fft_noise
            ))
        except Exception as exc:
            logger.debug("FFT score failed: %s", exc)
            return 0.0

    def _score_foreground(self, q_flat: np.ndarray) -> float:
        if self._fg is None or not self._fg.is_fitted:
            return 0.0
        if self._fg_mode == "pc1":
            try:
                return float(self._fg.score_pc1(q_flat))
            except Exception as exc:
                logger.debug("FG(pc1) score failed: %s", exc)
                return 0.0
        try:
            fg_bank = self._fg.get_fg_bank()
            if fg_bank is None or len(fg_bank) == 0:
                return 0.0
            from modules.fusion.anomaly_scorer import MultiScalePatchAggregator as _MSP
            q_n = q_flat / (np.linalg.norm(q_flat, axis=1, keepdims=True) + 1e-8)
            r_n = fg_bank / (np.linalg.norm(fg_bank, axis=1, keepdims=True) + 1e-8)
            dists = _MSP.compute_nn_dist(q_n, r_n, knn=3)
            # Self-score for calibration
            self_d = float(np.sort(dists)[:max(1, len(dists) // 5)].mean())
            top_d  = float(np.sort(dists)[-max(1, int(len(dists) * 0.02)):].mean())
            if self_d < 1e-8:
                return 0.0
            return float(np.clip((top_d - self_d) / self_d, 0.0, 1.0))
        except Exception as exc:
            logger.debug("FG score failed: %s", exc)
            return 0.0

    # ─────────────────────────────────────────────────────────────────── #
    #  Properties                                                          #
    # ─────────────────────────────────────────────────────────────────── #

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def mrg_active(self) -> bool:
        return self._mrg is not None and self._mrg.is_fitted

    @property
    def fft_active(self) -> bool:
        return self._fft is not None and self._fft.is_fitted

    @property
    def fg_active(self) -> bool:
        return self._fg is not None and self._fg.is_fitted

    @property
    def active_signals(self) -> list:
        return [s for s, ok in [
            ("mrg", self.mrg_active),
            ("fft", self.fft_active),
            ("fg",  self.fg_active),
        ] if ok]
