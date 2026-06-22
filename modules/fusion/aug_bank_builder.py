"""
aug_bank_builder.py
═══════════════════════════════════════════════════════════════════════
AugBankBuilder — Unified, domain-adaptive reference bank construction.

Purpose
───────
The augmented patch bank is the single most important data structure
in SceneVAD: it determines what "normal" means for all downstream
distance computations (MRG, Mahalanobis, PCA, patch-kNN).

Previously, bank construction was scattered across main.py with
LOCO-only gating (`if category in _LOCO_CATEGORIES`). This meant:
  - Non-LOCO categories used only the 16-rotation bank
  - MRG for non-LOCO relied on a fallback path built separately
  - Phase crops and CLAHE were not applied consistently

This class centralises all bank construction behind a single interface,
applied uniformly to ALL datasets. Each category automatically receives
the optimal augmentation strategy for its domain.

Domain strategy selection (from reference_augmentor.py)
────────────────────────────────────────────────────────
  PERIODIC_TEXTURE_CATEGORIES  → 24-aug + 6 phase-shifted crops
  MEDICAL_DATASETS             → 24-aug + 4 CLAHE/equalization
  _NO_GEOMETRIC_CATEGORIES     → 16 photometric only (no rotation)
  All others                   → 24-aug (16 photometric + 8 geometric)

OOP principles
──────────────
  Encapsulation: bank size, augmentation strategy, and statistics are
    internal; callers only see fit() and get_bank().
  Single responsibility: this class builds banks; it does not score.
  Immutability: the bank is read-only after build(); re-call build()
    to update (e.g., when k>1 references are provided).
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from modules.reasoning.reference_augmentor import build_augmented_bank_universal
from modules.fusion.anomaly_scorer import PatchMahalanobisScorer, PCAWhiteningScorer

logger = logging.getLogger(__name__)


class AugBankBuilder:
    """
    Builds and owns the augmented reference patch bank for one category.

    Usage
    ─────
        builder = AugBankBuilder(n_pca_components=384)
        builder.build(ref_images, feature_extractor, category)

        bank    = builder.bank        # (N, C) float32
        mahal   = builder.mahal       # PatchMahalanobisScorer
        pca     = builder.pca         # PCAWhiteningScorer
    """

    def __init__(self, n_pca_components: int = 384) -> None:
        self._bank:   Optional[np.ndarray]           = None
        self._mahal:  Optional[PatchMahalanobisScorer] = None
        self._pca:    Optional[PCAWhiteningScorer]     = None
        self._n_pca   = n_pca_components
        self._built   = False

    def build(
        self,
        ref_images:        List[np.ndarray],
        feature_extractor,
        category:          str,
    ) -> None:
        """
        Build the augmented bank for all provided reference images and
        fit Mahalanobis + PCA scorers on the result.

        For k>1 references, banks from each image are concatenated.
        All images receive the same domain-appropriate augmentation set.

        Parameters
        ----------
        ref_images        : list of (H, W, 3) uint8 reference images
        feature_extractor : FeatureExtractor instance
        category          : dataset category name
        """
        if not ref_images:
            logger.warning("AugBankBuilder: no reference images provided.")
            return

        banks: List[np.ndarray] = []
        for img in ref_images:
            try:
                b = build_augmented_bank_universal(img, feature_extractor, category)
                if b is not None and len(b) > 0:
                    banks.append(b)
            except Exception as exc:
                logger.warning(
                    "AugBankBuilder: failed on one ref image for '%s': %s", category, exc
                )

        if not banks:
            logger.error("AugBankBuilder: all reference images failed for '%s'.", category)
            return

        self._bank = (
            np.concatenate(banks, axis=0).astype(np.float32)
            if len(banks) > 1
            else banks[0]
        )
        self._built = True

        logger.info(
            "AugBankBuilder [%s]: %d patches from %d reference(s).",
            category, len(self._bank), len(ref_images),
        )
        self._fit_scorers()

    def _fit_scorers(self) -> None:
        """
        Compute closed-form statistics from the reference patch bank.

        Training-free guarantee
        ───────────────────────
        All operations below are closed-form computations on the
        reference bank — no gradient descent, no optimizer, no labels:

          Mahalanobis: computes per-dimension mean μ and variance σ²
            of reference patches. Equivalent to fitting a diagonal
            Gaussian — a single closed-form pass (O(N×C)).

          PCA whitening: computes the top-k singular vectors of the
            reference patch covariance via sklearn SVD (LAPACK dgesdd).
            PaDiM~(Defard et al., ICPR 2021) uses the same approach and
            is accepted as training-free throughout the VAD literature.

        Neither scorer uses labeled anomaly data or any optimization loop.
        """
        if self._bank is None or len(self._bank) < self._n_pca:
            return

        # Diagonal Gaussian (mean + variance): O(N×C) closed-form
        try:
            ms = PatchMahalanobisScorer()
            ms.fit(self._bank)
            self._mahal = ms
            logger.debug("AugBankBuilder: Mahalanobis (diagonal Gaussian) fitted.")
        except Exception as exc:
            logger.warning("AugBankBuilder: Mahalanobis fit failed: %s", exc)

        # SVD-based PCA whitening: closed-form, no gradient descent
        try:
            pca = PCAWhiteningScorer(n_components=self._n_pca)
            pca.fit(self._bank)
            if pca.is_fitted:
                self._pca = pca
                logger.debug("AugBankBuilder: PCA whitening (SVD) fitted.")
        except Exception as exc:
            logger.warning("AugBankBuilder: PCA fit failed: %s", exc)

    def append_pool(self, pool_bank: np.ndarray) -> None:
        """
        Append extra reference patches (extra_ref_pool_n > 0).
        Not "training" — no gradient descent. Expands the closed-form
        kNN reference bank with additional normal-image patches.
        Re-fits scorers after appending.
        """
        if pool_bank is None or len(pool_bank) == 0:
            return
        if self._bank is None:
            self._bank = pool_bank.astype(np.float32)
        else:
            self._bank = np.concatenate([self._bank, pool_bank], axis=0)
        self._fit_scorers()
        logger.info("AugBankBuilder: pool appended → %d total patches.", len(self._bank))

    # ─────────────────────────────────────────────────────────────────── #
    #  Read-only properties                                                #
    # ─────────────────────────────────────────────────────────────────── #

    @property
    def bank(self) -> Optional[np.ndarray]:
        return self._bank

    @property
    def mahal(self) -> Optional[PatchMahalanobisScorer]:
        return self._mahal

    @property
    def pca(self) -> Optional[PCAWhiteningScorer]:
        return self._pca

    @property
    def is_built(self) -> bool:
        return self._built and self._bank is not None

    @property
    def n_patches(self) -> int:
        return len(self._bank) if self._bank is not None else 0

    @property
    def mahal_ref_score(self) -> float:
        """Reference self-comparison score for Mahalanobis calibration."""
        if self._mahal is None or not self._mahal.is_fitted or self._bank is None:
            return 32.0
        try:
            cal_patches = self._bank[:1024].reshape(32, 32, -1)
            _, ref_score = self._mahal.score_map(cal_patches)
            return float(ref_score)
        except Exception:
            return 32.0
