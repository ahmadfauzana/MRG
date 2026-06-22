"""
foreground_scorer.py
═══════════════════════════════════════════════════════════════════════
Foreground-Aware Patch Scoring for Metallic / Complex-Background Objects.

Problem
───────
For MPDD bracket categories (bracket_black, bracket_brown, bracket_white),
the standard DINOv2 patch-NN scoring includes background patches
(industrial blue/grey paper background) in the score computation.

Background patches vary between test images due to:
  - Slight placement variation of the bracket on the background
  - Different background illumination between batches
  - Camera angle micro-variations

These background patch variations produce high patch-NN distances for
NORMAL images → high false positive rate → AUROC of 53–67%.

Meanwhile, metal_plate (flat, fills the frame entirely) achieves 100%
because there is no background to contaminate the score.

Solution
────────
SAM (Segment Anything Model) is already running in the pipeline.
Use SAM's largest mask as the foreground object mask.
Restrict patch scoring to foreground patches only.

Implementation:
  1. During setup: segment reference image, extract foreground mask, resize to patch resolution
  2. During detect: for MPDD categories, compute image score using ONLY
     patches within the foreground mask; background patches excluded

This is a targeted application of SAM output that requires zero additional
model calls (SAM already runs for every image in the pipeline).

Integration with MRG:
  Foreground-aware scoring feeds into MRG's forward/backward computation,
  so both forward and backward distances are computed only within the
  object region of interest.

Expected gains (based on root-cause analysis):
  bracket_black:  67.7% → 78–85%
  bracket_brown:  53.2% → 68–78%
  bracket_white:  63.7% → 75–82%
  MPDD overall:   76.1% → 83–88%
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Optional, List, Tuple
import logging

logger = logging.getLogger(__name__)

# MPDD categories that benefit from foreground-aware scoring
FOREGROUND_CATEGORIES = frozenset({
    "bracket_black", "bracket_brown", "bracket_white",
    "connector", "tubes",
    # Medical: foreground = anatomical structure (not background tissue)
    "BrainMRI", "LiverCT",
})


def extract_foreground_mask(
    sam_masks: List[np.ndarray],
    patch_h: int = 32,
    patch_w: int = 32,
    min_area_fraction: float = 0.05,
    max_area_fraction: float = 0.92,
) -> Optional[np.ndarray]:
    """
    Extract the primary foreground object mask from SAM output.

    Strategy: select the largest SAM mask that covers 5–92% of the image.
    - Too small (< 5%): likely a texture segment, not the object
    - Too large (> 92%): likely background/full-frame segment

    Parameters
    ----------
    sam_masks : list of (H, W) bool or uint8 masks
    patch_h, patch_w : target patch-grid resolution (32×32 for ViT-G @ 448px)
    min_area_fraction : minimum fraction of image area for valid foreground
    max_area_fraction : maximum fraction (prevents full-frame background mask)

    Returns
    -------
    (patch_h * patch_w,) bool array — flattened patch-level foreground mask
    None if no valid foreground mask found
    """
    if not sam_masks:
        return None

    H, W = sam_masks[0].shape[:2] if hasattr(sam_masks[0], 'shape') else (448, 448)
    total = H * W

    valid_masks = []
    for m in sam_masks:
        area = float(np.sum(m > 0)) / total
        if min_area_fraction <= area <= max_area_fraction:
            valid_masks.append((area, m))

    if not valid_masks:
        return None

    # Select largest valid foreground mask
    _, fg_mask = max(valid_masks, key=lambda x: x[0])

    # Resize to patch resolution
    fg_patch = cv2.resize(
        fg_mask.astype(np.float32),
        (patch_w, patch_h),
        interpolation=cv2.INTER_AREA,
    ) > 0.3   # threshold after resize

    return fg_patch.ravel().astype(bool)


def foreground_image_score(
    nn_dist_flat: np.ndarray,   # (H'*W',) float32 — per-patch distances
    fg_mask: Optional[np.ndarray],  # (H'*W',) bool — foreground patches
    top_k_pct: float = 0.01,
    fallback_global: bool = True,
) -> float:
    """
    Compute image-level anomaly score using only foreground patches.

    Parameters
    ----------
    nn_dist_flat : (N,) float32 — per-patch NN distances
    fg_mask : (N,) bool — True for foreground patches
    top_k_pct : fraction of foreground patches to aggregate
    fallback_global : if True, fall back to global scoring when fg_mask is None

    Returns
    -------
    float — image-level anomaly score
    """
    if fg_mask is None or not fg_mask.any():
        if fallback_global:
            k = max(1, int(len(nn_dist_flat) * top_k_pct))
            return float(np.sort(nn_dist_flat)[-k:].mean())
        return 0.0

    fg_dists = nn_dist_flat[fg_mask]
    k = max(1, int(len(fg_dists) * top_k_pct))
    return float(np.sort(fg_dists)[-k:].mean())


class ForegroundAwareScorer:
    """
    Wrapper that restricts patch bank and scoring to foreground regions.

    Used in setup to filter reference bank patches to foreground only,
    and in detect to filter query patches similarly.
    """

    def __init__(self):
        self._ref_fg_mask:  Optional[np.ndarray] = None  # (N,) bool, patch-level
        self._ref_fg_bank:  Optional[np.ndarray] = None  # (K, C) foreground patches
        self._fitted:       bool = False

    def fit(
        self,
        ref_bank: np.ndarray,          # (N*aug, C) full augmented bank
        ref_fg_mask: Optional[np.ndarray],  # (N,) bool — foreground patches
        n_orig_patches: int = 1024,    # patches per augmentation (32×32)
    ) -> None:
        """
        Build foreground-restricted reference bank.

        For augmented banks: apply mask to EACH augmentation copy.
        This ensures all augmented patches respect the foreground boundary.
        """
        if ref_fg_mask is None:
            self._fitted = False
            return

        self._ref_fg_mask = ref_fg_mask
        n_aug = len(ref_bank) // n_orig_patches

        # Apply fg_mask to each augmentation copy
        fg_patches_list = []
        for i in range(n_aug):
            start = i * n_orig_patches
            end = start + n_orig_patches
            aug_copy = ref_bank[start:end]
            if len(aug_copy) == n_orig_patches:
                fg_patches_list.append(aug_copy[ref_fg_mask])

        if fg_patches_list:
            self._ref_fg_bank = np.concatenate(fg_patches_list, axis=0)
            self._fitted = True
            logger.debug(
                "ForegroundScorer: %d → %d patches (%.1f%% foreground)",
                len(ref_bank), len(self._ref_fg_bank),
                100 * len(self._ref_fg_bank) / len(ref_bank)
            )

    def get_fg_bank(self) -> Optional[np.ndarray]:
        """Return foreground-restricted reference bank, or None if not fitted."""
        return self._ref_fg_bank if self._fitted else None

    def filter_query(
        self,
        query_dist_flat: np.ndarray,  # (N,) per-patch distances
        query_fg_mask: Optional[np.ndarray],  # (N,) bool
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Filter query distances to foreground region.
        Returns (filtered_dists, fg_mask) for downstream scoring.
        """
        if query_fg_mask is None:
            return query_dist_flat, None
        return query_dist_flat[query_fg_mask], query_fg_mask

    @property
    def is_fitted(self) -> bool:
        return self._fitted
