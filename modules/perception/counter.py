"""
Soft object counter using CountGD (text-prompted, training-free).
Falls back to SAM-mask enumeration when CountGD is unavailable.
"""

from __future__ import annotations
import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)


class SoftCounter:
    """
    Given an image and a text label, returns a soft count
    and confidence score.
    """

    def __init__(self, config: dict, memory_manager):
        self.config = config
        self.mm = memory_manager
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._model = None
        self._backend = "mask_fallback"  # tracks which backend is active

        if config.get("countgd", {}).get("enabled", False):
            self._load_countgd()
        else:
            logger.info("CountGD disabled in config. Using mask-based fallback counter.")

    def _load_countgd(self):
        """
        Try to load CountGD. On failure, silently degrade to the
        mask-based fallback — no WARNING is emitted because the
        fallback is a fully supported code path, not an error.
        """
        try:
            import countgd
            self._model   = countgd.CountGD().to(self.device).eval()
            self._backend = "countgd"
            logger.info("CountGD loaded.")
        except ImportError:
            # Package not installed — expected in environments that only
            # have the mask-based fallback configured.
            logger.info(
                "CountGD package not found. "
                "Using mask-based fallback counter (expected if not installed)."
            )
        except Exception as e:
            # Unexpected error — worth a warning, but still recoverable.
            logger.warning(
                f"CountGD failed to load ({e}). "
                "Falling back to mask-based counter."
            )

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def count(self, image: np.ndarray, label: str):
        """
        Returns (estimated_count: float, confidence: float).
        Dispatches to CountGD when available, otherwise mask fallback.
        """
        if self._model is not None:
            return self._countgd_count(image, label)
        return self._mask_fallback_count(image, label)

    def count_from_masks(self, masks: list, label: str):
        """
        Simple counting from pre-computed segmentation masks.
        Returns (count: float, confidence: float).
        """
        relevant = [m for m in masks if m.any()]
        return float(len(relevant)), 0.8

    @property
    def backend(self) -> str:
        """Returns the name of the active counting backend."""
        return self._backend

    # ------------------------------------------------------------------ #
    #  Internal                                                            #
    # ------------------------------------------------------------------ #

    def _countgd_count(self, image: np.ndarray, label: str):
        try:
            from PIL import Image as PILImage
            import torchvision.transforms as T

            pil = PILImage.fromarray(image)
            transform = T.Compose([
                T.Resize((448, 448)),
                T.ToTensor(),
            ])
            img_t = transform(pil).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self._model(img_t, text=label)

            count = float(output["count"].item())
            conf  = float(output.get("confidence", torch.tensor(0.8)).item())
            return count, conf

        except Exception as e:
            logger.warning(f"CountGD inference failed ({e}). Falling back to mask counter.")
            return self._mask_fallback_count(image, label)

    def _mask_fallback_count(self, image: np.ndarray, label: str):
        """
        Use Otsu-thresholded connected-component analysis as a crude
        count estimate. Confidence is deliberately low (0.5) to signal
        to downstream fusion that this is a rough estimate.
        """
        import cv2

        gray = image.mean(axis=2).astype(np.uint8)
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        n_labels, _, _, _ = cv2.connectedComponentsWithStats(binary)
        # connectedComponentsWithStats counts background as label 0
        count = float(max(0, n_labels - 1))
        return count, 0.5