"""
Base adapter providing the evaluate.py dataset interface.
Wraps datasets/ loaders (meta.json format) to work with evaluate.py.

Required interface for evaluate.py:
  .categories                              -> list[str]
  .get_normal_references(cat, k, seed)     -> list[ndarray (H,W,3)]
  .get_constraint_description(cat)         -> str
  .get_test_samples(cat)                   -> generator of (img, gt_mask, label)
  .count_test_samples(cat)                 -> int

gt_mask shape: (H, W) uint8 — zeros for no-mask datasets (auroc_px -> 0.0)
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


class _MetaJSONAdapter:
    """
    Adapter for datasets that use meta.json format (BrainMRI, RESC, etc.).

    Subclasses set:
      CATEGORY         – single string category name
      CONSTRAINT       – text description of normality for the LLM
      _HAS_PIXEL_MASK  – True if anomalous images carry per-pixel GT masks;
                         False disables px-AUROC and AUPRO for this dataset
      DATASET_FAMILY   – one of "medical" | "industrial" | "loco"
                         Controls which metrics evaluate.py computes:
                           "medical"    → img-AUROC + img-F1 always;
                                          px-AUROC only when _HAS_PIXEL_MASK;
                                          AUPRO suppressed (diffuse lesions
                                          break the connected-component assumption)
                           "industrial" → img-AUROC + img-F1 always;
                                          px-AUROC + AUPRO when _HAS_PIXEL_MASK
                           "loco"       → handled by MVTecLOCO loader directly
      AUPRO_ELIGIBLE   – True/False override; when False, AUPRO is skipped even
                         if _HAS_PIXEL_MASK is True (e.g. diffuse medical masks).
                         Defaults to True for "industrial", False for "medical".
    """
    CATEGORY:         str  = ""
    CONSTRAINT:       str  = "Normal image without anomalies."
    _HAS_PIXEL_MASK:  bool = True
    DATASET_FAMILY:   str  = "industrial"   # "medical" | "industrial" | "loco"
    AUPRO_ELIGIBLE:   bool = True           # overridden to False in medical adapters

    def __init__(self, root: str, image_size: int = 448) -> None:
        self.root       = Path(root)
        self.image_size = image_size
        meta_path = self.root / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"meta.json not found: {meta_path}")
        with open(meta_path) as f:
            all_meta = json.load(f)
        self._train = all_meta["train"][self.CATEGORY]
        self._test  = all_meta["test"][self.CATEGORY]

    @property
    def categories(self) -> List[str]:
        return [self.CATEGORY]

    def get_constraint_description(self, category: str) -> str:
        return self.CONSTRAINT

    def count_test_samples(self, category: str) -> int:
        return len(self._test)

    def get_normal_references(
        self, category: str, k: int = 1, seed: int = 42
    ) -> list:
        """
        Select k diverse normal training images as references.

        k=0 → [] (zero-shot)
        k=1 → centroid (most representative, seed-independent)
        k=2 → centroid + polar (maximum brightness spread)
        k≥3 → greedy max-min selection (diverse coverage)
        """
        if k == 0:
            return []
        from modules.reasoning.reference_selector import select_references
        # Try meta.json _train_items first (medical/meta datasets)
        if hasattr(self, "_train_items") and self._train_items:
            paths = [self.root / x["img_path"] for x in self._train_items
                     if x.get("split", "train") == "train"]
        else:
            # Fallback: scan train/normal subdirs (medical image adapters)
            paths = []
            for d_name in ["train", "Train", "training", "normal", "Normal"]:
                d = self.root / d_name
                if d.exists():
                    for ext in ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG"]:
                        paths += sorted(d.rglob(ext))
                    if paths:
                        break
        if not paths:
            raise FileNotFoundError(
                f"No training images found for {self.__class__.__name__} at {self.root}")
        return select_references(paths, k=k, image_size=self.image_size, seed=seed)

    def get_train_pool(self, category: str, n: int = 0) -> List[np.ndarray]:
        """
        Return up to n ADDITIONAL training images (beyond k=1 reference)
        for memory bank expansion. Images are centroid-sorted then spread
        evenly across the training set for maximum diversity.

        Parameters
        ----------
        n : number of additional training images (0 = disabled)

        Returns
        -------
        list of (H, W, 3) uint8 RGB arrays (may be shorter than n if not enough train images)
        """
        if n <= 0:
            return []
        paths = [self.root / x["img_path"] for x in self._train]
        if len(paths) <= 1:
            return []
        # Evenly spaced indices across training set for maximum diversity
        import numpy as np
        n_take  = min(n, len(paths) - 1)   # leave at least 1 for k=1 reference
        indices = np.linspace(1, len(paths) - 1, n_take, dtype=int)
        return [self._load_img(paths[i]) for i in indices]

    def get_test_samples(
        self, category: str
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, int]]:
        for item in self._test:
            img_path = self.root / item["img_path"]
            label    = int(item["anomaly"])
            img      = self._load_img(img_path)

            if self._HAS_PIXEL_MASK and label == 1 and item.get("mask_path", ""):
                mpath = self.root / item["mask_path"]
                gt = self._load_mask(mpath, img.shape[:2])
            else:
                gt = np.zeros(img.shape[:2], dtype=np.uint8)
            yield img, gt, label

    # ── helpers ─────────────────────────────────────────────────────── #

    def _load_img(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (self.image_size, self.image_size):
            img = cv2.resize(img, (self.image_size, self.image_size),
                             interpolation=cv2.INTER_LANCZOS4)
        return img

    def _load_mask(self, path: Path, hw: tuple) -> np.ndarray:
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if m is None:
            return np.zeros(hw, dtype=np.uint8)
        if m.shape != hw:
            m = cv2.resize(m, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
        return (m > 0).astype(np.uint8)
