"""
MPDD dataset adapter for SceneVAD evaluate.py pipeline.
Metal Part Defect Detection — 6 categories, MVTec-AD folder structure.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
from typing import Iterator, List, Tuple

import cv2
import numpy as np
from PIL import Image


class MPDD:
    """
    MPDD: Metal Part Defect Detection dataset.
    Folder layout mirrors MVTec-AD (train/good, test/good, test/<defect>, ground_truth/).
    GT mask naming: <stem>_mask.png or <stem>.png.
    """
    DATASET_FAMILY  = "industrial"
    _HAS_PIXEL_MASK = True
    AUPRO_ELIGIBLE  = True

    CATEGORIES = [
        "bracket_black", "bracket_brown", "bracket_white",
        "connector", "metal_plate", "tubes",
    ]

    CONSTRAINTS = {
        "bracket_black": "Normal black metal bracket without surface defects, holes, or scratches.",
        "bracket_brown": "Normal brown metal bracket without surface defects, holes, or scratches.",
        "bracket_white": "Normal white metal bracket without surface defects, holes, or scratches.",
        "connector":     "Normal metal connector without bending, breakage, color defects, or damage.",
        "metal_plate":   "Normal metal plate without bending, color anomalies, contamination, or scratches.",
        "tubes":         "Normal metal tubes without bending, folding, or squeezing deformations.",
    }

    def __init__(self, root: str, image_size: int = 448) -> None:
        self.root       = Path(root)
        self.image_size = image_size

    @property
    def categories(self) -> List[str]:
        return [c for c in self.CATEGORIES if (self.root / c).exists()]

    def get_constraint_description(self, category: str) -> str:
        return self.CONSTRAINTS.get(category, f"Normal {category} without defects.")

    def count_test_samples(self, category: str) -> int:
        test_dir = self.root / category / "test"
        if not test_dir.exists():
            return 0
        return sum(
            len(list(d.glob("*.png")) + list(d.glob("*.jpg")))
            for d in test_dir.iterdir()
            if d.is_dir()
        )

    def get_normal_references(
        self, category: str, k: int = 1, seed: int = 42
    ) -> list:
        """k=0→[], k=1→centroid, k≥2→diverse max-min selection."""
        if k == 0:
            return []
        from modules.reasoning.reference_selector import select_references
        train_dir = self.root / category / "train" / "good"
        paths     = sorted(train_dir.glob("*.png")) + sorted(train_dir.glob("*.jpg"))
        if not paths:
            raise FileNotFoundError(f"No train images: {train_dir}")
        refs = select_references(paths, k=k)
        return refs


    def get_train_pool(self, category: str, n: int = 0) -> list:
        """Return n evenly-spaced additional training images for bank expansion."""
        import numpy as np
        if n <= 0:
            return []
        train_dir = self.root / category / "train" / "good"
        paths = sorted(train_dir.glob("*.png")) + sorted(train_dir.glob("*.jpg"))
        if len(paths) <= 1:
            return []
        n_take  = min(n, len(paths) - 1)
        indices = np.linspace(1, len(paths) - 1, n_take, dtype=int)
        return [self._load_img(paths[i]) for i in indices]

    def get_test_samples(
        self, category: str
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, int]]:
        test_dir = self.root / category / "test"
        if not test_dir.exists():
            return
        for split_dir in sorted(test_dir.iterdir()):
            if not split_dir.is_dir():
                continue
            is_anomaly = split_dir.name != "good"
            gt_dir     = self.root / category / "ground_truth" / split_dir.name
            paths      = sorted(split_dir.glob("*.png")) + sorted(split_dir.glob("*.jpg"))
            for img_path in paths:
                img  = self._load_img(img_path)
                mask = self._load_gt_mask(gt_dir, img_path.stem, img.shape[:2])
                yield img, mask, int(is_anomaly)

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

    def _load_gt_mask(self, gt_dir: Path, stem: str, hw: tuple) -> np.ndarray:
        if gt_dir.exists():
            for ext in ("png", "jpg", "bmp"):
                for name in (f"{stem}_mask.{ext}", f"{stem}.{ext}"):
                    p = gt_dir / name
                    if p.exists():
                        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                        if m is not None:
                            if m.shape != hw:
                                m = cv2.resize(m, (hw[1], hw[0]),
                                               interpolation=cv2.INTER_NEAREST)
                            return (m > 128).astype(np.uint8)
        return np.zeros(hw, dtype=np.uint8)
