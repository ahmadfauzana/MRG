"""
VisA (Visual Anomaly) Dataset Adapter for SceneVAD.

Dataset layout:
    VisA/
      split_csv/1cls.csv          ← single CSV for ALL 12 categories
      candle/
        Data/Images/Normal/       train + test normal images
        Data/Images/Anomaly/      test anomaly images
        Data/Masks/Anomaly/       pixel-level GT masks
      capsules/ ...               (same structure per category)

CSV format (split_csv/1cls.csv):
    object, split, label, image, mask
    candle, train, normal, candle/Data/Images/Normal/0836.JPG, ""
    candle, test,  anomaly, candle/Data/Images/Anomaly/000.JPG, candle/Data/Masks/Anomaly/000.png
"""
from __future__ import annotations
import csv
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from pathlib import Path
from typing import Iterator, List, Tuple


CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum",
    "fryum", "macaroni1", "macaroni2",
    "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]

_CSV_CANDIDATES = [
    "split_csv/1cls.csv",
    "split_csv/2cls_fewshot.csv",
    "split_csv/2cls_highshot.csv",
    "1cls.csv",
]


def _find_csv(root: Path) -> Path:
    """Locate the split CSV file under root."""
    for candidate in _CSV_CANDIDATES:
        p = root / candidate
        if p.exists():
            return p
    raise FileNotFoundError(
        f"VisA split CSV not found under {root}.\n"
        f"Expected one of: {[str(root/c) for c in _CSV_CANDIDATES]}"
    )


class VisA:
    """
    VisA dataset adapter compatible with SceneVAD evaluate.py pipeline.
    Reads split information from split_csv/1cls.csv.
    """
    DATASET_FAMILY  = "industrial"
    _HAS_PIXEL_MASK = True
    AUPRO_ELIGIBLE  = True

    def __init__(self, root: str, image_size: int = 448) -> None:
        self.root       = Path(root)
        self.image_size = image_size
        self._csv_path  = _find_csv(self.root)
        self._cache: dict = {}  # {category: {train: [...], test: [...]}}

    @property
    def categories(self) -> List[str]:
        return [c for c in CATEGORIES if (self.root / c).exists()]

    def _read_csv(self, category: str) -> dict:
        """Parse CSV once per category, cache result."""
        if category in self._cache:
            return self._cache[category]
        data = {"train": [], "test": []}
        with open(self._csv_path, newline="") as f:
            for row in csv.DictReader(f):
                if row["object"] != category:
                    continue
                entry = {
                    "img_path":  self.root / row["image"],
                    "mask_path": self.root / row["mask"] if row["mask"] else None,
                    "label":     0 if row["label"] == "normal" else 1,
                }
                split = row["split"]  # "train" or "test"
                if split in data:
                    data[split].append(entry)
        self._cache[category] = data
        return data

    def get_constraint_description(self, category: str) -> str:
        clean = category.replace("_", " ")
        return (
            f"A normal {clean} specimen without any surface defects, "
            f"cracks, contamination, or structural damage."
        )

    def count_test_samples(self, category: str) -> int:
        return len(self._read_csv(category)["test"])

    def get_normal_references(
        self, category: str, k: int = 1, seed: int = 42
    ) -> List[np.ndarray]:
        """k=0→[], k=1→centroid, k≥2→diverse max-min selection."""
        if k == 0:
            return []
        from modules.reasoning.reference_selector import select_references
        train_entries = self._read_csv(category)["train"]
        paths = [e["img_path"] for e in train_entries if e["label"] == 0]
        if not paths:
            raise FileNotFoundError(f"No training images for {category}")
        return select_references(paths, k=k, image_size=self.image_size)

    def get_train_pool(self, category: str, n: int = 0) -> List[np.ndarray]:
        """Return n evenly-spaced additional training images for bank expansion."""
        if n <= 0:
            return []
        train_entries = self._read_csv(category)["train"]
        paths = [e["img_path"] for e in train_entries if e["label"] == 0]
        if len(paths) <= 1:
            return []
        import numpy as _np
        n_take  = min(n, len(paths) - 1)
        indices = _np.linspace(1, len(paths) - 1, n_take, dtype=int)
        return [self._load(paths[i]) for i in indices]

    def get_test_samples(
        self, category: str
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, int]]:
        """Yield (image, gt_mask, label) for all test images."""
        for entry in self._read_csv(category)["test"]:
            img  = self._load(entry["img_path"])
            mask = self._load_mask(entry["mask_path"], img.shape[:2])
            yield img, mask, entry["label"]

    # ── Private helpers ────────────────────────────────────────────────── #

    def _load(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (self.image_size, self.image_size):
            img = cv2.resize(img, (self.image_size, self.image_size),
                             interpolation=cv2.INTER_LANCZOS4)
        return img

    def _load_mask(
        self, mask_path, hw: tuple
    ) -> np.ndarray:
        if mask_path and Path(mask_path).exists():
            m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                if m.shape != hw:
                    m = cv2.resize(m, (hw[1], hw[0]),
                                   interpolation=cv2.INTER_NEAREST)
                return (m > 0).astype(np.uint8)   # VisA masks: 1=anomaly, 0=normal
        return np.zeros(hw, dtype=np.uint8)
