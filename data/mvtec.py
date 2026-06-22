"""MVTec AD dataset loader."""

from __future__ import annotations
import numpy as np
from pathlib import Path
from PIL import Image
from typing import List, Tuple, Iterator


class MVTecAD:
    CATEGORIES = [
        "bottle","cable","capsule","carpet","grid","hazelnut",
        "leather","metal_nut","pill","screw","tile","toothbrush",
        "transistor","wood","zipper",
    ]
    DATASET_FAMILY  = "industrial"
    _HAS_PIXEL_MASK = True
    AUPRO_ELIGIBLE  = True

    def __init__(self, root: str, image_size: int = 448):
        self.root       = Path(root)
        self.image_size = image_size

    @property
    def categories(self) -> List[str]:
        return [c for c in self.CATEGORIES if (self.root / c).exists()]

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
        return [self._load(paths[i]) for i in indices]

    def count_test_samples(self, category: str) -> int:
        test_dir = self.root / category / "test"
        if not test_dir.exists():
            return 0
        return sum(
            len(list(d.glob("*.png")) + list(d.glob("*.jpg")))
            for d in test_dir.iterdir() if d.is_dir()
        )

    def get_test_samples(
        self, category: str
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, int]]:
        test_dir = self.root / category / "test"
        if not test_dir.exists():
            return
        for split in sorted(test_dir.iterdir()):
            is_anomaly = split.name != "good"
            gt_dir     = self.root / category / "ground_truth" / split.name
            for img_path in sorted(split.glob("*.png")) + sorted(split.glob("*.jpg")):
                img = self._load(img_path)
                gt  = self._load_gt(gt_dir, img_path.stem, img.shape[:2])
                yield img, gt, int(is_anomaly)

    def _load(self, path: Path) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
        return np.array(img)

    def _load_gt(self, gt_dir: Path, stem: str, hw: tuple) -> np.ndarray:
        """
        Load ground-truth mask.

        MVTec AD names masks with a _mask suffix:
            test image : test/bent/000.png
            gt mask    : ground_truth/bent/000_mask.png
        Other datasets (VisA) omit the suffix.
        Try both so this loader works across datasets.
        """
        if gt_dir.exists():
            for ext in ("png", "jpg", "bmp"):
                for candidate in (f"{stem}_mask.{ext}", f"{stem}.{ext}"):
                    p = gt_dir / candidate
                    if p.exists():
                        gt = Image.open(p).convert("L")
                        gt = gt.resize((hw[1], hw[0]), Image.NEAREST)
                        return (np.array(gt) > 128).astype(np.uint8)
        return np.zeros(hw, dtype=np.uint8)
