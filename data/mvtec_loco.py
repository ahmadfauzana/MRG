"""
MVTec LOCO dataset loader.

Key design decisions vs. original:
─────────────────────────────────
1. get_test_samples() yields a 4-tuple: (image, gt_mask, label, anomaly_type)
   anomaly_type ∈ {"good", "logical_anomalies", "structural_anomalies"}

   WHY:
   MVTec LOCO has TWO distinct anomaly subtypes with different pixel-level GT:
     structural_anomalies → have per-pixel binary GT masks (like MVTec AD)
     logical_anomalies    → have NO pixel GT (constraint violations are image-level)
   
   The original 3-tuple loader yields gt_mask=zeros for logical anomalies, then
   compute_pixel_auroc flattens everything together → auroc_px collapses to 0.0
   because the anomaly_map for logical anomalies is random noise while gt=zeros.
   
   Solution: expose anomaly_type so evaluate.py can:
     a) compute px_auroc ONLY on structural anomalies (correct LOCO protocol)
     b) generate scene-graph-based pseudo-maps for logical anomalies separately

2. Separate structural / logical test sample iterators for targeted evaluation.

3. evaluate.py detects the 4-tuple via duck-typing and routes accordingly.
"""

from __future__ import annotations
import os
import random
import numpy as np
from pathlib import Path
from PIL import Image
from typing import List, Tuple, Iterator, Optional


class MVTecLOCO:
    CATEGORIES = [
        "breakfast_box", "juice_bottle", "pushpins",
        "screw_bag", "splicing_connectors",
    ]
    DATASET_FAMILY  = "loco"
    _HAS_PIXEL_MASK = True   # structural anomalies have GT masks; logical do not
    AUPRO_ELIGIBLE  = True   # structural subset only (handled in evaluate.py)
    CONSTRAINT_DESCRIPTIONS = {
        "breakfast_box":       "Box contains fixed ratio of oranges, nectarines, cereals, banana chips, almonds",
        "juice_bottle":        "Bottle has consistent liquid color matching fruit tag label",
        "pushpins":            "Exactly 15 pushpins in the plastic box",
        "screw_bag":           "Bag contains 1 long screw, 1 short screw, 2 nuts, 2 washers",
        "splicing_connectors": "Two connectors linked by one cable; color matches clamp count; mirror symmetry",
    }

    def __init__(self, root: str, image_size: int = 448):
        self.root       = Path(root)
        self.image_size = image_size

    @property
    def categories(self) -> List[str]:
        return self.CATEGORIES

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


    def get_test_samples(
        self, category: str
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, int, str]]:
        """
        Yields (image, gt_mask, label, anomaly_type).

        label        : 0 = normal, 1 = anomaly
        anomaly_type : "good" | "logical_anomalies" | "structural_anomalies"

        gt_mask behaviour:
          - good / structural_anomalies : binary H×W mask (zeros if no GT file)
          - logical_anomalies           : zeros (no pixel GT exists by design)

        The 4th element (anomaly_type) allows evaluate.py to:
          1. Compute auroc_px ONLY on structural anomalies + good images
             (correct MVTec LOCO evaluation protocol from the paper).
          2. Use scene-graph / rule scores for logical anomaly detection
             without polluting the pixel-level metric with zero-GT images.
        """
        test_dir = self.root / category / "test"
        if not test_dir.exists():
            return
        for split in sorted(test_dir.iterdir()):
            is_anomaly   = split.name != "good"
            anomaly_type = split.name  # "good" | "logical_anomalies" | "structural_anomalies"
            gt_dir       = self.root / category / "ground_truth" / split.name

            for img_path in sorted(split.glob("*.png")) + sorted(split.glob("*.jpg")):
                img = self._load(img_path)
                # Only load GT mask for structural anomalies and good images.
                # Logical anomalies have no pixel GT by design — return zeros.
                if anomaly_type == "logical_anomalies":
                    gt = np.zeros(img.shape[:2], dtype=np.uint8)
                else:
                    gt = self._load_gt(gt_dir, img_path.stem, img.shape[:2])
                yield img, gt, int(is_anomaly), anomaly_type


    def count_test_samples(self, category: str) -> int:
        test_dir = self.root / category / "test"
        if not test_dir.exists():
            return 0
        return sum(
            len(list(d.glob("*.png")) + list(d.glob("*.jpg")))
            for d in test_dir.iterdir() if d.is_dir()
        )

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

    def get_constraint_description(self, category: str) -> str:
        return self.CONSTRAINT_DESCRIPTIONS.get(category, "")

    def get_prompt_texts(self, category: str) -> list:
        """
        Load anomaly description prompt texts from dataset prompt/ directory.

        MVTec LOCO provides prompt/*.txt files describing what anomalies look
        like for each category. These are used for LogicQA-style VLM scoring.
        Example (breakfast_box/prompt/000.txt):
          "The fruits and cereals/nuts in the meal box are incorrectly positioned."

        Returns list of non-empty prompt strings, or [] if prompt/ absent.
        """
        prompt_dir = self.root / category / "prompt"
        if not prompt_dir.exists():
            return []
        texts = []
        for txt in sorted(prompt_dir.glob("*.txt")):
            text = txt.read_text().strip()
            if text:
                texts.append(text)
        return texts

    def _load(self, path: Path) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
        return np.array(img)

    def _load_gt(self, gt_dir: Path, stem: str, hw: tuple) -> np.ndarray:
        """
        Load and merge ground-truth mask(s) for one test image.

        MVTec LOCO uses a SUBDIRECTORY-PER-IMAGE structure that differs from
        MVTec AD's flat per-image mask files:

          MVTec AD (flat):
            ground_truth/bent/000_mask.png   ← single file at gt_dir level

          MVTec LOCO (subdirectory):
            ground_truth/structural_anomalies/000/000.png   ← one or more masks
            ground_truth/structural_anomalies/000/001.png     in a sub-dir named
                                                               by the image stem

        An anomaly image can have MULTIPLE mask regions (e.g. two displaced pins),
        each stored as a separate file.  We merge them via logical OR (union).

        Falls back gracefully to the flat-file convention so this loader also
        works unchanged for MVTec AD and VisA structural masks.
        """
        if not gt_dir.exists():
            return np.zeros(hw, dtype=np.uint8)

        # ── Strategy 1: subdirectory per image (MVTec LOCO) ──────────────
        sub_dir = gt_dir / stem
        if sub_dir.is_dir():
            mask_files = sorted(
                list(sub_dir.glob("*.png")) +
                list(sub_dir.glob("*.jpg")) +
                list(sub_dir.glob("*.bmp"))
            )
            if mask_files:
                merged = np.zeros(hw, dtype=np.uint8)
                for mf in mask_files:
                    gt = Image.open(mf).convert("L")
                    gt = gt.resize((hw[1], hw[0]), Image.NEAREST)
                    merged = np.logical_or(merged, np.array(gt) > 128).astype(np.uint8)
                return merged

        # ── Strategy 2: flat file with _mask suffix (MVTec AD) ───────────
        for ext in ("png", "jpg", "bmp"):
            for candidate in (f"{stem}_mask.{ext}", f"{stem}.{ext}"):
                p = gt_dir / candidate
                if p.exists():
                    gt = Image.open(p).convert("L")
                    gt = gt.resize((hw[1], hw[0]), Image.NEAREST)
                    return (np.array(gt) > 128).astype(np.uint8)

        return np.zeros(hw, dtype=np.uint8)