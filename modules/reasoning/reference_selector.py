"""
Diverse Reference Selection for Multi-Shot Anomaly Detection.

Implements principled reference selection strategies for k=0,1,2,4 shots:

  k=0  → [] (zero-shot, no reference needed)
  k=1  → centroid: image closest to training mean (most representative)
  k=2  → centroid + polar: centroid plus the most different image
  k≥3  → max-min spread: k images that maximise minimum pairwise distance,
          initialised from the centroid

The strategy ensures that:
  - k=1 is reproducible and seed-independent (thumbnail brightness)
  - k>1 progressively adds diversity without redundancy
  - All k values are deterministic given the training image set

This max-min selection is equivalent to a greedy approximation of the
k-centre problem on the 1-D thumbnail brightness feature, which is
both fast and empirically effective for augmentation-based bank building.
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image


def _brightness_array(paths: List[Path], thumb_size: int = 32) -> np.ndarray:
    """Compute mean thumbnail brightness for each image path."""
    brights = np.empty(len(paths), dtype=np.float32)
    for i, p in enumerate(paths):
        try:
            with __import__('warnings').catch_warnings():
                __import__('warnings').simplefilter('ignore')
                img = Image.open(p).convert("L").resize(
                    (thumb_size, thumb_size), Image.BILINEAR
                )
            brights[i] = np.array(img, dtype=np.float32).mean()
        except Exception:
            brights[i] = 128.0
    return brights


def _load_image(path: Path, image_size: int = 448) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[:2] != (image_size, image_size):
        img = cv2.resize(img, (image_size, image_size),
                         interpolation=cv2.INTER_LANCZOS4)
    return img



def _sharpness_array(paths: List[Path], thumb_size: int = 64) -> np.ndarray:
    """
    Laplacian variance sharpness per image (higher = more in-focus).
    In-focus reference = cleaner patch features = better k-NN matching.
    """
    try:
        import cv2 as _cv2
    except ImportError:
        return np.ones(len(paths), dtype=np.float32)
    sharpness = np.empty(len(paths), dtype=np.float32)
    for i, p in enumerate(paths):
        try:
            img = _cv2.imread(str(p), _cv2.IMREAD_GRAYSCALE)
            if img is None:
                sharpness[i] = 0.0; continue
            img = _cv2.resize(img, (thumb_size, thumb_size))
            sharpness[i] = float(_cv2.Laplacian(img, _cv2.CV_64F).var())
        except Exception:
            sharpness[i] = 0.0
    s_max = sharpness.max()
    if s_max > 0:
        sharpness /= s_max
    return sharpness


def select_references(
    image_paths: List[Path],
    k:           int,
    image_size:  int = 448,
    seed:        Optional[int] = None,   # accepted for API compatibility; unused
                                          # (selection is deterministic by brightness)
) -> List[np.ndarray]:
    """
    Select k diverse reference images from a list of normal training paths.

    Selection strategy:
      k=0 → []
      k=1 → centroid (brightness closest to global mean, sharpness-weighted)
      k=2 → centroid + polar (most distant from centroid in brightness)
      k≥3 → greedy max-min: iteratively add the image most distant
             from the current selected set

    Parameters
    ----------
    image_paths : sorted list of Path objects pointing to training images
    k           : number of references to select
    image_size  : resize target (pixels)
    seed        : accepted for API compatibility; selection is deterministic
                  from brightness statistics and does not use random sampling

    Returns
    -------
    list of (H, W, 3) uint8 RGB arrays, length = min(k, len(image_paths))
    """
    if k == 0 or not image_paths:
        return []

    n = len(image_paths)
    if k >= n:
        return [_load_image(p, image_size) for p in image_paths]

    brights   = _brightness_array(image_paths)
    sharpness = _sharpness_array(image_paths)
    mean_b    = brights.mean()

    # k=1: sharpness-weighted centroid
    # Best reference = representative brightness AND most in-focus.
    bright_dev = np.abs(brights - mean_b)
    bright_score = 1.0 - bright_dev / (bright_dev.max() + 1e-8)
    combined = 0.5 * bright_score + 0.5 * sharpness
    centroid_idx = int(np.argmax(combined))
    if k == 1:
        return [_load_image(image_paths[centroid_idx], image_size)]

    # k=2: centroid + polar (most distant)
    polar_idx = int(np.argmax(np.abs(brights - brights[centroid_idx])))
    if k == 2:
        return [
            _load_image(image_paths[centroid_idx], image_size),
            _load_image(image_paths[polar_idx],    image_size),
        ]

    # k≥3: greedy max-min selection on brightness 1-D
    selected = [centroid_idx, polar_idx]
    selected_b = brights[[centroid_idx, polar_idx]]

    while len(selected) < k:
        # Distance of each candidate to the nearest selected point
        dists = np.min(
            np.abs(brights[:, None] - selected_b[None, :]), axis=1
        )
        # Mask already selected
        dists[selected] = -1.0
        next_idx = int(np.argmax(dists))
        selected.append(next_idx)
        selected_b = brights[selected]

    return [_load_image(image_paths[i], image_size) for i in selected]
