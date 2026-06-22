"""
Memory Bank: memory-mapped storage of reference features and scene graphs.
Designed for 16 GB RAM constraint.
"""

from __future__ import annotations
import numpy as np
import json
import pickle
from pathlib import Path
from typing import List, Optional
import logging
import networkx as nx

logger = logging.getLogger(__name__)

# Cache version — bump when patch features change to force auto-rebuild.
# v2.2: equal DINOv2 layers [0.25,0.25,0.25,0.25] (reverted from weighted)
CACHE_VERSION = "v4.0-pyramid-gecm-pca"  # bumped: strategies B/C/D/E/F


class MemoryBank:
    """
    Stores pre-computed reference features and scene graphs on disk
    using memory-mapped numpy arrays to keep RAM usage minimal.
    """

    def __init__(self, cache_dir: str, category: str):
        self.root     = Path(cache_dir) / category
        self.root.mkdir(parents=True, exist_ok=True)
        self.category = category
        self._auto_clear_if_stale()

    def _auto_clear_if_stale(self) -> None:
        """Clear cache automatically if version tag is missing or outdated."""
        vfile = self.root / "version.json"
        if vfile.exists():
            try:
                stored = json.loads(vfile.read_text()).get("version", "")
                if stored == CACHE_VERSION:
                    return
                logger.info(f"  Stale cache for '{self.category}': {stored!r} → clearing.")
            except Exception:
                logger.info(f"  Corrupt version for '{self.category}' → clearing.")
        elif any(self.root.glob("patches_*.npy")):
            logger.info(f"  No version tag for '{self.category}' → clearing stale cache.")
        else:
            return
        for f in self.root.iterdir():
            if f.is_file():
                f.unlink()

    def _write_version(self) -> None:
        (self.root / "version.json").write_text(json.dumps({"version": CACHE_VERSION}))

    # ------------------------------------------------------------------ #
    #  Scene graphs                                                        #
    # ------------------------------------------------------------------ #

    def save_graph(self, graph: nx.DiGraph, idx: int):
        path = self.root / f"graph_{idx:04d}.pkl"
        with open(path, "wb") as f:
            pickle.dump(graph, f)

    def load_graph(self, idx: int) -> Optional[nx.DiGraph]:
        path = self.root / f"graph_{idx:04d}.pkl"
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    def load_all_graphs(self) -> List[nx.DiGraph]:
        graphs = []
        for p in sorted(self.root.glob("graph_*.pkl")):
            with open(p, "rb") as f:
                graphs.append(pickle.load(f))
        return graphs

    def graph_count(self) -> int:
        return len(list(self.root.glob("graph_*.pkl")))

    # ------------------------------------------------------------------ #
    #  Patch features (memory-mapped)                                     #
    # ------------------------------------------------------------------ #

    def save_patch_features(self, features: np.ndarray, idx: int):
        """Save (N, C) patch feature array and write version tag."""
        path = self.root / f"patches_{idx:04d}.npy"
        np.save(str(path), features.astype(np.float32))
        self._write_version()

    def load_patch_features(self, idx: int) -> Optional[np.ndarray]:
        """Load patch features via memory mapping."""
        path = self.root / f"patches_{idx:04d}.npy"
        if not path.exists():
            return None
        return np.load(str(path), mmap_mode="r")

    def load_all_patch_features(self) -> np.ndarray:
        """
        Concatenate all reference patch features into one array.
        Uses memory mapping to avoid loading everything into RAM.
        """
        arrays = []
        for p in sorted(self.root.glob("patches_*.npy")):
            arrays.append(np.load(str(p), mmap_mode="r"))
        if not arrays:
            return np.empty((0, 1), dtype=np.float32)
        return np.concatenate(arrays, axis=0)


    def patch_count(self) -> int:
        """Number of cached patch feature files."""
        return len(list(self.root.glob("patches_*.npy")))

    def has_valid_patch_bank(self, min_files: int = 1, min_dim: int = 2) -> bool:
        """Return True only when cached patch features are present and usable.

        A previous run can leave graph_*.pkl files without matching patches_*.npy
        files if setup is interrupted.  Checking only graph_count() then causes
        inference to use an empty patch bank, producing all-zero scores.
        """
        patch_files = sorted(self.root.glob("patches_*.npy"))
        if len(patch_files) < int(min_files):
            return False
        for p in patch_files[: max(1, int(min_files))]:
            try:
                arr = np.load(str(p), mmap_mode="r")
                if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] < min_dim:
                    return False
                # Touch a tiny slice to catch unreadable/corrupt arrays.
                _ = np.asarray(arr[:1], dtype=np.float32)
            except Exception:
                return False
        return True

    # ------------------------------------------------------------------ #
    #  Calibration statistics                                              #
    # ------------------------------------------------------------------ #

    def save_calibration(self, stats: dict):
        path = self.root / "calibration.json"
        with open(path, "w") as f:
            json.dump(stats, f, indent=2)

    def load_calibration(self) -> Optional[dict]:
        path = self.root / "calibration.json"
        if not path.exists():
            return None
        with open(path) as f:
            return json.load(f)

    # ------------------------------------------------------------------ #
    #  Metadata                                                            #
    # ------------------------------------------------------------------ #

    def save_metadata(self, meta: dict):
        path = self.root / "meta.json"
        with open(path, "w") as f:
            json.dump(meta, f, indent=2)

    def load_metadata(self) -> dict:
        path = self.root / "meta.json"
        if not path.exists():
            return {}
        with open(path) as f:
            return json.load(f)

    def clear(self):
        for f in self.root.iterdir():
            if f.is_file():
                f.unlink()
        logger.info(f"Memory bank cleared: {self.root}")