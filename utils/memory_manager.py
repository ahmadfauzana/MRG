"""
Memory Manager: Handles RAM and VRAM constraints
RTX 3090 24GB VRAM + 16GB RAM
"""

import gc
import os
import numpy as np
import torch
from contextlib import contextmanager
from pathlib import Path

# Use tqdm.write when available so memory status lines don't stomp progress bars
try:
    from tqdm import tqdm as _tqdm
    _tprint = _tqdm.write
except ImportError:
    _tprint = print


class MemoryManager:
    def __init__(self, mmap_path="cache/features",
                 ram_limit_gb=12, vram_limit_gb=22):
        self.mmap_path = Path(mmap_path)
        self.ram_limit_bytes = ram_limit_gb * 1e9
        self.vram_limit_bytes = vram_limit_gb * 1e9
        self.mmap_path.mkdir(parents=True, exist_ok=True)
        self.active_mmaps = {}

    # ------------------------------------------------------------------ #
    #  Memory-mapped feature storage                                       #
    # ------------------------------------------------------------------ #

    def save_feature_mmap(self, key: str, feature_array: np.ndarray) -> str:
        """Persist a feature array to disk; returns the file path."""
        safe_key = key.replace("/", "_").replace(" ", "_")
        path = self.mmap_path / f"{safe_key}.npy"
        np.save(str(path), feature_array)
        return str(path)

    def load_feature_mmap(self, key: str) -> np.ndarray:
        """Load feature array via memory-mapping (minimal RAM usage)."""
        safe_key = key.replace("/", "_").replace(" ", "_")
        path = self.mmap_path / f"{safe_key}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Feature file not found: {path}")
        return np.load(str(path), mmap_mode="r")

    def feature_exists(self, key: str) -> bool:
        safe_key = key.replace("/", "_").replace(" ", "_")
        return (self.mmap_path / f"{safe_key}.npy").exists()

    def delete_feature(self, key: str):
        safe_key = key.replace("/", "_").replace(" ", "_")
        path = self.mmap_path / f"{safe_key}.npy"
        if path.exists():
            path.unlink()

    def clear_all_cache(self):
        for f in self.mmap_path.glob("*.npy"):
            f.unlink()

    # ------------------------------------------------------------------ #
    #  GPU / CPU cache management                                          #
    # ------------------------------------------------------------------ #

    def clear_gpu_cache(self):
        torch.cuda.empty_cache()
        gc.collect()

    def get_vram_usage(self):
        """Returns (allocated_GB, reserved_GB)."""
        if not torch.cuda.is_available():
            return 0.0, 0.0
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved  = torch.cuda.memory_reserved(0) / 1e9
        return allocated, reserved

    def get_ram_usage(self) -> float:
        try:
            import psutil
            return psutil.virtual_memory().used / 1e9
        except ImportError:
            return 0.0

    def print_memory_status(self, tag: str = ""):
        vram_alloc, vram_res = self.get_vram_usage()
        ram = self.get_ram_usage()
        _tprint(f"[Memory{' | ' + tag if tag else ''}] "
                f"VRAM {vram_alloc:.1f}/{vram_res:.1f} GB  "
                f"RAM {ram:.1f} GB")

    # ------------------------------------------------------------------ #
    #  Context manager for sequential model loading                        #
    # ------------------------------------------------------------------ #

    @contextmanager
    def model_context(self, model_name: str):
        self.print_memory_status(f"before {model_name}")
        try:
            yield
        finally:
            self.clear_gpu_cache()
            self.print_memory_status(f"after  {model_name}")