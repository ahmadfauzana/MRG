"""
GPU-accelerated cosine k-NN distance.
=====================================
Drop-in replacement for the per-query CPU NumPy matmul used throughout the
patch-scoring path. Moves the (N_query × M_ref) cosine-similarity matmul and the
top-k reduction onto CUDA when available, returning a NumPy array identical (to
float tolerance) to the original CPU computation.

Why this matters: the reference bank can be up to ~16k patches and several NN
calls run per query (main map, early map, late/foreground maps, CAPM), so the
matmul dominates the non-segmentation portion of inference. On CPU each call is
tens of milliseconds; on a 3090 the same matmul + top-k is well under a
millisecond, and the host→device transfer of the (already-float16-derived)
features is small.

Design:
  * Single entry point `cosine_knn_dist` mirrors the old NumPy semantics:
    1-NN uses max-similarity; k-NN averages the k nearest distances.
  * Inputs may be un-normalised; normalisation is done on-device.
  * A 1-entry reference cache keyed on the *identity* of the source array keeps
    the large reference bank resident on the GPU across all queries of a
    category (the bank object is stable within a category), so it is uploaded
    and L2-normalised once rather than once per query. A strong reference to the
    source array is held so its id() cannot be recycled.
  * Falls back to NumPy transparently when CUDA/torch is unavailable, or via the
    env var SCENEVAD_NN_DEVICE=cpu.

This changes only *where* the arithmetic runs, not the result, so it is safe to
enable by default for every dataset and config.
"""

from __future__ import annotations

import os
import numpy as np

try:
    import torch
    _TORCH = True
except Exception:                                   # pragma: no cover
    _TORCH = False


def _want_gpu() -> bool:
    if not _TORCH:
        return False
    if os.environ.get("SCENEVAD_NN_DEVICE", "").lower() == "cpu":
        return False
    try:
        return torch.cuda.is_available()
    except Exception:                               # pragma: no cover
        return False


class _RefCache:
    """Holds the most-recent reference bank on-device (normalised)."""
    __slots__ = ("src", "gpu")

    def __init__(self):
        self.src = None   # strong ref to source ndarray → id() stays valid
        self.gpu = None   # normalised (M, C) tensor on cuda

    def get(self, r: np.ndarray, ref_key):
        if ref_key is not None and self.src is not None and self.src is ref_key:
            return self.gpu
        return None

    def put(self, r_gpu, ref_key):
        if ref_key is not None:
            self.src = ref_key
            self.gpu = r_gpu


_CACHE = _RefCache()


def _np_cosine_knn(q: np.ndarray, r: np.ndarray, knn: int,
                   chunk: int, already_normalized: bool) -> np.ndarray:
    """Original CPU semantics (fallback)."""
    q = q.astype(np.float32, copy=False)
    r = r.astype(np.float32, copy=False)
    if not already_normalized:
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        r = r / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-8)
    _knn = min(knn, r.shape[0])
    out = np.zeros(len(q), dtype=np.float32)
    for s in range(0, len(q), chunk):
        e = min(s + chunk, len(q))
        sim = q[s:e] @ r.T
        if _knn == 1:
            out[s:e] = 1.0 - sim.max(axis=1)
        else:
            tk = -np.partition(-sim, kth=min(_knn - 1, sim.shape[1] - 1),
                               axis=1)[:, :_knn]
            out[s:e] = (1.0 - tk).mean(axis=1)
    return np.clip(out, 0.0, 2.0)


def cosine_knn_dist(q: np.ndarray,
                    r: np.ndarray,
                    knn: int = 1,
                    chunk: int = 4096,
                    already_normalized: bool = False,
                    ref_key=None) -> np.ndarray:
    """
    Cosine k-NN distance from each query row to the reference set.

    Parameters
    ----------
    q, r               : (N, C) and (M, C) float arrays (query, reference).
    knn                : 1 → max-similarity (1-NN); k>1 → mean of k nearest.
    chunk              : query rows processed per matmul tile (memory cap).
    already_normalized : skip L2 normalisation if inputs are unit vectors.
    ref_key            : optional stable object (e.g. the source ndarray) used to
                         keep `r` resident on the GPU across calls. Pass the
                         persistent reference-bank array; pass None for one-off
                         references (no caching).

    Returns
    -------
    (N,) float32 cosine distances in [0, 2].
    """
    if r is None or len(r) == 0:
        return np.zeros(len(q), dtype=np.float32)
    if not _want_gpu():
        return _np_cosine_knn(q, r, knn, chunk, already_normalized)

    try:
        dev = "cuda"
        qt = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32)).to(dev, non_blocking=True)
        if not already_normalized:
            qt = qt / (qt.norm(dim=1, keepdim=True) + 1e-8)

        rt = _CACHE.get(r, ref_key)
        if rt is None:
            rt = torch.from_numpy(np.ascontiguousarray(r, dtype=np.float32)).to(dev, non_blocking=True)
            if not already_normalized:
                rt = rt / (rt.norm(dim=1, keepdim=True) + 1e-8)
            _CACHE.put(rt, ref_key)

        _knn = min(knn, rt.shape[0])
        out = torch.empty(qt.shape[0], dtype=torch.float32, device=dev)
        rt_t = rt.t().contiguous()
        for s in range(0, qt.shape[0], chunk):
            e = min(s + chunk, qt.shape[0])
            sim = qt[s:e] @ rt_t               # (chunk, M)
            if _knn == 1:
                out[s:e] = 1.0 - sim.max(dim=1).values
            else:
                tk = sim.topk(_knn, dim=1).values
                out[s:e] = (1.0 - tk).mean(dim=1)
        return out.clamp_(0.0, 2.0).cpu().numpy()
    except Exception:
        # Any CUDA OOM / dtype / driver issue → safe CPU fallback.
        return _np_cosine_knn(q, r, knn, chunk, already_normalized)
