"""
Composition Set-Matching (CSM) for logical anomaly detection.

Hypothesis (from the LOCO sub-type failure analysis): logical anomalies are a
SET / COMPOSITION matching problem, not a patch nearest-neighbour problem. The
single reference defines the "correct composition" as a set of components, each
with an embedding and simple attributes (area, centroid, colour). A query is
logically anomalous when its component set does not match the reference set:

  - cardinality mismatch  -> wrong COUNT  (pushpins, screw_bag: the worst cats)
  - unmatched query comp  -> EXTRA / added content
  - unmatched ref comp    -> MISSING content
  - matched pair, high residual -> SWAP / wrong attribute (colour, type)

This is training-free (frozen features + a closed-form assignment), single
reference native, and -- unlike a scalar MRG term maxed into the score -- it
produces a per-component localisation map (unmatched / deviant components light
up), which is the map the current pipeline could not draw.

No torch dependency: operates on numpy component descriptors. The assignment
uses scipy.optimize.linear_sum_assignment when available, else a greedy fallback.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict

import numpy as np

logger = logging.getLogger(__name__)

try:
    from scipy.optimize import linear_sum_assignment as _lsa
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


@dataclass
class Component:
    emb: np.ndarray                 # (C,) L2-normalised pooled feature
    area: float                     # mask area as fraction of image
    centroid: np.ndarray            # (2,) normalised (y, x) in [0,1]
    color: Optional[np.ndarray] = None   # (3,) mean RGB in [0,1], optional
    mask: Optional[np.ndarray] = None    # (H, W) bool, optional (for the map)


def _pool_feature(mask_full: np.ndarray, feat_grid: np.ndarray) -> np.ndarray:
    """Mean DINO feature over the mask, computed on the patch grid."""
    Hf, Wf, C = feat_grid.shape
    import cv2
    m = cv2.resize(mask_full.astype(np.float32), (Wf, Hf),
                   interpolation=cv2.INTER_AREA)
    w = m.reshape(-1).astype(np.float32)
    if w.sum() < 1e-6:
        v = feat_grid.reshape(-1, C).mean(0)
    else:
        v = (feat_grid.reshape(-1, C) * w[:, None]).sum(0) / (w.sum() + 1e-8)
    n = np.linalg.norm(v) + 1e-8
    return (v / n).astype(np.float32)


def build_components(masks: List[np.ndarray],
                     feat_grid: np.ndarray,
                     image_rgb: Optional[np.ndarray] = None,
                     min_area_frac: float = 0.0015,
                     max_components: int = 64) -> List[Component]:
    """Turn full-resolution masks + the DINO patch grid into a component set."""
    comps: List[Component] = []
    if masks is None or len(masks) == 0 or feat_grid is None:
        return comps
    H, W = masks[0].shape[:2]
    total = float(H * W)
    for m in masks:
        m = np.asarray(m)
        if m.dtype != bool:
            m = m > 0.5
        area = float(m.sum()) / (total + 1e-8)
        if area < min_area_frac:
            continue
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            continue
        cen = np.array([ys.mean() / H, xs.mean() / W], np.float32)
        col = None
        if image_rgb is not None:
            px = image_rgb[ys, xs].astype(np.float32)
            col = (px.mean(0) / 255.0).astype(np.float32) if px.size else None
        comps.append(Component(emb=_pool_feature(m, feat_grid), area=area,
                               centroid=cen, color=col, mask=m))
    comps.sort(key=lambda c: -c.area)
    return comps[:max_components]


def _assign(cost: np.ndarray) -> List[Tuple[int, int]]:
    """Min-cost assignment over a (nq x nr) cost matrix."""
    nq, nr = cost.shape
    if nq == 0 or nr == 0:
        return []
    if _HAS_SCIPY:
        ri, ci = _lsa(cost)
        return list(zip(ri.tolist(), ci.tolist()))
    # greedy fallback
    pairs, used_r = [], set()
    order = np.argsort(cost.min(axis=1))
    for i in order:
        j = int(np.argmin([cost[i, k] if k not in used_r else 1e9
                           for k in range(nr)]))
        if j not in used_r:
            pairs.append((int(i), j)); used_r.add(j)
    return pairs


class CompositionMatcher:
    """Score a query component set against a single reference component set."""

    def __init__(self,
                 match_tau: float = 0.45,     # cosine-dist above this = no real match
                 w_card: float = 0.6,         # weight: cardinality (count) violation
                 w_extra: float = 0.5,        # weight: extra/added components
                 w_missing: float = 0.5,      # weight: missing components
                 w_attr: float = 0.4,         # weight: matched-pair attribute residual
                 attr_color: float = 0.25,    # colour contribution to the cost
                 attr_pos: float = 0.0):      # position contribution (off by default)
        self.tau = float(match_tau)
        self.w = dict(card=w_card, extra=w_extra, missing=w_missing, attr=w_attr)
        self.attr_color = float(attr_color)
        self.attr_pos = float(attr_pos)
        self._ref: List[Component] = []

    def set_reference(self, ref_components: List[Component]) -> None:
        self._ref = list(ref_components or [])

    @property
    def is_ready(self) -> bool:
        return len(self._ref) > 0

    def _pair_cost(self, q: Component, r: Component) -> float:
        c = 1.0 - float(np.dot(q.emb, r.emb))            # cosine distance in [0,2]
        if self.attr_color and q.color is not None and r.color is not None:
            c += self.attr_color * float(np.linalg.norm(q.color - r.color))
        if self.attr_pos:
            c += self.attr_pos * float(np.linalg.norm(q.centroid - r.centroid))
        return c

    def score(self, query_components: List[Component]
              ) -> Tuple[float, List[float], Dict[str, float]]:
        """Return (logical_score in [0,1], per-query-component anomaly, breakdown)."""
        Q, R = list(query_components or []), self._ref
        nq, nr = len(Q), len(R)
        if nr == 0:
            return 0.0, [0.0] * nq, {"card": 0, "extra": 0, "missing": 0, "attr": 0}
        if nq == 0:
            # everything is missing
            return float(self.w["missing"]), [], {"card": 1.0, "extra": 0.0,
                                                   "missing": 1.0, "attr": 0.0}

        cost = np.empty((nq, nr), np.float32)
        for i, q in enumerate(Q):
            for j, r in enumerate(R):
                cost[i, j] = self._pair_cost(q, r)
        pairs = _assign(cost)

        per_q = [1.0] * nq                     # default: unmatched -> max anomaly
        matched_q, matched_r, attr_costs = set(), set(), []
        for i, j in pairs:
            c = float(cost[i, j])
            if c <= self.tau:                  # a genuine match
                matched_q.add(i); matched_r.add(j)
                attr_costs.append(c)
                per_q[i] = c / max(self.tau, 1e-6)   # residual in [0,1]
            # else: forced assignment but too far -> stays unmatched (anomalous)

        n_extra   = nq - len(matched_q)        # query comps with no ref match
        n_missing = nr - len(matched_r)        # ref comps with no query match

        card    = min(1.0, abs(nq - nr) / max(1.0, nr))
        extra   = min(1.0, n_extra / max(1.0, nq))
        missing = min(1.0, n_missing / max(1.0, nr))
        attr    = float(np.clip(np.mean(attr_costs) / max(self.tau, 1e-6), 0, 1)) \
            if attr_costs else 0.0

        # noisy-OR over the weighted terms: any strong violation flags the image,
        # several weak ones do not accumulate into a false positive.
        terms = {"card": card, "extra": extra, "missing": missing, "attr": attr}
        keep = 1.0
        for k, v in terms.items():
            keep *= (1.0 - self.w[k] * v)
        logical = float(np.clip(1.0 - keep, 0.0, 1.0))
        return logical, per_q, terms

    @staticmethod
    def build_map(query_components: List[Component], per_q: List[float],
                  image_hw: Tuple[int, int]) -> np.ndarray:
        """Paint each component's anomaly value over its mask -> (H,W) logical map."""
        H, W = image_hw
        out = np.zeros((H, W), np.float32)
        for c, a in zip(query_components, per_q):
            if c.mask is None:
                continue
            m = c.mask
            if m.shape != (H, W):
                import cv2
                m = cv2.resize(m.astype(np.float32), (W, H),
                               interpolation=cv2.INTER_NEAREST) > 0.5
            out[m] = np.maximum(out[m], float(a))
        return out
