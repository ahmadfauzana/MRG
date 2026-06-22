"""
Normal-calibrated anchor-annulus residual for SceneVAD.

Motivation:
Some structural defects are not the high-texture anchor itself (e.g. cable wire
bundle / printed mark / screw head), but the surrounding material state. Global
patch-NN often fires on the anchor and misses the annular/surrounding damage.

This module is training-free: it stores normal reference annulus statistics and
normal-vs-normal residual tails. No learned weights, optimizer, or labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple, List
import numpy as np
import cv2


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _resize_mask(mask: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    H, W = hw
    m = np.asarray(mask)
    if m.shape[:2] != (H, W):
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    return m.astype(bool)


def _foreground_fallback(image: np.ndarray) -> list[np.ndarray]:
    img = np.asarray(image)
    gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img.astype(np.uint8)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    out = []
    try:
        for mode in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
            _, th = cv2.threshold(blur, 0, 255, mode + cv2.THRESH_OTSU)
            m = th > 0
            r = float(m.mean())
            if 0.03 <= r <= 0.85:
                out.append(m)
        if not out:
            return []
        m = min(out, key=lambda z: abs(float(z.mean()) - 0.35))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k, iterations=1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2).astype(bool)
        return [m]
    except Exception:
        return []


def _clean_masks(masks: Sequence[np.ndarray] | None, image_shape: Tuple[int, int],
                 min_area_frac: float = 0.003, max_area_frac: float = 0.70,
                 max_masks: int = 16) -> list[np.ndarray]:
    H, W = image_shape
    cleaned: list[np.ndarray] = []
    for m in masks or []:
        if m is None:
            continue
        mm = _resize_mask(m, (H, W))
        a = float(mm.mean())
        if a < min_area_frac or a > max_area_frac:
            continue
        try:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mm = cv2.morphologyEx(mm.astype(np.uint8), cv2.MORPH_OPEN, k, iterations=1).astype(bool)
        except Exception:
            pass
        if mm.any():
            cleaned.append(mm)
    cleaned = sorted(cleaned, key=lambda z: int(z.sum()), reverse=True)
    keep: list[np.ndarray] = []
    for m in cleaned:
        dup = False
        for km in keep:
            inter = float((m & km).sum())
            union = float((m | km).sum()) + 1e-8
            if inter / union > 0.85:
                dup = True
                break
        if not dup:
            keep.append(m)
        if len(keep) >= max_masks:
            break
    return keep


def _gradient(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (3, 3), 0)


def _lab(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def _component_descriptor(image: np.ndarray, comp: np.ndarray, anchor: np.ndarray, ring: np.ndarray) -> np.ndarray:
    H, W = comp.shape
    ys, xs = np.where(comp)
    if ys.size == 0:
        return np.zeros(12, np.float32)
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    cys, cxs = np.where(anchor)
    if cys.size == 0:
        acx = float(xs.mean() / max(W - 1, 1)); acy = float(ys.mean() / max(H - 1, 1))
    else:
        acx = float(cxs.mean() / max(W - 1, 1)); acy = float(cys.mean() / max(H - 1, 1))
    bw = float((x1 - x0) / max(W, 1)); bh = float((y1 - y0) / max(H, 1))
    area = float(comp.mean())
    anchor_ratio = float(anchor.sum() / (comp.sum() + 1e-8))
    ring_ratio = float(ring.sum() / (comp.sum() + 1e-8))
    lab = _lab(image)
    comp_vals = lab[comp]
    ring_vals = lab[ring] if ring.any() else comp_vals
    comp_mean = comp_vals.mean(0) / 255.0
    ring_mean = ring_vals.mean(0) / 255.0
    return np.array([
        area, bw, bh, np.log((bw + 1e-6) / (bh + 1e-6)),
        acx, acy, anchor_ratio, ring_ratio,
        comp_mean[0], comp_mean[1], comp_mean[2], ring_mean[0],
    ], np.float32)


def _desc_dist(a: np.ndarray, b: np.ndarray) -> float:
    w = np.array([2.0, 1.0, 1.0, 0.4, 0.8, 0.8, 1.6, 1.0, 0.3, 0.3, 0.3, 0.5], np.float32)
    d = (np.asarray(a, np.float32) - np.asarray(b, np.float32)) * w
    return float(np.sqrt(np.mean(d * d)))


def _topk_mean(vals: np.ndarray, ratio: float) -> float:
    vals = np.asarray(vals, np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    k = max(1, int(round(vals.size * float(ratio))))
    k = min(k, vals.size)
    return float(np.partition(vals, -k)[-k:].mean())


def _make_anchor_ring(image: np.ndarray, comp: np.ndarray,
                      anchor_percentile: float = 88.0,
                      inner_px: int = 3,
                      outer_px: int = 22,
                      min_anchor_area: int = 12,
                      max_anchor_frac: float = 0.35) -> list[tuple[np.ndarray, np.ndarray]]:
    """Find high-detail anchors and annuli inside a smooth component."""
    H, W = comp.shape
    gray = cv2.cvtColor(np.asarray(image).astype(np.uint8), cv2.COLOR_RGB2GRAY) if np.asarray(image).ndim == 3 else np.asarray(image).astype(np.uint8)
    grad = _gradient(gray)
    vals = grad[comp]
    if vals.size < 20:
        return []
    thr = float(np.percentile(vals, anchor_percentile))
    anchor_seed = (grad >= thr) & comp
    # Add very bright specular/dark texture as anchors, but only within component.
    try:
        lab = _lab(image)
        L = lab[..., 0]
        lv = L[comp]
        hi = L >= np.percentile(lv, 94.0)
        lo = L <= np.percentile(lv, 6.0)
        anchor_seed = anchor_seed | ((hi | lo) & comp & (grad >= np.percentile(vals, 60.0)))
    except Exception:
        pass
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    seed = cv2.morphologyEx(anchor_seed.astype(np.uint8), cv2.MORPH_CLOSE, k3, iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), connectivity=8)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    comp_area = float(comp.sum())
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_anchor_area or area > max_anchor_frac * comp_area:
            continue
        anchor = labels == i
        # Expand anchor slightly to cover the expected normal high-detail object.
        anchor_core = cv2.dilate(anchor.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inner_px, inner_px)), iterations=1).astype(bool) & comp
        outer = cv2.dilate(anchor.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outer_px, outer_px)), iterations=1).astype(bool) & comp
        ring = outer & (~anchor_core) & comp
        if ring.sum() < max(20, 0.02 * comp_area):
            continue
        pairs.append((anchor_core, ring))
    # Prefer compact anchors; limit to strongest/largest few.
    pairs = sorted(pairs, key=lambda ar: int(ar[0].sum()), reverse=True)[:6]
    return pairs


@dataclass
class AnnulusRecord:
    image_id: int
    desc: np.ndarray
    ring_mean: np.ndarray
    ring_std: np.ndarray
    ring_grad_mean: float
    ring_grad_std: float


class AnchorAnnulusBank:
    def __init__(self,
                 image_size: int = 448,
                 max_normal_images: int = 32,
                 max_components_per_image: int = 12,
                 top_ratio: float = 0.08,
                 candidate_k: int = 7,
                 calibration_percentile: float = 97.5,
                 min_records: int = 8):
        self.image_size = int(image_size)
        self.max_normal_images = int(max_normal_images)
        self.max_components_per_image = int(max_components_per_image)
        self.top_ratio = float(top_ratio)
        self.candidate_k = int(candidate_k)
        self.calibration_percentile = float(calibration_percentile)
        self.min_records = int(min_records)
        self.records: list[AnnulusRecord] = []
        self.normal_scores = np.zeros(0, np.float32)
        self.center = 0.0
        self.scale = 1.0
        self.enabled = False

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        img = np.asarray(image)
        if img.shape[:2] == (self.image_size, self.image_size):
            return img.astype(np.uint8)
        return cv2.resize(img.astype(np.uint8), (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)

    def _extract(self, image: np.ndarray, masks: Sequence[np.ndarray] | None) -> list[tuple[AnnulusRecord, np.ndarray, np.ndarray]]:
        img = self._resize_image(image)
        H, W = img.shape[:2]
        clean = _clean_masks(masks, (H, W), max_masks=self.max_components_per_image)
        if not clean:
            clean = _foreground_fallback(img)
        lab = _lab(img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        grad = _gradient(gray)
        out: list[tuple[AnnulusRecord, np.ndarray, np.ndarray]] = []
        for comp in clean[:self.max_components_per_image]:
            comp = _resize_mask(comp, (H, W))
            for anchor, ring in _make_anchor_ring(img, comp):
                vals = lab[ring]
                if vals.shape[0] < 20:
                    continue
                gvals = grad[ring]
                desc = _component_descriptor(img, comp, anchor, ring)
                rec = AnnulusRecord(
                    image_id=-1,
                    desc=desc,
                    ring_mean=vals.mean(0).astype(np.float32),
                    ring_std=(vals.std(0) + 3.0).astype(np.float32),
                    ring_grad_mean=float(gvals.mean()),
                    ring_grad_std=float(gvals.std() + 1.0),
                )
                out.append((rec, anchor, ring))
        return out

    def build(self, images: Sequence[np.ndarray], segmentation, category: str, max_images: int | None = None) -> bool:
        self.records.clear()
        imgs = list(images or [])[:int(max_images or self.max_normal_images)]
        for image_id, img in enumerate(imgs):
            try:
                try:
                    masks, _, _ = segmentation.segment(img, category)
                except Exception:
                    masks = []
                for rec, _, _ in self._extract(img, masks):
                    rec.image_id = image_id
                    self.records.append(rec)
            except Exception:
                continue
        self._calibrate()
        return self.enabled

    def _record_raw_score(self, rec: AnnulusRecord, pool: Sequence[AnnulusRecord]) -> float:
        cands = [r for r in pool if r.image_id != rec.image_id]
        if not cands:
            return 0.0
        d = np.array([_desc_dist(rec.desc, r.desc) for r in cands], np.float32)
        order = np.argsort(d)[:max(1, min(self.candidate_k, d.size))]
        best = 0.0
        for oi in order:
            r = cands[int(oi)]
            color = float(np.sqrt(np.mean(((rec.ring_mean - r.ring_mean) / (r.ring_std + 1e-6)) ** 2)))
            contrast = float(abs(rec.ring_grad_mean - r.ring_grad_mean) / (r.ring_grad_std + 1e-6))
            std_diff = float(np.sqrt(np.mean(((rec.ring_std - r.ring_std) / (r.ring_std + 1e-6)) ** 2)))
            raw = 0.60 * color + 0.25 * contrast + 0.15 * std_diff
            # Penalize weak descriptor matches: a bad match is not reliable evidence.
            raw = raw / (1.0 + 1.5 * float(d[int(oi)]))
            best = max(best, raw)
        return float(best)

    def _calibrate(self) -> None:
        if len(self.records) < self.min_records:
            self.enabled = False
            self.normal_scores = np.zeros(0, np.float32)
            self.center, self.scale = 0.0, 1.0
            return
        scores = [self._record_raw_score(r, self.records) for r in self.records]
        self.normal_scores = np.asarray(scores, np.float32)
        self.center = float(np.percentile(self.normal_scores, self.calibration_percentile))
        hi = float(np.percentile(self.normal_scores, 99.5))
        self.scale = max(hi - self.center, float(np.std(self.normal_scores) + 1e-3), 1e-3)
        self.enabled = True

    def _query_residual_map(self, img: np.ndarray, rec: AnnulusRecord, ring: np.ndarray,
                            candidates: Sequence[AnnulusRecord]) -> tuple[np.ndarray, float]:
        H, W = img.shape[:2]
        lab = _lab(img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        grad = _gradient(gray)
        if not candidates:
            return np.zeros((H, W), np.float32), 0.0
        d = np.array([_desc_dist(rec.desc, r.desc) for r in candidates], np.float32)
        order = np.argsort(d)[:max(1, min(self.candidate_k, d.size))]
        best_map = np.zeros((H, W), np.float32)
        best_score = 0.0
        for oi in order:
            nr = candidates[int(oi)]
            color_res = np.sqrt(np.mean(((lab - nr.ring_mean[None, None, :]) / (nr.ring_std[None, None, :] + 1e-6)) ** 2, axis=2))
            grad_res = np.abs(grad - nr.ring_grad_mean) / (nr.ring_grad_std + 1e-6)
            res = (0.75 * color_res + 0.25 * grad_res).astype(np.float32)
            res = res * ring.astype(np.float32)
            raw = _topk_mean(res[ring], self.top_ratio) / (1.0 + 1.5 * float(d[int(oi)]))
            if raw > best_score:
                best_score = float(raw)
                best_map = res
        return best_map, best_score

    def score(self, image: np.ndarray, masks: Sequence[np.ndarray] | None) -> tuple[np.ndarray, float, dict]:
        img = self._resize_image(image)
        H, W = img.shape[:2]
        out_map = np.zeros((H, W), np.float32)
        if not self.enabled or not self.records:
            return out_map, 0.0, {"enabled": False}
        try:
            extracts = self._extract(img, masks)
            raw_scores: list[float] = []
            for rec, _anchor, ring in extracts:
                # Use only reasonably similar normal annuli.
                ds = np.array([_desc_dist(rec.desc, r.desc) for r in self.records], np.float32)
                if ds.size == 0:
                    continue
                q = float(np.percentile(ds, 35.0))
                pool = [r for r, dd in zip(self.records, ds) if dd <= max(q, float(ds.min()) + 1e-6)]
                if len(pool) < 2:
                    pool = [self.records[int(i)] for i in np.argsort(ds)[:min(self.candidate_k, ds.size)]]
                rmap, raw = self._query_residual_map(img, rec, ring, pool)
                raw_scores.append(float(raw))
                out_map = np.maximum(out_map, rmap)
            if not raw_scores:
                return out_map, 0.0, {"enabled": True, "n_query_annuli": 0}
            raw_img = float(max(raw_scores))
            score = _sigmoid((raw_img - self.center) / self.scale)
            # Normalize map by the normal tail for visualization/fusion.
            denom = max(self.center + self.scale, 1e-6)
            out_map = np.clip(out_map / denom, 0.0, 4.0).astype(np.float32)
            return out_map, float(np.clip(score, 0.0, 1.0)), {
                "enabled": True,
                "raw": raw_img,
                "center": self.center,
                "scale": self.scale,
                "n_query_annuli": len(raw_scores),
                "n_records": len(self.records),
            }
        except Exception as e:
            return out_map, 0.0, {"enabled": False, "error": str(e)}
