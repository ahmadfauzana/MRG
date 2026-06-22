"""Patch-NN-only localization refinements.

Score-neutral by default.  This module builds optional diagnostic/fusion maps
from the already-computed patch-NN map.  The important rule is that a focused
map is only allowed to influence the final pixel map when it is internally
reliable: it must be supported by the structural patch-NN map and it must be
spatially concentrated.  This avoids the previous degradation where a heuristic
annulus map replaced the strong baseline map globally.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
import cv2


def _float01(x: np.ndarray, mask: Optional[np.ndarray] = None, p_low: float = 5.0, p_high: float = 99.0) -> np.ndarray:
    x = np.asarray(x, np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    vals = x[mask] if mask is not None and np.any(mask) else x.reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size < 8:
        return np.zeros_like(x, dtype=np.float32)
    lo, hi = np.percentile(vals, [p_low, p_high])
    if hi <= lo + 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo + 1e-8), 0.0, 1.0).astype(np.float32)


def _top_mean(x: np.ndarray, mask: Optional[np.ndarray] = None, ratio: float = 0.02) -> float:
    vals = np.asarray(x, np.float32)
    vals = vals[mask] if mask is not None and np.any(mask) else vals.reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    k = max(1, int(vals.size * float(ratio)))
    return float(np.mean(np.partition(vals, -k)[-k:]))


def _union_mask(masks: Sequence[np.ndarray] | None, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    H, W = hw
    fg = np.zeros((H, W), dtype=np.uint8)
    for m in masks or []:
        if m is None:
            continue
        mm = np.asarray(m)
        if mm.shape[:2] != (H, W):
            mm = cv2.resize(mm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        fg |= (mm > 0).astype(np.uint8)
    ratio = float(fg.mean())
    if ratio < 0.01 or ratio > 0.98:
        return None
    r = max(1, int(round(min(H, W) * 0.006)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=1)
    return fg.astype(bool)


def _local_positive_residual(x: np.ndarray, mask: Optional[np.ndarray], sigma_ratio: float = 0.045) -> np.ndarray:
    H, W = x.shape[:2]
    sigma = max(2.0, min(H, W) * float(sigma_ratio))
    k = max(3, int(round(sigma * 6)) | 1)
    if mask is not None and np.any(mask):
        v = mask.astype(np.float32)
        mean = cv2.GaussianBlur(x * v, (k, k), sigma) / (cv2.GaussianBlur(v, (k, k), sigma) + 1e-6)
    else:
        mean = cv2.GaussianBlur(x, (k, k), sigma)
    out = np.maximum(x - mean, 0.0).astype(np.float32)
    if mask is not None:
        out *= mask.astype(np.float32)
    return out


def _image_detail_maps(rgb: np.ndarray, mask: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = np.asarray(rgb)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    S = hsv[..., 1]

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    mean = cv2.GaussianBlur(gray, (0, 0), 3.0)
    mean2 = cv2.GaussianBlur(gray * gray, (0, 0), 3.0)
    std = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    chroma = np.sqrt((A - 128.0) ** 2 + (B - 128.0) ** 2)

    detail = 0.45 * _float01(grad, mask, 50, 99.5) + 0.35 * _float01(std, mask, 50, 99.5) + 0.20 * _float01(chroma, mask, 50, 99.5)
    bright = _float01(L, mask, 70, 99.5)
    dark = 1.0 - _float01(L, mask, 2.0, 70.0)
    sat = _float01(S, mask, 50, 99.5)
    core_like = np.clip(0.55 * detail + 0.25 * np.maximum(bright, dark) + 0.20 * sat, 0.0, 1.0).astype(np.float32)
    ann_texture = np.clip(0.55 * _float01(std, mask, 55, 99.5) + 0.45 * _float01(grad, mask, 55, 99.5), 0.0, 1.0)
    if mask is not None:
        detail *= mask.astype(np.float32)
        core_like *= mask.astype(np.float32)
        ann_texture *= mask.astype(np.float32)
    return detail.astype(np.float32), core_like.astype(np.float32), ann_texture.astype(np.float32)


def _cable_annulus_focus(
    base_map: np.ndarray,
    rgb: np.ndarray,
    mask: Optional[np.ndarray],
    cfg: dict,
) -> tuple[np.ndarray, Optional[np.ndarray], dict[str, float]]:
    """Cable focus map plus reliability metrics.

    Reliability is intentionally conservative.  A candidate is useful only when
    its annulus is high in the local patch-NN residual and not merely a bright
    conductor core or random background blob.
    """
    H, W = base_map.shape[:2]
    min_dim = min(H, W)
    metrics = {
        "annulus_score": 0.0,
        "annulus_confidence": 0.0,
        "annulus_area_ratio": 0.0,
        "annulus_base_support": 0.0,
        "annulus_local_support": 0.0,
        "annulus_texture": 0.0,
        "annulus_valid": 0.0,
    }
    base_norm = _float01(base_map, mask, 5, 99.3)
    local = _local_positive_residual(base_norm, mask, sigma_ratio=float(cfg.get("local_sigma_ratio", 0.050)))
    local_norm = _float01(local, mask, 5, 99.5)
    _, core_like, texture = _image_detail_maps(rgb, mask)

    core_thr = float(cfg.get("core_percentile", 90.0))
    valid = mask if mask is not None and np.any(mask) else None
    vals = core_like[valid] if valid is not None else core_like.reshape(-1)
    if vals.size < 16:
        return base_map.astype(np.float32), None, metrics
    thr = float(np.percentile(vals, core_thr))
    raw_core = ((core_like >= thr) & (base_norm >= float(cfg.get("min_patch_support", 0.18))))
    if mask is not None:
        raw_core &= mask

    open_r = max(1, int(round(min_dim * float(cfg.get("core_open_ratio", 0.004)))))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
    raw_core = cv2.morphologyEx(raw_core.astype(np.uint8), cv2.MORPH_OPEN, k_open, iterations=1).astype(bool)

    num, labels, stats, _cent = cv2.connectedComponentsWithStats(raw_core.astype(np.uint8), 8)
    if num <= 1:
        return base_map.astype(np.float32), None, metrics

    inner_r = max(2, int(round(min_dim * float(cfg.get("annulus_inner_ratio", 0.014)))))
    outer_r = max(inner_r + 2, int(round(min_dim * float(cfg.get("annulus_outer_ratio", 0.060)))))
    k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inner_r + 1, 2 * inner_r + 1))
    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outer_r + 1, 2 * outer_r + 1))

    min_area = max(6, int(H * W * float(cfg.get("min_core_area_ratio", 0.00025))))
    max_area = max(min_area + 1, int(H * W * float(cfg.get("max_core_area_ratio", 0.035))))
    candidates = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        core = labels == i
        core_dil = cv2.dilate(core.astype(np.uint8), k_inner).astype(bool)
        outer = cv2.dilate(core.astype(np.uint8), k_outer).astype(bool)
        ring = outer & (~core_dil)
        if mask is not None:
            ring &= mask
        if int(ring.sum()) < max(12, area):
            continue
        ring_patch = float(np.mean(local_norm[ring]))
        ring_raw = float(np.mean(base_norm[ring]))
        ring_tex = float(np.mean(texture[ring]))
        core_patch = float(np.mean(base_norm[core]))
        area_ratio = float(ring.mean())
        # Original heuristic score plus explicit support terms for reliability.
        score = 0.46 * ring_patch + 0.30 * ring_raw + 0.24 * ring_tex - 0.10 * max(core_patch - ring_raw, 0.0)
        # Agreement: selected ring should be in the top structural tail, not just image-detail tail.
        ring_top = _top_mean(base_norm, ring, ratio=0.20)
        global_top = max(_top_mean(base_norm, mask, ratio=0.02), 1e-6)
        agreement = float(np.clip(ring_top / global_top, 0.0, 1.5) / 1.5)
        # Compactness guard: too large annuli are often object/background bias.
        area_low = float(cfg.get("min_annulus_area_ratio", 0.0008))
        area_high = float(cfg.get("max_annulus_area_ratio", 0.11))
        area_ok = 1.0 if area_low <= area_ratio <= area_high else 0.0
        confidence = float(np.clip((0.55 * score + 0.30 * agreement + 0.15 * min(ring_patch * 1.8, 1.0)) * area_ok, 0.0, 1.0))
        candidates.append((confidence, score, agreement, ring_patch, ring_raw, ring_tex, area_ratio, core, ring, outer))

    if not candidates:
        return base_map.astype(np.float32), None, metrics
    candidates.sort(key=lambda t: t[0], reverse=True)
    max_regions = int(cfg.get("max_annulus_regions", 1))
    keep = candidates[:max(1, max_regions)]
    best = keep[0]
    metrics.update({
        "annulus_confidence": float(best[0]),
        "annulus_score": float(best[1]),
        "annulus_agreement": float(best[2]),
        "annulus_local_support": float(best[3]),
        "annulus_base_support": float(best[4]),
        "annulus_texture": float(best[5]),
        "annulus_area_ratio": float(best[6]),
    })
    min_conf = float(cfg.get("min_annulus_confidence", 0.58))
    min_score = float(cfg.get("min_annulus_score", 0.42))
    metrics["annulus_valid"] = 1.0 if (best[0] >= min_conf and best[1] >= min_score) else 0.0

    ann_map = np.zeros_like(base_map, dtype=np.float32)
    for confidence, score, agreement, ring_patch, ring_raw, ring_tex, area_ratio, core, ring, outer in keep:
        seed = np.zeros_like(base_map, dtype=np.float32)
        # A valid candidate uses ring evidence.  An invalid candidate is still
        # returned for visualization, but main.py will not fuse it unless allowed.
        ring_strength = np.maximum(local_norm, base_norm * 0.55) * ring.astype(np.float32)
        seed[ring] = ring_strength[ring] * (0.65 + 0.70 * np.clip(score, 0.0, 1.0))
        seed = cv2.GaussianBlur(seed, (0, 0), max(1.0, min_dim * float(cfg.get("ring_smooth_ratio", 0.012))))
        ann_map = np.maximum(ann_map, seed)

    all_core = raw_core
    suppress = float(cfg.get("core_suppression", 0.45))
    focused_norm = base_norm.copy()
    focused_norm[all_core] *= max(0.0, 1.0 - suppress)
    raw_blend = float(cfg.get("raw_blend", 0.30))
    ann_weight = float(cfg.get("annulus_weight", 0.70))
    focused_norm = raw_blend * focused_norm + (1.0 - raw_blend) * np.maximum(local_norm, 0.65 * base_norm)
    focused_norm = np.maximum(focused_norm, ann_weight * ann_map)
    if mask is not None:
        focused_norm = np.where(mask, focused_norm, 0.03 * focused_norm)

    vals_orig = base_map[mask] if mask is not None and np.any(mask) else base_map.reshape(-1)
    p99 = max(float(np.percentile(vals_orig, 99.0)), 1e-6)
    out = (focused_norm * p99).astype(np.float32)
    out = cv2.GaussianBlur(out, (0, 0), max(0.8, min_dim * float(cfg.get("final_smooth_ratio", 0.006))))
    return out.astype(np.float32), (ann_map * p99).astype(np.float32), metrics



def _capsule_surface_focus(
    base_map: np.ndarray,
    rgb: np.ndarray,
    mask: Optional[np.ndarray],
    cfg: dict,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Capsule/pill surface-defect focus.

    Patch-NN often assigns a broad high score to the black cap or the color
    transition seam because those regions are visually variable even in normal
    samples.  This map-only refinement keeps patch-NN support but suppresses
    broad low-frequency cap/seam activation unless it is accompanied by local
    surface evidence: thin dark/bright line residuals, small chroma residuals,
    or local gradient irregularity.  It does not update image-level score.
    """
    H, W = base_map.shape[:2]
    min_dim = min(H, W)
    img = np.asarray(rgb)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    base_norm = _float01(base_map, mask, 5, 99.4)

    # Work inside an eroded foreground whenever a reasonable mask exists.  This
    # avoids capsule contour / background edge dominance while still keeping the
    # object surface.
    focus_mask = mask
    boundary = None
    if mask is not None and np.any(mask):
        erode_r = max(1, int(round(min_dim * float(cfg.get("capsule_surface_erode_ratio", cfg.get("interior_erode_ratio", 0.010))))))
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
        eroded = cv2.erode(mask.astype(np.uint8), k_erode, iterations=1).astype(bool)
        if eroded.sum() >= max(32, int(mask.sum() * 0.40)):
            focus_mask = eroded
            boundary = mask & (~eroded)

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Local residual in Patch-NN space: removes broad cap-level activation.
    local_patch = _local_positive_residual(base_norm, focus_mask, sigma_ratio=float(cfg.get("capsule_surface_sigma_ratio", 0.035)))
    local_patch = _float01(local_patch, focus_mask, 5, 99.6)

    # Morphological black/white top-hat catches scratches, cracks, imprint
    # defects, and small spots.  Kernel size is deliberately moderate; too small
    # overreacts to noise, too large reintroduces broad cap response.
    ksz = max(5, int(round(min_dim * float(cfg.get("capsule_surface_line_ratio", 0.018)))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    black_hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    white_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    line_sal = _float01(np.maximum(black_hat, white_hat), focus_mask, 55, 99.7)

    # Chroma residual catches colored stains / printing defects.  Compute as a
    # deviation from a broad local color field, not from absolute color, so the
    # normal black/red capsule halves are less likely to dominate.
    sig = max(2.0, min_dim * float(cfg.get("capsule_surface_color_sigma_ratio", 0.045)))
    k = max(3, int(round(sig * 6)) | 1)
    if focus_mask is not None and np.any(focus_mask):
        v = focus_mask.astype(np.float32)
        mean_a = cv2.GaussianBlur(A * v, (k, k), sig) / (cv2.GaussianBlur(v, (k, k), sig) + 1e-6)
        mean_b = cv2.GaussianBlur(B * v, (k, k), sig) / (cv2.GaussianBlur(v, (k, k), sig) + 1e-6)
    else:
        mean_a = cv2.GaussianBlur(A, (k, k), sig)
        mean_b = cv2.GaussianBlur(B, (k, k), sig)
    chroma_res = np.sqrt((A - mean_a) ** 2 + (B - mean_b) ** 2)
    chroma_sal = _float01(chroma_res, focus_mask, 50, 99.6)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad_sal = _float01(_local_positive_residual(_float01(grad, focus_mask, 40, 99.5), focus_mask, sigma_ratio=0.020), focus_mask, 40, 99.5)

    # Body/text prior for capsule-like objects.  Many false map peaks come from
    # the normal black cap logo/seam, while faulty-imprint / scratch defects often
    # occur on the colored body or on the printed text.  This is map-only and
    # deliberately soft: it suppresses dark-cap evidence only when there is no
    # local Patch-NN support, so black-cap defects are not completely removed.
    body_prior = np.ones_like(base_norm, dtype=np.float32)
    text_sal = np.zeros_like(base_norm, dtype=np.float32)
    if bool(cfg.get("capsule_body_text_prior_enabled", True)):
        _m = focus_mask if focus_mask is not None and np.any(focus_mask) else np.ones_like(base_norm, dtype=bool)
        L_vals = L[_m]
        S_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)[..., 1]
        S_vals = S_hsv[_m]
        if L_vals.size >= 32:
            l_dark = float(np.percentile(L_vals, float(cfg.get("capsule_dark_l_percentile", 28.0))))
            l_bright = float(np.percentile(L_vals, float(cfg.get("capsule_text_l_percentile", 68.0))))
            s_low = float(np.percentile(S_vals, float(cfg.get("capsule_text_s_percentile", 45.0)))) if S_vals.size else 96.0
            # Likely dark cap / black printing.  Penalize only broad visual evidence;
            # keep strong local_patch support alive.
            dark_cap_like = (L <= l_dark) & _m
            colored_or_bright_body = ((L > l_dark) | (S_hsv > s_low)) & _m
            text_like = (L >= l_bright) & (S_hsv <= max(s_low, 1.0) * 1.35) & _m
            text_sal = _float01((0.65 * line_sal + 0.35 * grad_sal) * text_like.astype(np.float32), _m, 50, 99.7)
            body_prior = np.ones_like(base_norm, dtype=np.float32)
            # Suppress dark-cap evidence unless raw patch-NN/local evidence is high.
            cap_suppress = float(cfg.get("capsule_dark_cap_suppression", 0.58))
            keep_support = np.clip(0.35 + 0.65 * np.maximum(base_norm, local_patch), 0.0, 1.0)
            body_prior[dark_cap_like] = np.maximum(1.0 - cap_suppress, keep_support[dark_cap_like])
            # Slightly favor colored body / printed-text surface.
            body_prior[colored_or_bright_body] = np.maximum(body_prior[colored_or_bright_body], float(cfg.get("capsule_body_prior_floor", 0.82)))

    surface_evidence = np.clip(
        float(cfg.get("capsule_line_weight", 0.46)) * line_sal +
        float(cfg.get("capsule_chroma_weight", 0.30)) * chroma_sal +
        float(cfg.get("capsule_gradient_weight", 0.24)) * grad_sal +
        float(cfg.get("capsule_text_weight", 0.22)) * text_sal,
        0.0, 1.0,
    ).astype(np.float32)
    surface_evidence = np.clip(surface_evidence * body_prior, 0.0, 1.0).astype(np.float32)

    # Agreement term: require local surface evidence to have Patch-NN support.
    # This prevents harmless speckles from replacing the strong baseline map.
    support_gamma = float(cfg.get("capsule_patch_support_gamma", 0.55))
    support = np.power(np.clip(0.35 + 0.65 * base_norm, 0.0, 1.0), support_gamma)
    candidate = np.maximum(local_patch, surface_evidence * support)

    # Suppress broad normal cap/seam activation where there is no surface evidence.
    broad_penalty = np.clip(1.0 - float(cfg.get("capsule_broad_suppression", 0.55)) * (1.0 - surface_evidence), 0.0, 1.0)
    broad_focused = np.maximum(candidate, float(cfg.get("capsule_raw_floor", 0.25)) * base_norm) * broad_penalty
    if boundary is not None:
        broad_focused[boundary] *= float(cfg.get("boundary_suppression", 0.50))
    if focus_mask is not None:
        broad_focused = np.where(focus_mask, broad_focused, 0.02 * broad_focused)

    # Capsule defects are often compact local marks/scratches on the body or
    # printed region.  The broad map above may still respond to the black cap,
    # seam, or normal imprint.  Build a compact connected-component candidate
    # from surface evidence + local Patch-NN residual, then softly mix it into
    # the final map only when the component is reliable.  This is map-only.
    compact_focus = np.zeros_like(base_norm, dtype=np.float32)
    compact_conf = 0.0
    compact_area = 0.0
    compact_component_score = 0.0
    if bool(cfg.get("capsule_compact_focus_enabled", True)):
        _fm = focus_mask if focus_mask is not None and np.any(focus_mask) else np.ones_like(base_norm, dtype=bool)
        compact_seed = np.clip(
            float(cfg.get("capsule_compact_local_weight", 0.45)) * local_patch +
            float(cfg.get("capsule_compact_surface_weight", 0.40)) * surface_evidence +
            float(cfg.get("capsule_compact_raw_weight", 0.15)) * base_norm,
            0.0, 1.0,
        )
        compact_seed = compact_seed * body_prior
        vals = compact_seed[_fm]
        if vals.size >= 32 and float(np.max(vals)) > 1e-6:
            q = float(cfg.get("capsule_compact_percentile", 94.0))
            thr = float(np.percentile(vals, q))
            # Also require at least weak Patch-NN or surface evidence.  This avoids
            # pure background/text speckles becoming the selected component.
            bw = (compact_seed >= thr) & _fm & ((base_norm >= float(cfg.get("capsule_compact_min_patch", 0.08))) | (surface_evidence >= float(cfg.get("capsule_compact_min_surface", 0.22))))
            open_r = max(1, int(round(min_dim * float(cfg.get("capsule_compact_open_ratio", 0.0025)))))
            close_r = max(1, int(round(min_dim * float(cfg.get("capsule_compact_close_ratio", 0.0040)))))
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
            bw = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_OPEN, k_open, iterations=1)
            bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close, iterations=1).astype(bool)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), 8)
            area_total = max(1, int(np.sum(_fm)))
            min_a = max(4, int(area_total * float(cfg.get("capsule_compact_min_area_ratio", 0.00035))))
            max_a = max(min_a + 1, int(area_total * float(cfg.get("capsule_compact_max_area_ratio", 0.090))))
            comps = []
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < min_a or area > max_a:
                    continue
                comp = labels == i
                c_seed = float(np.mean(compact_seed[comp]))
                c_patch = float(np.mean(base_norm[comp]))
                c_local = float(np.mean(local_patch[comp]))
                c_surf = float(np.mean(surface_evidence[comp]))
                c_body = float(np.mean(body_prior[comp]))
                c_area = float(area) / float(area_total)
                # Prefer compact components that have both surface evidence and
                # structural support, but keep very visible print/scratch defects.
                score = (0.34 * c_seed + 0.24 * c_patch + 0.24 * c_local + 0.18 * c_surf) * max(0.35, c_body)
                comps.append((score, c_area, comp))
            if comps:
                comps.sort(key=lambda t: t[0], reverse=True)
                keep_n = max(1, int(cfg.get("capsule_compact_max_components", 2)))
                for score, c_area, comp in comps[:keep_n]:
                    compact_focus[comp] = np.maximum(compact_focus[comp], compact_seed[comp])
                # Expand slightly to cover the annotated defect region, not only
                # the strongest edge pixels.
                dil_r = max(1, int(round(min_dim * float(cfg.get("capsule_compact_dilate_ratio", 0.006)))))
                k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
                comp_mask = cv2.dilate((compact_focus > 0).astype(np.uint8), k_dil, iterations=1).astype(bool)
                compact_focus = np.where(comp_mask, np.maximum(compact_focus, 0.70 * compact_seed), 0.0).astype(np.float32)
                compact_focus = cv2.GaussianBlur(compact_focus, (0, 0), max(0.35, min_dim * float(cfg.get("capsule_compact_smooth_ratio", 0.0025))))
                compact_component_score = float(comps[0][0])
                compact_area = float(sum(t[1] for t in comps[:keep_n]))
                compact_conf = float(np.clip(0.65 * compact_component_score + 0.35 * _top_mean(compact_focus, _fm, ratio=0.010), 0.0, 1.0))

    focused = broad_focused
    if compact_conf >= float(cfg.get("capsule_compact_min_confidence", 0.22)) and compact_area <= float(cfg.get("capsule_compact_max_total_area", 0.13)):
        mix = float(cfg.get("capsule_compact_mix_weight", 0.55))
        # Use max rather than replacement, so large/obvious defects retained in
        # Patch-NN are not deleted.
        focused = np.maximum((1.0 - mix) * broad_focused, mix * compact_focus + float(cfg.get("capsule_compact_raw_keep", 0.10)) * base_norm)

    # Light smoothing only; over-smoothing is what makes capsule maps blob-like.
    smooth = max(0.4, min_dim * float(cfg.get("capsule_surface_final_smooth_ratio", 0.0035)))
    focused = cv2.GaussianBlur(focused, (0, 0), smooth)

    vals_orig = base_map[mask] if mask is not None and np.any(mask) else base_map.reshape(-1)
    p99 = max(float(np.percentile(vals_orig, 99.0)), 1e-6)
    out = (focused * p99).astype(np.float32)

    # Diagnostics for adaptive fusion in main.py.
    conf = float(_top_mean(candidate, focus_mask, ratio=float(cfg.get("capsule_focus_top_ratio", 0.015))))
    base_tail = max(_top_mean(base_norm, mask, ratio=0.02), 1e-6)
    cand_tail = _top_mean(base_norm, candidate > np.percentile(candidate[focus_mask] if focus_mask is not None and np.any(focus_mask) else candidate.reshape(-1), 90.0), ratio=0.20)
    agreement = float(np.clip(cand_tail / base_tail, 0.0, 1.5) / 1.5)
    metrics = {
        "focus_confidence": conf,
        "focus_agreement": agreement,
        "focus_valid": 1.0 if conf >= float(cfg.get("capsule_min_focus_confidence", cfg.get("min_focus_confidence", 0.42))) else 0.0,
        "capsule_surface_line": float(_top_mean(line_sal, focus_mask, ratio=0.015)),
        "capsule_surface_chroma": float(_top_mean(chroma_sal, focus_mask, ratio=0.015)),
        "capsule_surface_grad": float(_top_mean(grad_sal, focus_mask, ratio=0.015)),
        "capsule_surface_text": float(_top_mean(text_sal, focus_mask, ratio=0.015)),
        "capsule_body_prior": float(_top_mean(body_prior, focus_mask, ratio=0.50)),
        "capsule_compact_confidence": float(compact_conf),
        "capsule_compact_area": float(compact_area),
        "capsule_compact_component_score": float(compact_component_score),
    }
    diags = {
        "local_focus": out.astype(np.float32),
        "capsule_surface_focus": out.astype(np.float32),
        "capsule_surface_evidence": (surface_evidence * p99).astype(np.float32),
        "capsule_text_focus": (text_sal * p99).astype(np.float32),
        "capsule_compact_focus": (compact_focus * p99).astype(np.float32),
    }
    return out.astype(np.float32), diags, metrics



def _fallback_foreground_from_rgb(rgb: np.ndarray, hw: Tuple[int, int]) -> Optional[np.ndarray]:
    """Simple dark-object foreground for screw/metal parts when instance masks are absent/noisy."""
    H, W = hw
    img = np.asarray(rgb)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img.astype(np.uint8)
    if gray.shape[:2] != (H, W):
        gray = cv2.resize(gray, (W, H), interpolation=cv2.INTER_LINEAR)
    # Screw images are usually dark metallic foreground on a bright background.
    blur = cv2.GaussianBlur(gray, (0, 0), max(1.0, min(H, W) * 0.006))
    try:
        _thr, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    except Exception:
        bw = (blur < np.percentile(blur, 55)).astype(np.uint8) * 255
    r = max(1, int(round(min(H, W) * 0.006)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k, iterations=1)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k, iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((bw > 0).astype(np.uint8), 8)
    if n <= 1:
        return None
    # Keep largest plausible foreground component.
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = int(np.argmax(areas)) + 1
    fg = labels == idx
    ratio = float(fg.mean())
    if ratio < 0.01 or ratio > 0.90:
        return None
    return fg.astype(bool)


def _major_axis_coordinates(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return normalized coordinate along object major axis and centered orthogonal coordinate."""
    ys, xs = np.nonzero(mask)
    H, W = mask.shape[:2]
    q = np.zeros((H, W), dtype=np.float32)
    u = np.zeros((H, W), dtype=np.float32)
    if len(xs) < 16:
        return q, u, False
    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    mu = pts.mean(axis=0, keepdims=True)
    X = pts - mu
    cov = (X.T @ X) / max(1, len(pts) - 1)
    vals, vecs = np.linalg.eigh(cov)
    v = vecs[:, int(np.argmax(vals))].astype(np.float32)
    n = np.array([-v[1], v[0]], dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    P = np.stack([xx - float(mu[0, 0]), yy - float(mu[0, 1])], axis=-1)
    t = P[..., 0] * v[0] + P[..., 1] * v[1]
    o = P[..., 0] * n[0] + P[..., 1] * n[1]
    t_fg = t[mask]
    lo, hi = float(np.percentile(t_fg, 1.0)), float(np.percentile(t_fg, 99.0))
    if hi <= lo + 1e-6:
        return q, u, False
    q = np.clip((t - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)
    # Normalize orthogonal coordinate by robust half width.
    o_fg = np.abs(o[mask])
    scale = max(float(np.percentile(o_fg, 95.0)), 1.0)
    u = (o / scale).astype(np.float32)
    return q, u, True



def _screw_silhouette_missing_focus(
    fg: np.ndarray,
    base_norm: np.ndarray,
    local: np.ndarray,
    detail_n: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    ok_axis: bool,
    cfg: dict,
) -> tuple[np.ndarray, dict[str, float], dict[str, np.ndarray]]:
    """Detect missing-material screw defects from the silhouette.

    Patch-NN often misses missing screw tips or chipped thread regions because
    the *observed* pixels still look like normal metal/background.  This branch
    estimates a smooth expected screw silhouette from the query foreground itself
    and highlights small regions that are inside the expected envelope but absent
    from the observed foreground.  It is map-first and conservatively score-gated.
    """
    H, W = fg.shape[:2]
    min_dim = min(H, W)
    zeros = np.zeros((H, W), dtype=np.float32)
    metrics = {
        "screw_shape_missing_confidence": 0.0,
        "screw_shape_missing_area": 0.0,
        "screw_shape_missing_support": 0.0,
        "screw_shape_missing_valid": 0.0,
    }
    if not ok_axis or int(fg.sum()) < 64:
        return zeros, metrics, {"screw_shape_missing": zeros, "screw_expected_shape": zeros}

    fg_bool = fg.astype(bool)
    qv = q[fg_bool].astype(np.float32)
    uv = u[fg_bool].astype(np.float32)
    if qv.size < 64:
        return zeros, metrics, {"screw_shape_missing": zeros, "screw_expected_shape": zeros}

    nb = int(cfg.get("screw_shape_bins", 96))
    nb = max(32, min(160, nb))
    eps = 1e-6
    qmin, qmax = float(np.percentile(qv, 0.5)), float(np.percentile(qv, 99.5))
    if qmax <= qmin + 0.05:
        return zeros, metrics, {"screw_shape_missing": zeros, "screw_expected_shape": zeros}

    # Estimate left/right silhouette envelopes per axis bin.
    bins = np.linspace(qmin, qmax, nb + 1, dtype=np.float32)
    left = np.full(nb, np.nan, dtype=np.float32)
    right = np.full(nb, np.nan, dtype=np.float32)
    count = np.zeros(nb, dtype=np.float32)
    for i in range(nb):
        m = (qv >= bins[i]) & (qv < bins[i + 1])
        if int(m.sum()) >= 3:
            vals = uv[m]
            left[i] = float(np.percentile(vals, 4.0))
            right[i] = float(np.percentile(vals, 96.0))
            count[i] = float(m.sum())
    valid = np.isfinite(left) & np.isfinite(right)
    if int(valid.sum()) < max(12, nb // 4):
        return zeros, metrics, {"screw_shape_missing": zeros, "screw_expected_shape": zeros}

    # Fill gaps and smooth the envelope.  This intentionally removes small
    # silhouette defects while preserving the global head/shaft/tip shape.
    idx = np.arange(nb, dtype=np.float32)
    left = np.interp(idx, idx[valid], left[valid]).astype(np.float32)
    right = np.interp(idx, idx[valid], right[valid]).astype(np.float32)
    width = np.maximum(right - left, eps)
    smooth_sigma = max(1.0, nb * float(cfg.get("screw_shape_smooth_ratio", 0.035)))
    left_s = cv2.GaussianBlur(left.reshape(1, -1), (0, 0), smooth_sigma).reshape(-1)
    right_s = cv2.GaussianBlur(right.reshape(1, -1), (0, 0), smooth_sigma).reshape(-1)
    width_s = np.maximum(right_s - left_s, eps)

    # Slightly expand the expected envelope.  Missing material should be inside
    # this smooth shape but absent from the real mask.
    margin = float(cfg.get("screw_shape_margin", 0.10))
    left_e = left_s - margin * width_s
    right_e = right_s + margin * width_s

    # Convert q to bin index for every pixel.
    qi = np.clip(((q - qmin) / (qmax - qmin + eps) * (nb - 1)).astype(np.int32), 0, nb - 1)
    expected = (q >= qmin) & (q <= qmax) & (u >= left_e[qi]) & (u <= right_e[qi])

    # Remove overlarge smooth areas and keep only near-boundary missing regions.
    expected_u8 = expected.astype(np.uint8)
    close_r = max(1, int(round(min_dim * float(cfg.get("screw_shape_close_ratio", 0.006)))))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
    expected_u8 = cv2.morphologyEx(expected_u8, cv2.MORPH_CLOSE, k_close, iterations=1)
    expected = expected_u8.astype(bool)

    miss = expected & (~fg_bool)
    # Only consider missing regions adjacent to the real screw.
    prox_r = max(1, int(round(min_dim * float(cfg.get("screw_shape_proximity_ratio", 0.022)))))
    k_prox = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * prox_r + 1, 2 * prox_r + 1))
    near = cv2.dilate(fg_bool.astype(np.uint8), k_prox, iterations=1).astype(bool)
    miss &= near

    # Thread grooves are normal.  Suppress dense repeated side grooves by
    # requiring local image/patch support or endpoint support.
    tip_prior = np.zeros_like(base_norm, dtype=np.float32)
    q_fg = q[fg_bool]
    end0 = fg_bool & (q <= np.percentile(q_fg, 18))
    end1 = fg_bool & (q >= np.percentile(q_fg, 82))
    w0 = float(np.percentile(np.abs(u[end0]), 80)) if np.any(end0) else 1e6
    w1 = float(np.percentile(np.abs(u[end1]), 80)) if np.any(end1) else 1e6
    tip_q = qmin if w0 < w1 else qmax
    q_span = max(qmax - qmin, eps)
    dist_tip = np.abs((q - tip_q) / q_span)
    tip_prior = np.exp(-(dist_tip ** 2) / (2.0 * float(cfg.get("screw_shape_tip_sigma", 0.16)) ** 2)).astype(np.float32)

    # Build evidence around the missing area from adjacent observed pixels.
    ring_r = max(1, int(round(min_dim * float(cfg.get("screw_shape_ring_ratio", 0.018)))))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_r + 1, 2 * ring_r + 1))
    miss_ring = cv2.dilate(miss.astype(np.uint8), k_ring, iterations=1).astype(bool) & (fg_bool | expected)
    support = np.clip(
        0.45 * cv2.dilate(base_norm.astype(np.float32), k_ring) +
        0.35 * cv2.dilate(local.astype(np.float32), k_ring) +
        0.20 * cv2.dilate(detail_n.astype(np.float32), k_ring),
        0.0, 1.0,
    )
    support = np.maximum(support, float(cfg.get("screw_shape_tip_boost", 0.35)) * tip_prior)

    miss_u8 = miss.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(miss_u8, 8)
    total = max(1, int(fg_bool.sum()))
    min_a = max(3, int(total * float(cfg.get("screw_shape_min_area_ratio", 0.00035))))
    max_a = max(min_a + 1, int(total * float(cfg.get("screw_shape_max_area_ratio", 0.11))))
    comps = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_a or area > max_a:
            continue
        comp = labels == i
        comp_near = cv2.dilate(comp.astype(np.uint8), k_ring, iterations=1).astype(bool)
        s_support = float(np.mean(support[comp_near])) if np.any(comp_near) else 0.0
        s_tip = float(np.mean(tip_prior[comp]))
        s_area = area / float(total)
        score = 0.56 * s_support + 0.30 * s_tip + 0.14 * min(s_area / max(float(cfg.get("screw_shape_target_area_ratio", 0.018)), eps), 1.0)
        comps.append((score, s_support, s_tip, s_area, comp))
    if not comps:
        return zeros, metrics, {"screw_shape_missing": zeros, "screw_expected_shape": expected.astype(np.float32)}
    comps.sort(key=lambda x: x[0], reverse=True)
    keep_n = max(1, int(cfg.get("screw_shape_max_components", 2)))
    out = np.zeros((H, W), dtype=np.float32)
    area_sum = 0.0
    for score, s_support, s_tip, s_area, comp in comps[:keep_n]:
        area_sum += s_area
        comp_d = cv2.dilate(comp.astype(np.uint8), k_ring, iterations=1).astype(bool)
        out[comp_d] = np.maximum(out[comp_d], score * np.maximum(support[comp_d], 0.35 + 0.65 * tip_prior[comp_d]))
    blur = max(0.35, min_dim * float(cfg.get("screw_shape_smooth_out_ratio", 0.0035)))
    out = cv2.GaussianBlur(out, (0, 0), blur)
    out = _float01(out, expected | fg_bool, 1, 99.5)
    conf = float(np.clip(comps[0][0], 0.0, 1.0))
    metrics.update({
        "screw_shape_missing_confidence": conf,
        "screw_shape_missing_area": float(area_sum),
        "screw_shape_missing_support": float(comps[0][1]),
        "screw_shape_missing_valid": float(conf >= float(cfg.get("screw_shape_min_confidence", 0.38)) and area_sum <= float(cfg.get("screw_shape_max_total_area", 0.18))),
    })
    diags = {
        "screw_shape_missing": out.astype(np.float32),
        "screw_expected_shape": expected.astype(np.float32),
    }
    return out.astype(np.float32), metrics, diags


def _screw_thread_tip_focus(
    base_map: np.ndarray,
    rgb: np.ndarray,
    mask: Optional[np.ndarray],
    cfg: dict,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Geometry-aware Patch-NN map for MVTec screw.

    This is map-only.  Screw Patch-NN often highlights the whole head/shaft
    because pose and metallic shading vary strongly.  The GT defects, however,
    are usually compact deformations/scratches around the tip, threads, neck,
    or head surface.  This branch keeps the baseline map but adds a local,
    geometry-aware residual using foreground, major-axis coordinates, edge/thread
    support, and compact component selection.
    """
    H, W = base_map.shape[:2]
    min_dim = min(H, W)
    img = np.asarray(rgb)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    fg = mask if mask is not None and np.any(mask) else None
    if fg is None or float(np.mean(fg)) < 0.01 or float(np.mean(fg)) > 0.80:
        fg = _fallback_foreground_from_rgb(img, (H, W))
    if fg is None:
        fg = np.ones((H, W), dtype=bool)

    # Interior removes the silhouette/bounding box halo, but keep a boundary band
    # as many screw anomalies are at the tip or thread edge.
    er = max(1, int(round(min_dim * float(cfg.get("screw_erode_ratio", 0.006)))))
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1))
    interior = cv2.erode(fg.astype(np.uint8), k_er, iterations=1).astype(bool)
    if interior.sum() < max(32, int(fg.sum() * 0.45)):
        interior = fg
    boundary = fg & (~interior)

    base_norm = _float01(base_map, fg, 5, 99.4)
    local = _local_positive_residual(base_norm, fg, sigma_ratio=float(cfg.get("screw_local_sigma_ratio", 0.035)))
    local = _float01(local, fg, 5, 99.6)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad_n = _float01(grad, fg, 45, 99.7)
    # Top-hat/black-hat catch local scratches and thread deformations.
    ksz = max(5, int(round(min_dim * float(cfg.get("screw_detail_kernel_ratio", 0.018)))) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    detail = np.maximum(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kern), cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kern))
    detail_n = _float01(detail, fg, 55, 99.8)

    q, u, ok_axis = _major_axis_coordinates(fg)
    tip_prior = np.zeros((H, W), dtype=np.float32)
    thread_prior = np.ones((H, W), dtype=np.float32) * 0.55
    if ok_axis:
        # Choose the narrower end as the screw tip; the other end is usually the head.
        end0 = fg & (q <= 0.18)
        end1 = fg & (q >= 0.82)
        width0 = float(np.percentile(np.abs(u[end0]), 80)) if np.any(end0) else 1e6
        width1 = float(np.percentile(np.abs(u[end1]), 80)) if np.any(end1) else 1e6
        tip_q = 0.0 if width0 < width1 else 1.0
        dist_tip = np.abs(q - tip_q)
        tip_sigma = float(cfg.get("screw_tip_sigma", 0.105))
        tip_prior = np.exp(-(dist_tip ** 2) / (2.0 * tip_sigma * tip_sigma)).astype(np.float32)
        # Thread/body prior: middle-to-tip part, downweight very broad head unless
        # it has strong local residual/detail.
        if tip_q > 0.5:
            thread_prior = np.clip((q - 0.18) / 0.64, 0.0, 1.0)
        else:
            thread_prior = np.clip((0.82 - q) / 0.64, 0.0, 1.0)
        thread_prior = (0.45 + 0.55 * thread_prior).astype(np.float32)

    support = np.power(np.clip(0.30 + 0.70 * base_norm, 0.0, 1.0), float(cfg.get("screw_patch_support_gamma", 0.65)))

    # Regular screw threads are naturally high-gradient; using raw grad/detail
    # as anomaly evidence over-highlights every ridge.  Gate those terms by the
    # local Patch-NN residual so only *irregular* thread/head/tip details survive.
    local_gate = np.clip(float(cfg.get("screw_detail_local_floor", 0.25)) + (1.0 - float(cfg.get("screw_detail_local_floor", 0.25))) * local, 0.0, 1.0)
    detail_term = detail_n * support * local_gate
    grad_term = grad_n * support * local_gate
    tip_term = tip_prior * np.maximum(local, float(cfg.get("screw_tip_raw_keep", 0.55)) * base_norm)

    evidence = np.clip(
        float(cfg.get("screw_local_weight", 0.56)) * local +
        float(cfg.get("screw_detail_weight", 0.18)) * detail_term +
        float(cfg.get("screw_grad_weight", 0.10)) * grad_term +
        float(cfg.get("screw_tip_weight", 0.28)) * tip_term,
        0.0, 1.0,
    ).astype(np.float32)
    evidence *= fg.astype(np.float32)

    # Downweight broad smooth head/shaft activations that do not have local/detail support.
    broad_supp = float(cfg.get("screw_broad_suppression", 0.65))
    focused = np.maximum(evidence, float(cfg.get("screw_raw_floor", 0.14)) * base_norm)
    focused *= np.clip(1.0 - broad_supp * (1.0 - np.maximum(local, detail_term)), 0.0, 1.0)

    # Head shading is a frequent false positive.  Suppress broad head activation
    # unless it is supported by local residual or detail.  The head is the end
    # opposite to the narrow tip.
    head_prior = np.zeros_like(base_norm, dtype=np.float32)
    if ok_axis:
        head_q = 1.0 - tip_q
        head_sigma = float(cfg.get("screw_head_sigma", 0.16))
        head_prior = np.exp(-((q - head_q) ** 2) / (2.0 * head_sigma * head_sigma)).astype(np.float32)
        head_supp = float(cfg.get("screw_head_suppression", 0.50))
        head_keep = np.maximum(local, detail_term)
        focused *= np.clip(1.0 - head_supp * head_prior * (1.0 - head_keep), 0.0, 1.0)

    # Retain some boundary/tip support because screw anomalies are often on the silhouette.
    focused[boundary] = np.maximum(focused[boundary], float(cfg.get("screw_boundary_keep", 0.30)) * base_norm[boundary] * np.maximum(grad_n[boundary] * local_gate[boundary], tip_prior[boundary]))
    focused *= thread_prior
    focused = np.where(fg, focused, 0.02 * focused)

    # Compact component candidate for tiny tip/thread defects.  Mix gently rather
    # than replacing the map; this prevents large defects from disappearing.
    compact = np.zeros_like(focused, dtype=np.float32)
    comp_conf = 0.0
    comp_area = 0.0
    vals = evidence[fg]
    if vals.size >= 32 and float(np.max(vals)) > 1e-6 and bool(cfg.get("screw_compact_enabled", True)):
        thr = float(np.percentile(vals, float(cfg.get("screw_compact_percentile", 93.0))))
        bw = (evidence >= thr) & fg & ((base_norm >= float(cfg.get("screw_compact_min_patch", 0.07))) | (detail_n >= float(cfg.get("screw_compact_min_detail", 0.18))))
        close_r = max(1, int(round(min_dim * float(cfg.get("screw_compact_close_ratio", 0.004)))) )
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
        bw = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_CLOSE, k_close, iterations=1).astype(bool)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), 8)
        total = max(1, int(fg.sum()))
        min_a = max(3, int(total * float(cfg.get("screw_compact_min_area_ratio", 0.00025))))
        max_a = max(min_a + 1, int(total * float(cfg.get("screw_compact_max_area_ratio", 0.12))))
        comps = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_a or area > max_a:
                continue
            comp = labels == i
            c_score = 0.40 * float(np.mean(evidence[comp])) + 0.28 * float(np.mean(base_norm[comp])) + 0.20 * float(np.mean(local[comp])) + 0.12 * float(np.mean(detail_n[comp]))
            # Slightly prefer tip/thread-supported components, but not exclusively.
            c_score *= (0.75 + 0.25 * float(np.mean(np.maximum(tip_prior, thread_prior)[comp])))
            comps.append((c_score, area / float(total), comp))
        if comps:
            comps.sort(key=lambda t: t[0], reverse=True)
            keep_n = max(1, int(cfg.get("screw_compact_max_components", 2)))
            for score, ar, comp in comps[:keep_n]:
                compact[comp] = np.maximum(compact[comp], evidence[comp])
                comp_area += ar
            dil = max(1, int(round(min_dim * float(cfg.get("screw_compact_dilate_ratio", 0.006)))))
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1))
            cm = cv2.dilate((compact > 0).astype(np.uint8), k_dil, iterations=1).astype(bool)
            compact = np.where(cm, np.maximum(compact, 0.65 * evidence), 0.0).astype(np.float32)
            compact = cv2.GaussianBlur(compact, (0, 0), max(0.35, min_dim * float(cfg.get("screw_compact_smooth_ratio", 0.003))))
            comp_conf = float(np.clip(0.65 * comps[0][0] + 0.35 * _top_mean(compact, fg, ratio=0.015), 0.0, 1.0))

    if comp_conf >= float(cfg.get("screw_compact_min_confidence", 0.22)) and comp_area <= float(cfg.get("screw_compact_max_total_area", 0.18)):
        mix = float(cfg.get("screw_compact_mix_weight", 0.48))
        focused = np.maximum((1.0 - mix) * focused, mix * compact + float(cfg.get("screw_compact_raw_keep", 0.10)) * base_norm)

    # The shape-completion branch was removed from the active screw path because
    # the full-class audit showed it was not discriminative.  The active screw
    # localization is intentionally restricted to three Patch-NN-derived maps:
    #   1) patchnn_focus_candidate: broad Patch-NN + local residual candidate
    #   2) local_focus: local positive Patch-NN residual
    #   3) screw_focus: geometry-aware focused Patch-NN map
    # This keeps the source simple and prevents non-useful diagnostics from
    # influencing score or pixel maps.
    p99 = max(float(np.percentile(base_map[fg], 99.0)), 1e-6)

    candidate = np.clip(
        float(cfg.get("screw_candidate_raw_weight", 0.38)) * base_norm +
        float(cfg.get("screw_candidate_local_weight", 0.62)) * np.maximum(local, 0.50 * evidence),
        0.0, 1.0,
    )
    candidate = np.where(fg, candidate, 0.02 * candidate).astype(np.float32)

    local_map = np.clip(np.maximum(local, float(cfg.get("screw_local_keep", 0.30)) * base_norm) * thread_prior, 0.0, 1.0)
    local_map = np.where(fg, local_map, 0.02 * local_map).astype(np.float32)

    smooth = max(0.45, min_dim * float(cfg.get("screw_final_smooth_ratio", 0.0035)))
    screw_focus = cv2.GaussianBlur(focused, (0, 0), smooth).astype(np.float32)

    # Screw v3: use screw_focus as the baseline localization map.
    # The class-level audit showed patch/local/focus scores are not reliable as
    # image-level classifiers, but visually the screw_focus map is the most
    # precise locator.  Therefore patchnn_focus_candidate and local_focus are
    # used only as weak support/modulators, not as equal map sources.
    if bool(cfg.get("screw_focus_baseline", True)):
        w_patch = float(cfg.get("screw_support_patch_weight", 0.08))
        w_local = float(cfg.get("screw_support_local_weight", 0.17))
        w_focus = float(cfg.get("screw_support_focus_weight", 0.75))
        denom = max(w_patch + w_local + w_focus, 1e-6)
        support_mix = (w_patch * candidate + w_local * local_map + w_focus * screw_focus) / denom
        # Support may boost screw_focus where local/patch evidence agrees, but
        # cannot move the map far away from screw_focus.
        support_agree = np.power(np.clip(np.maximum(local_map, 1e-6) * np.maximum(candidate, 1e-6), 0.0, 1.0), 0.5)
        baseline_keep = float(cfg.get("screw_focus_baseline_keep", 0.78))
        support_weight = float(cfg.get("screw_support_weight", 0.22))
        boosted_focus = np.clip(screw_focus * (0.80 + 0.35 * support_agree), 0.0, 1.0)
        out_norm = np.clip(
            baseline_keep * boosted_focus +
            support_weight * support_mix +
            (1.0 - baseline_keep - support_weight) * screw_focus,
            0.0, 1.0,
        )
    elif bool(cfg.get("screw_three_map_consensus", True)):
        w_patch = float(cfg.get("screw_three_map_patch_weight", 0.25))
        w_local = float(cfg.get("screw_three_map_local_weight", 0.35))
        w_focus = float(cfg.get("screw_three_map_focus_weight", 0.40))
        denom = max(w_patch + w_local + w_focus, 1e-6)
        consensus = (w_patch * candidate + w_local * local_map + w_focus * screw_focus) / denom
        agree = np.power(np.clip(candidate * local_map * np.maximum(screw_focus, 1e-6), 0.0, 1.0), 1.0 / 3.0)
        agreement_weight = float(cfg.get("screw_three_map_agreement_weight", 0.35))
        out_norm = np.clip((1.0 - agreement_weight) * consensus + agreement_weight * np.maximum(consensus, agree), 0.0, 1.0)
    else:
        out_norm = screw_focus

    out = (out_norm * p99).astype(np.float32)
    candidate_out = (candidate * p99).astype(np.float32)
    local_out = (local_map * p99).astype(np.float32)
    screw_out = (screw_focus * p99).astype(np.float32)

    patch_score = float(_top_mean(candidate, fg, ratio=float(cfg.get("screw_score_top_ratio", 0.018))))
    local_score = float(_top_mean(local_map, fg, ratio=float(cfg.get("screw_score_top_ratio", 0.018))))
    focus_score = float(_top_mean(screw_focus, fg, ratio=float(cfg.get("screw_score_top_ratio", 0.018))))
    consensus_score = float(_top_mean(out_norm, fg, ratio=float(cfg.get("screw_score_top_ratio", 0.018))))

    metrics = {
        "screw_patch_focus_score": patch_score,
        "screw_local_focus_score": local_score,
        "screw_focus_score": focus_score,
        "screw_focus_consensus_score": consensus_score,
        "screw_focus_valid": 1.0,
        # Compatibility aliases used by main.py for map-reliability gating.
        "screw_focus_confidence": consensus_score,
        "screw_compact_confidence": float(comp_conf),
        "screw_compact_area": float(comp_area),
        "screw_tip_support": float(_top_mean(tip_prior * base_norm, fg, ratio=0.02)),
        "screw_detail_support": float(_top_mean(detail_term, fg, ratio=0.02)),
    }
    diags = {
        "patchnn_focus_candidate": candidate_out,
        "local_focus": local_out,
        "screw_focus": screw_out,
    }
    return out.astype(np.float32), diags, metrics



def _transistor_lead_body_focus(
    base_map: np.ndarray,
    rgb: np.ndarray,
    mask: Optional[np.ndarray],
    cfg: dict,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Transistor focus map for missing/bent leads and subtle body defects.

    Transistor patch-NN frequently fires on the perforated background board or
    on broad case shading.  The actual defects in MVTec transistor are usually
    missing/bent/cut leads or small case damage.  This branch therefore keeps
    the Patch-NN evidence but routes it through an object foreground, a thin
    lead/protrusion prior, and a compact local residual.  It is map-first; image
    scoring is handled in main.py by patch_nn/CAPM NN fusion.
    """
    H, W = base_map.shape[:2]
    min_dim = min(H, W)
    img = np.asarray(rgb)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    # Start from SAM/GDINO union if available, then force a single transistor
    # object component.  This removes board holes/stripes, which otherwise look
    # like strong anomalies in raw Patch-NN maps.
    if mask is None or not np.any(mask) or float(np.mean(mask)) < 0.005 or float(np.mean(mask)) > 0.70:
        fg0 = _fallback_foreground_from_rgb(img, (H, W))
        if fg0 is None:
            fg0 = np.ones((H, W), dtype=bool)
    else:
        fg0 = mask.astype(bool)
    close_r = max(1, int(round(min_dim * float(cfg.get("transistor_fg_close_ratio", 0.010)))))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
    fg_close = cv2.morphologyEx(fg0.astype(np.uint8), cv2.MORPH_CLOSE, k_close, iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg_close.astype(np.uint8), 8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + int(np.argmax(areas))
        fg = labels == keep
    else:
        fg = fg_close.astype(bool)
    if int(fg.sum()) < 64:
        fg = fg0.astype(bool)

    base_norm = _float01(base_map, fg, 5, 99.35)
    local = _local_positive_residual(base_norm, fg, sigma_ratio=float(cfg.get("transistor_local_sigma_ratio", 0.040)))
    local = _float01(local, fg, 5, 99.6)
    detail, _core_like, texture = _image_detail_maps(img, fg)

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    S = hsv[..., 1]
    bright = _float01(L, fg, 55, 99.5)
    low_sat = 1.0 - _float01(S, fg, 30, 95)
    dark = 1.0 - _float01(L, fg, 2, 70)

    # Body core: erode the object so thin leads disappear.  A small dilation of
    # this core gives the case region; foreground outside it is likely lead /
    # protrusion.  This is intentionally geometric and category-specific.
    er = max(1, int(round(min_dim * float(cfg.get("transistor_body_erode_ratio", 0.022)))))
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1))
    body_core = cv2.erode(fg.astype(np.uint8), k_er, iterations=1).astype(bool)
    if int(body_core.sum()) < max(24, int(fg.sum() * 0.20)):
        body_core = fg.copy()
    bd = max(1, int(round(min_dim * float(cfg.get("transistor_body_dilate_ratio", 0.018)))))
    k_bd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bd + 1, 2 * bd + 1))
    body_region = cv2.dilate(body_core.astype(np.uint8), k_bd, iterations=1).astype(bool) & fg
    protrusion = fg & (~body_region)

    # Metallic/lead prior: bright or low-saturation high-detail protrusions.
    metal_like = np.clip(0.42 * bright + 0.30 * low_sat + 0.28 * detail, 0.0, 1.0)
    lead_prior = np.clip(
        float(cfg.get("transistor_lead_protrusion_weight", 0.70)) * protrusion.astype(np.float32) +
        float(cfg.get("transistor_lead_metal_weight", 0.30)) * metal_like,
        0.0, 1.0,
    )
    lead_prior *= fg.astype(np.float32)

    # Case defects: subtle scratches/dents on the dark body need local residual
    # and detail support; broad body shading alone is suppressed.
    body_prior = body_region.astype(np.float32) * np.clip(0.55 * dark + 0.45 * detail, 0.0, 1.0)

    lead_evidence = np.clip(
        float(cfg.get("transistor_lead_patch_weight", 0.54)) * base_norm +
        float(cfg.get("transistor_lead_local_weight", 0.34)) * local +
        float(cfg.get("transistor_lead_detail_weight", 0.12)) * detail,
        0.0, 1.0,
    ) * np.clip(float(cfg.get("transistor_lead_prior_floor", 0.20)) + lead_prior, 0.0, 1.0)

    body_evidence = np.clip(
        float(cfg.get("transistor_body_patch_weight", 0.45)) * base_norm +
        float(cfg.get("transistor_body_local_weight", 0.42)) * local +
        float(cfg.get("transistor_body_detail_weight", 0.13)) * texture,
        0.0, 1.0,
    ) * np.clip(float(cfg.get("transistor_body_prior_floor", 0.12)) + body_prior, 0.0, 1.0)

    # Prefer lead anomalies, but keep body evidence for cracked/damaged-case
    # defects.  Compact selection prevents the board/background from dominating.
    evidence = np.maximum(lead_evidence, float(cfg.get("transistor_body_evidence_weight", 0.55)) * body_evidence)
    evidence = np.where(fg, evidence, 0.0).astype(np.float32)

    compact = np.zeros_like(evidence, dtype=np.float32)
    vals = evidence[fg]
    comp_area = 0.0
    comp_conf = 0.0
    if vals.size >= 32 and float(np.max(vals)) > 1e-6:
        thr = float(np.percentile(vals, float(cfg.get("transistor_compact_percentile", 90.0))))
        bw = (evidence >= thr) & fg & (base_norm >= float(cfg.get("transistor_compact_min_patch", 0.045)))
        open_r = max(1, int(round(min_dim * float(cfg.get("transistor_compact_open_ratio", 0.0025)))))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
        bw = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_OPEN, k_open, iterations=1).astype(bool)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), 8)
        total = max(1, int(fg.sum()))
        min_a = max(3, int(total * float(cfg.get("transistor_compact_min_area_ratio", 0.00025))))
        max_a = max(min_a + 1, int(total * float(cfg.get("transistor_compact_max_area_ratio", 0.14))))
        comps = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_a or area > max_a:
                continue
            comp = labels == i
            lead_s = float(np.mean(lead_prior[comp]))
            body_s = float(np.mean(body_prior[comp]))
            score = (0.42 * float(np.mean(evidence[comp])) +
                     0.28 * float(np.mean(base_norm[comp])) +
                     0.18 * float(np.mean(local[comp])) +
                     0.12 * max(lead_s, body_s))
            comps.append((score, area / float(total), comp))
        if comps:
            comps.sort(key=lambda t: t[0], reverse=True)
            keep_n = max(1, int(cfg.get("transistor_compact_max_components", 3)))
            for score, ar, comp in comps[:keep_n]:
                compact[comp] = np.maximum(compact[comp], evidence[comp])
                comp_area += ar
            dil = max(1, int(round(min_dim * float(cfg.get("transistor_compact_dilate_ratio", 0.006)))))
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1))
            cm = cv2.dilate((compact > 0).astype(np.uint8), k_dil, iterations=1).astype(bool)
            compact = np.where(cm, np.maximum(compact, 0.70 * evidence), 0.0).astype(np.float32)
            compact = cv2.GaussianBlur(compact, (0, 0), max(0.35, min_dim * float(cfg.get("transistor_compact_smooth_ratio", 0.0035))))
            comp_conf = float(np.clip(0.65 * comps[0][0] + 0.35 * _top_mean(compact, fg, ratio=0.015), 0.0, 1.0))

    # Final focus map.  Keep some baseline lead/body evidence so large missing
    # or bent leads do not shrink to one tiny spot.
    focus_mix = float(cfg.get("transistor_compact_mix_weight", 0.62))
    focus_norm = np.maximum((1.0 - focus_mix) * evidence, focus_mix * compact + float(cfg.get("transistor_raw_keep", 0.10)) * base_norm)
    focus_norm = np.where(fg, focus_norm, 0.02 * focus_norm).astype(np.float32)
    p99 = max(float(np.percentile(base_map[fg], 99.0)), 1e-6)
    out = cv2.GaussianBlur(focus_norm * p99, (0, 0), max(0.45, min_dim * float(cfg.get("transistor_final_smooth_ratio", 0.0035))))

    lead_map = (lead_evidence * p99).astype(np.float32)
    body_map = (body_evidence * p99).astype(np.float32)
    compact_map = (compact * p99).astype(np.float32)
    metrics = {
        "transistor_focus_score": float(_top_mean(focus_norm, fg, ratio=float(cfg.get("transistor_score_top_ratio", 0.020)))),
        "transistor_lead_focus_score": float(_top_mean(lead_evidence, fg, ratio=float(cfg.get("transistor_score_top_ratio", 0.020)))),
        "transistor_body_focus_score": float(_top_mean(body_evidence, fg, ratio=float(cfg.get("transistor_score_top_ratio", 0.020)))),
        "transistor_compact_area": float(comp_area),
        "transistor_compact_confidence": float(comp_conf),
        "transistor_focus_valid": 1.0,
    }
    diags = {
        "transistor_focus": out.astype(np.float32),
        "transistor_lead_focus": lead_map,
        "transistor_body_focus": body_map,
        "transistor_compact_focus": compact_map,
    }
    return out.astype(np.float32), diags, metrics

def _toothbrush_bristle_focus(
    base_map: np.ndarray,
    rgb: np.ndarray,
    mask: Optional[np.ndarray],
    cfg: dict,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Compact Patch-NN focus for toothbrush/bristle defects.

    Toothbrush has repeated bristle/color structure, so raw patch-NN often
    highlights the entire brush head. This branch keeps Patch-NN evidence as
    source signal but turns it into compact local residual components.
    It is map-only; image-level scoring remains controlled by patch_nn.
    """
    H, W = base_map.shape[:2]
    min_dim = min(H, W)
    if mask is None or not np.any(mask):
        mask = np.ones((H, W), dtype=bool)

    fg = mask.astype(bool)
    base_norm = _float01(base_map, fg, 5, 99.3)
    local = _local_positive_residual(base_norm, fg, sigma_ratio=float(cfg.get("toothbrush_local_sigma_ratio", 0.040)))
    local = _float01(local, fg, 5, 99.6)
    _detail, _core, texture = _image_detail_maps(rgb, fg)

    patch_support = np.power(np.clip(base_norm, 0.0, 1.0), float(cfg.get("toothbrush_patch_gamma", 0.70)))
    evidence = np.clip(
        float(cfg.get("toothbrush_local_weight", 0.58)) * local +
        float(cfg.get("toothbrush_patch_weight", 0.32)) * patch_support +
        float(cfg.get("toothbrush_texture_weight", 0.10)) * texture,
        0.0, 1.0,
    ).astype(np.float32)
    evidence *= fg.astype(np.float32)

    candidate = np.clip(
        float(cfg.get("toothbrush_candidate_local_weight", 0.70)) * local +
        float(cfg.get("toothbrush_candidate_patch_weight", 0.30)) * base_norm,
        0.0, 1.0,
    ).astype(np.float32)
    candidate *= fg.astype(np.float32)

    compact = np.zeros_like(evidence, dtype=np.float32)
    vals = evidence[fg]
    if vals.size >= 32 and float(np.max(vals)) > 1e-6:
        thr = float(np.percentile(vals, float(cfg.get("toothbrush_compact_percentile", 94.0))))
        bw = (evidence >= thr) & fg & (base_norm >= float(cfg.get("toothbrush_compact_min_patch", 0.06)))
        open_r = max(1, int(round(min_dim * float(cfg.get("toothbrush_compact_open_ratio", 0.0025)))))
        close_r = max(1, int(round(min_dim * float(cfg.get("toothbrush_compact_close_ratio", 0.0050)))))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
        bw = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_OPEN, k_open, iterations=1)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close, iterations=1).astype(bool)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), 8)
        total = max(1, int(fg.sum()))
        min_a = max(3, int(total * float(cfg.get("toothbrush_compact_min_area_ratio", 0.00020))))
        max_a = max(min_a + 1, int(total * float(cfg.get("toothbrush_compact_max_area_ratio", 0.075))))
        comps = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_a or area > max_a:
                continue
            comp = labels == i
            score = (
                0.48 * float(np.mean(evidence[comp])) +
                0.27 * float(np.mean(local[comp])) +
                0.20 * float(np.mean(base_norm[comp])) +
                0.05 * float(np.mean(texture[comp]))
            )
            comps.append((score, area / float(total), comp))
        if comps:
            comps.sort(key=lambda t: t[0], reverse=True)
            keep_n = max(1, int(cfg.get("toothbrush_compact_max_components", 3)))
            total_area = 0.0
            for score, ar, comp in comps[:keep_n]:
                if total_area + ar > float(cfg.get("toothbrush_compact_max_total_area", 0.14)):
                    continue
                compact[comp] = np.maximum(compact[comp], evidence[comp])
                total_area += ar
            dil = max(1, int(round(min_dim * float(cfg.get("toothbrush_compact_dilate_ratio", 0.006)))))
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1))
            cm = cv2.dilate((compact > 0).astype(np.uint8), k_dil, iterations=1).astype(bool)
            compact = np.where(cm, np.maximum(compact, 0.72 * evidence), 0.0).astype(np.float32)
            compact = cv2.GaussianBlur(compact, (0, 0), max(0.45, min_dim * float(cfg.get("toothbrush_compact_smooth_ratio", 0.0035))))

    if float(np.max(compact)) > 1e-6:
        mix = float(cfg.get("toothbrush_compact_mix_weight", 0.66))
        focus_norm = np.clip(mix * compact + (1.0 - mix) * candidate, 0.0, 1.0)
    else:
        focus_norm = candidate
    focus_norm *= fg.astype(np.float32)

    p99 = max(float(np.percentile(base_map[fg], 99.0)), 1e-6)
    out = cv2.GaussianBlur(focus_norm * p99, (0, 0), max(0.55, min_dim * float(cfg.get("toothbrush_final_smooth_ratio", 0.0035)))).astype(np.float32)
    cand_out = cv2.GaussianBlur(candidate * p99, (0, 0), max(0.55, min_dim * float(cfg.get("toothbrush_candidate_smooth_ratio", 0.0035)))).astype(np.float32)
    local_out = cv2.GaussianBlur(local * p99, (0, 0), max(0.55, min_dim * float(cfg.get("toothbrush_candidate_smooth_ratio", 0.0035)))).astype(np.float32)

    metrics = {
        "toothbrush_focus_score": float(_top_mean(focus_norm, fg, ratio=float(cfg.get("toothbrush_score_top_ratio", 0.018)))),
        "toothbrush_local_focus_score": float(_top_mean(local, fg, ratio=float(cfg.get("toothbrush_score_top_ratio", 0.018)))),
        "toothbrush_patch_focus_score": float(_top_mean(candidate, fg, ratio=float(cfg.get("toothbrush_score_top_ratio", 0.018)))),
        "toothbrush_compact_area": float((compact > 1e-6).sum() / max(1, int(fg.sum()))),
        "toothbrush_focus_valid": 1.0,
    }
    return out, {
        "toothbrush_focus": out,
        "patchnn_focus_candidate": cand_out,
        "local_focus": local_out,
    }, metrics


def _focus_cfg(cfg: dict, key: str, default=None, prefix: str | None = None):
    """Read generic focus config with backward-compatible category prefixes.

    Preferred YAML now uses generic names such as `map_fusion_weight`,
    `compact_percentile`, `border_suppression`, etc.  Older category-specific
    names like `wood_compact_percentile` are still supported as fallbacks so
    existing configs continue to run.
    """
    if key in cfg:
        return cfg.get(key, default)
    if prefix:
        pk = f"{prefix}_{key}"
        if pk in cfg:
            return cfg.get(pk, default)
    tk = f"texture_{key}"
    if tk in cfg:
        return cfg.get(tk, default)
    return default


def _wood_texture_focus(
    base_map: np.ndarray,
    rgb: np.ndarray,
    mask: Optional[np.ndarray],
    cfg: dict,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Wood texture localization that preserves Patch-NN while suppressing grain bias.

    Wood is a full-frame texture class: object masks are not meaningful and raw
    Patch-NN often fires on normal vertical grain, borders, or illumination
    variation.  This branch is map-first.  It removes broad/stripe-like texture
    trends, keeps compact local Patch-NN residuals, and uses RGB texture residual
    only as support.  It does not train or learn parameters.
    """
    H, W = base_map.shape[:2]
    min_dim = min(H, W)
    img = np.asarray(rgb)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    # Full image texture class: ignore SAM/GDINO masks.  Lightly suppress borders,
    # where patch extraction/resize artifacts and dataset framing often create
    # false hot blobs.
    yy, xx = np.mgrid[0:H, 0:W]
    margin = max(1.0, min_dim * float(_focus_cfg(cfg, "border_margin_ratio", 0.045, "wood")))
    dist_border = np.minimum.reduce([xx, yy, W - 1 - xx, H - 1 - yy]).astype(np.float32)
    border_prior = np.clip(dist_border / margin, 0.0, 1.0).astype(np.float32)

    base_norm = _float01(base_map, None, 5, 99.4)
    local = _local_positive_residual(base_norm, None, sigma_ratio=float(_focus_cfg(cfg, "local_sigma_ratio", 0.035, "wood")))
    local = _float01(local, None, 5, 99.7)

    # Estimate and suppress line-like grain response.  Wood grain is often a long
    # low-frequency stripe.  Defects are more compact and should remain after
    # subtracting row/column trend maps.
    col_trend = cv2.GaussianBlur(base_norm, (1, max(3, int(round(H * float(_focus_cfg(cfg, "col_blur_ratio", 0.22, "wood")))) | 1)), 0)
    row_trend = cv2.GaussianBlur(base_norm, (max(3, int(round(W * float(_focus_cfg(cfg, "row_blur_ratio", 0.22, "wood")))) | 1), 1), 0)
    stripe_prior = _float01(np.maximum(col_trend, row_trend), None, 20, 99.0)

    # Image residual support: scratches, discoloration, dents, and stains usually
    # have local gradient/texture/color changes, but normal grain is discounted by
    # the Patch-NN local residual gate.
    detail, _core, texture = _image_detail_maps(img, None)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    L_low = cv2.GaussianBlur(L, (0, 0), max(2.0, min_dim * float(_focus_cfg(cfg, "color_sigma_ratio", 0.045, "wood"))))
    color_res = _float01(np.abs(L - L_low), None, 55, 99.7)

    support = np.clip(
        float(_focus_cfg(cfg, "local_weight", 0.58, "wood")) * local +
        float(_focus_cfg(cfg, "patch_weight", 0.24, "wood")) * base_norm +
        float(_focus_cfg(cfg, "texture_weight", 0.18, "wood")) * np.maximum(texture, color_res),
        0.0, 1.0,
    ).astype(np.float32)

    # Penalize long stripe-like trends and border heat, but keep a small raw floor
    # so large diffuse wood defects are not erased.
    stripe_supp = float(_focus_cfg(cfg, "stripe_suppression", 0.55, "wood"))
    border_supp = float(_focus_cfg(cfg, "border_suppression", 0.72, "wood"))
    focus = support * (1.0 - stripe_supp * stripe_prior)
    focus *= (float(_focus_cfg(cfg, "border_floor", 0.10, "wood")) + (1.0 - float(_focus_cfg(cfg, "border_floor", 0.10, "wood"))) * border_prior)
    focus = np.maximum(focus, float(_focus_cfg(cfg, "raw_floor", 0.18, "wood")) * base_norm * border_prior)

    # Compact residual branch for scratches/dents/stains.  It is mixed softly,
    # not used as a hard replacement, to preserve pixel AUROC on large regions.
    compact = np.zeros_like(focus, dtype=np.float32)
    comp_area = 0.0
    comp_score = 0.0
    vals = focus.reshape(-1)
    if vals.size >= 64 and float(np.max(vals)) > 1e-6:
        thr = float(np.percentile(vals, float(_focus_cfg(cfg, "compact_percentile", 94.0, "wood"))))
        bw = (focus >= thr) & (base_norm >= float(_focus_cfg(cfg, "compact_min_patch", 0.06, "wood")))
        # remove border-only components
        bw &= border_prior >= float(_focus_cfg(cfg, "compact_min_border_prior", 0.20, "wood"))
        close_r = max(1, int(round(min_dim * float(_focus_cfg(cfg, "compact_close_ratio", 0.004, "wood")))))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
        bw = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_CLOSE, k_close, iterations=1).astype(bool)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), 8)
        total = H * W
        min_a = max(4, int(total * float(_focus_cfg(cfg, "compact_min_area_ratio", 0.00018, "wood"))))
        max_a = max(min_a + 1, int(total * float(_focus_cfg(cfg, "compact_max_area_ratio", 0.055, "wood"))))
        comps = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_a or area > max_a:
                continue
            comp = labels == i
            c_score = (
                0.46 * float(np.mean(focus[comp])) +
                0.30 * float(np.mean(local[comp])) +
                0.16 * float(np.mean(base_norm[comp])) +
                0.08 * float(np.mean(np.maximum(texture, color_res)[comp]))
            )
            comps.append((c_score, area / float(total), comp))
        if comps:
            comps.sort(key=lambda t: t[0], reverse=True)
            keep_n = max(1, int(_focus_cfg(cfg, "compact_max_components", 4, "wood")))
            for score, ar, comp in comps[:keep_n]:
                comp_area += ar
                compact[comp] = np.maximum(compact[comp], focus[comp])
            dil = max(1, int(round(min_dim * float(_focus_cfg(cfg, "compact_dilate_ratio", 0.004, "wood")))))
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1))
            cm = cv2.dilate((compact > 0).astype(np.uint8), k_dil, iterations=1).astype(bool)
            compact = np.where(cm, np.maximum(compact, 0.60 * focus), 0.0).astype(np.float32)
            compact = cv2.GaussianBlur(compact, (0, 0), max(0.35, min_dim * float(_focus_cfg(cfg, "compact_smooth_ratio", 0.0035, "wood"))))
            comp_score = float(comps[0][0])

    mix = float(_focus_cfg(cfg, "compact_mix_weight", 0.32, "wood"))
    focus = np.clip((1.0 - mix) * focus + mix * np.maximum(focus, compact), 0.0, 1.0)
    focus = cv2.GaussianBlur(focus, (0, 0), max(0.45, min_dim * float(_focus_cfg(cfg, "final_smooth_ratio", 0.0045, "wood"))))

    p99 = max(float(np.percentile(base_map.reshape(-1), 99.0)), 1e-6)
    out = (focus * p99).astype(np.float32)
    local_out = (local * p99).astype(np.float32)
    compact_out = (compact * p99).astype(np.float32)
    diags = {
        # Generic names preferred for reusable texture-like categories.
        "texture_focus": out,
        "texture_local_focus": local_out,
        "texture_compact_focus": compact_out,
        # Backward-compatible wood aliases for existing visualization scripts.
        "wood_focus": out,
        "wood_local_focus": local_out,
        "wood_compact_focus": compact_out,
    }
    score_ratio = float(_focus_cfg(cfg, "score_top_ratio", 0.018, "wood"))
    focus_score = float(_top_mean(focus, None, ratio=score_ratio))
    local_score = float(_top_mean(local, None, ratio=score_ratio))
    texture_score = float(_top_mean(np.maximum(texture, color_res), None, ratio=score_ratio))
    metrics = {
        # Generic names preferred.
        "texture_focus_score": focus_score,
        "texture_local_focus_score": local_score,
        "texture_compact_score": float(comp_score),
        "texture_compact_area": float(comp_area),
        "texture_score": texture_score,
        "texture_focus_valid": 1.0,
        # Backward-compatible wood aliases.
        "wood_focus_score": focus_score,
        "wood_local_focus_score": local_score,
        "wood_compact_score": float(comp_score),
        "wood_compact_area": float(comp_area),
        "wood_texture_score": texture_score,
        "wood_focus_valid": 1.0,
    }
    return out.astype(np.float32), diags, metrics

def refine_patchnn_localization(
    patch_map: np.ndarray,
    rgb: np.ndarray,
    masks: Sequence[np.ndarray] | None,
    category: Optional[str],
    cfg: Optional[dict] = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    """Patch-NN-only pixel-map refinement.

    Returns (refined_map, diagnostic_maps, diagnostic_scores).  This function
    never updates final_score itself; callers may optionally use the diagnostic
    scores for conservative, explicitly configured fusion.
    """
    cfg = dict(cfg or {})
    x = np.asarray(patch_map, np.float32)
    H, W = x.shape[:2]
    img = np.asarray(rgb)
    if img.shape[:2] != (H, W):
        img = cv2.resize(img.astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
    mask = _union_mask(masks, (H, W))
    metrics: dict[str, float] = {}

    enabled = bool(cfg.get("enabled", True))
    if not enabled:
        return x.astype(np.float32), {}, metrics

    _annulus_categories = cfg.get("cable_annulus_categories", ["cable"])
    try:
        _annulus_categories = {str(c).lower() for c in _annulus_categories}
    except Exception:
        _annulus_categories = {"cable"}
    if str(category).lower() in _annulus_categories and bool(cfg.get("cable_annulus_enabled", True)):
        out, ann, metrics = _cable_annulus_focus(x, img, mask, cfg)
        diags: dict[str, np.ndarray] = {}
        if ann is not None:
            diags["annulus_focus"] = ann
        return out.astype(np.float32), diags, metrics

    cat_l = str(category).lower()

    _transistor_focus_categories = {str(c).lower() for c in cfg.get("transistor_focus_categories", [])}
    if cat_l in _transistor_focus_categories and bool(cfg.get("transistor_focus_enabled", True)):
        return _transistor_lead_body_focus(x, img, mask, cfg)

    _toothbrush_focus_categories = {str(c).lower() for c in cfg.get("toothbrush_focus_categories", [])}
    if cat_l in _toothbrush_focus_categories and bool(cfg.get("toothbrush_focus_enabled", True)):
        return _toothbrush_bristle_focus(x, img, mask, cfg)

    _screw_focus_categories = {str(c).lower() for c in cfg.get("screw_focus_categories", [])}
    if cat_l in _screw_focus_categories and bool(cfg.get("screw_focus_enabled", True)):
        return _screw_thread_tip_focus(x, img, mask, cfg)

    _capsule_surface_categories = {str(c).lower() for c in cfg.get("capsule_surface_categories", [])}
    if cat_l in _capsule_surface_categories and bool(cfg.get("capsule_surface_enabled", True)):
        return _capsule_surface_focus(x, img, mask, cfg)

    _texture_focus_categories = {str(c).lower() for c in cfg.get("texture_focus_categories", [])}
    _wood_focus_categories = {str(c).lower() for c in cfg.get("wood_focus_categories", [])}
    if (cat_l in _texture_focus_categories and bool(cfg.get("texture_focus_enabled", True))) or (cat_l in _wood_focus_categories and bool(cfg.get("wood_focus_enabled", True))):
        return _wood_texture_focus(x, img, None, cfg)

    base_norm = _float01(x, mask, 5, 99.3)

    # For capsule/pill-like compact objects, boundary and pose variations can
    # dominate the raw patch-NN map while the true defect is usually on the
    # object surface/interior.  Use an eroded foreground for the local residual
    # and lightly suppress the boundary in the focus map.  This is map-only;
    # image score remains controlled by main.py.
    _interior_categories = {str(c).lower() for c in cfg.get("interior_focus_categories", [])}
    focus_mask = mask
    boundary = None
    if mask is not None and cat_l in _interior_categories:
        erode_r = max(1, int(round(min(H, W) * float(cfg.get("interior_erode_ratio", 0.014)))))
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
        eroded = cv2.erode(mask.astype(np.uint8), k_erode, iterations=1).astype(bool)
        if eroded.sum() >= max(32, int(mask.sum() * 0.35)):
            focus_mask = eroded
            boundary = mask & (~eroded)

    local = _local_positive_residual(base_norm, focus_mask, sigma_ratio=float(cfg.get("local_sigma_ratio", 0.045)))
    local = _float01(local, focus_mask, 5, 99.5)
    raw_blend = float(cfg.get("raw_blend", 0.35))
    focused = raw_blend * base_norm + (1.0 - raw_blend) * np.maximum(local, 0.55 * base_norm)
    if boundary is not None:
        focused[boundary] *= float(cfg.get("boundary_suppression", 0.45))
    if mask is not None:
        focused = np.where(mask, focused, 0.03 * focused)
    vals_orig = x[mask] if mask is not None and np.any(mask) else x.reshape(-1)
    p99 = max(float(np.percentile(vals_orig, 99.0)), 1e-6)
    out = cv2.GaussianBlur(focused * p99, (0, 0), max(0.8, min(H, W) * 0.006))
    # Generic diagnostics: local contrast strength and agreement with raw
    # structural evidence.  main.py may use these to decide whether a small
    # map-only fusion is safe.
    metrics["focus_confidence"] = float(_top_mean(local, focus_mask, ratio=float(cfg.get("focus_top_ratio", 0.02))))
    _base_tail = max(_top_mean(base_norm, mask, ratio=0.02), 1e-6)
    _local_tail = _top_mean(base_norm, focus_mask, ratio=0.02)
    metrics["focus_agreement"] = float(np.clip(_local_tail / _base_tail, 0.0, 1.5) / 1.5)
    metrics["focus_valid"] = 1.0 if metrics["focus_confidence"] >= float(cfg.get("min_focus_confidence", 0.48)) else 0.0
    return out.astype(np.float32), {"local_focus": out.astype(np.float32)}, metrics
