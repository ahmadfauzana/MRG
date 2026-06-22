"""
Intermediate-result logging and visualization for SceneVAD.
=========================================================
Surfaces only the scalar scores and maps that actually participate in the
final anomaly decision. Inert diagnostics are intentionally omitted so logs stay
focused on the contributors that move final_score.

  * scalar contributors such as patch_nn, map_score/map_gate, structural,
    optional logical, and final are written to the log and persisted as JSONL;
  * compact map panels render only active maps such as structural, micro, and
    final next to the input image and ground truth;
  * a per-category summary aggregates the retained contributors over normal vs.
    anomalous images.

Everything is saved under the *existing* results directory structure:

    <output_dir>/<dataset>/k<k>/intermediate/<category>/
        scores.jsonl              one JSON object per query image
        scores.txt                human-readable per-image score lines
        0001_signals.png          map panel (input | GT | every map)
        0002_signals.png
        ...
        summary.json              per-signal normal/anomaly aggregates

cv2-only for image output (no matplotlib hard dependency), mirroring
modules/util/map_viz.py.  All functions fail soft: a logging/visualization
error never interrupts evaluation.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except Exception:                                   # pragma: no cover
    _HAS_CV2 = False

# Always route to the "scenevad" logger so lines land in log.txt (test.py
# attaches a FileHandler to it) as well as the console.
_LOG = logging.getLogger("scenevad")

# Preferred display order for the scalar signals.  Anything present in the
# result that is not listed here is appended afterwards in sorted order.
_SIGNAL_ORDER: List[str] = [
    "final", "structural", "patch_nn", "map_gate",
    "score_raw_before_calibration", "score_calibrated",
    "screw_shape_lift", "screw_shape_missing_confidence",
    "screw_shape_missing_area", "screw_shape_missing_support",
    "screw_shape_missing_valid", "screw_map_reliable",
    "patch_focus_fusion_weight",
    "annulus_confidence", "annulus_score", "annulus_valid",
    "annulus_base_support", "annulus_local_support",
    "annulus_texture", "annulus_agreement", "annulus_area_ratio",
    "map_score", "map_weight", "logical", "logic_raw", "capm",
]

# Order in which intermediate maps are rendered in the panel.
_MAP_ORDER: List[str] = [
    "structural", "final",
    "screw_shape_missing", "screw_expected_shape", "screw_focus", "screw_evidence",
    "local_focus", "capsule_surface_focus", "capsule_compact_focus",
    "capsule_surface_evidence", "capsule_text_focus",
    "annulus_focus", "patchnn_focus_candidate", "micro",
]


# --------------------------------------------------------------------------- #
#  Scalar-score helpers
# --------------------------------------------------------------------------- #
def _ordered_signals(signals: Dict[str, float]) -> List[str]:
    """Return signal keys in display order (known keys first, then the rest)."""
    known = [k for k in _SIGNAL_ORDER if k in signals]
    extra = sorted(k for k in signals if k not in _SIGNAL_ORDER)
    return known + extra


def format_score_line(category: str, idx: int, label: int,
                      atype: Optional[str], signals: Dict[str, float]) -> str:
    """Compact one-line, fixed-key breakdown of every scalar signal."""
    lbl = "ANOM" if label else "norm"
    head = f"  [{category} #{idx:04d}] {lbl}"
    if atype:
        head += f"/{atype[:4]}"
    parts = []
    for k in _ordered_signals(signals):
        try:
            parts.append(f"{k}={float(signals[k]):.3f}")
        except (TypeError, ValueError):
            parts.append(f"{k}=NA")
    return head + " | " + " ".join(parts)


def append_jsonl(path: Path, record: Dict) -> None:
    """Append one JSON object as a line to ``path`` (created if absent)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, sort_keys=False) + "\n")


def append_text_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(line + "\n")


# --------------------------------------------------------------------------- #
#  Map-panel rendering  (cv2)
# --------------------------------------------------------------------------- #
def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    q = np.asarray(img)
    if q.dtype != np.uint8:
        q = np.clip(q, 0, 255).astype(np.uint8)
    if q.ndim == 2:
        q = np.stack([q] * 3, axis=-1)
    return q


def _normalize_for_display(m: np.ndarray, score: Optional[float] = None) -> np.ndarray:
    """Percentile display scaling without per-image min-max stretching.

    This prevents normal images with tiny random noise from being rendered as
    fully hot heatmaps. When a score is supplied, the display intensity is
    additionally gated by the image-level anomaly score.
    """
    x = np.asarray(m, np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0.0)
    # Remove broad baseline before display scaling.  This is not per-image
    # min-max normalization; it is robust tail visualization. It prevents a
    # nearly uniform map from appearing yellow/hot everywhere.
    base = float(np.nanpercentile(x, 75.0))
    p995 = float(np.nanpercentile(x, 99.5))
    denom = p995 - base
    if denom <= 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    norm = np.clip((x - base) / (denom + 1e-8), 0.0, 1.0)
    if score is not None:
        gate = 1.0 / (1.0 + np.exp(-(float(score) - 0.50) / 0.08))
        norm *= 0.05 + 0.95 * gate
    return norm.astype(np.float32)


def _heat_overlay(query_rgb: np.ndarray, m: Optional[np.ndarray],
                  alpha: float = 0.5, score: Optional[float] = None) -> np.ndarray:
    """Score-aware JET heat overlay of map ``m`` on the query image."""
    H, W = query_rgb.shape[:2]
    if m is None:
        # Solid grey tile signals "map not produced on this path".
        return np.full((H, W, 3), 110, np.uint8)
    m = np.asarray(m, np.float32)
    if m.ndim != 2:
        m = m.reshape(m.shape[0], -1) if m.ndim > 2 else m[None, :]
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_CUBIC)
    norm = _normalize_for_display(m, score=score)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (alpha * heat + (1.0 - alpha) * query_rgb).astype(np.uint8)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_signal_panel(query_rgb: np.ndarray,
                      maps: Dict[str, Optional[np.ndarray]],
                      gt_mask: Optional[np.ndarray],
                      out_path: Path,
                      score: Optional[float] = None,
                      signals: Optional[Dict[str, float]] = None,
                      ncols: int = 4) -> bool:
    """
    Render input + GT + every intermediate map into a single grid PNG.

    Cells: [input] [ground truth] plus the active maps supplied by detect().
    Inactive maps are omitted instead of shown as grey placeholders.
    """
    if not _HAS_CV2:
        _LOG.warning("cv2 unavailable; cannot save intermediate map panel.")
        return False
    try:
        q = _to_uint8_rgb(query_rgb)
        H, W = q.shape[:2]

        cells: List[np.ndarray] = [_label(q, "input")]

        # Ground-truth mask cell (white where anomalous).
        if gt_mask is not None:
            gm = np.asarray(gt_mask)
            if gm.ndim > 2:
                gm = gm[..., 0]
            if gm.shape[:2] != (H, W):
                gm = cv2.resize(gm.astype(np.uint8), (W, H),
                                interpolation=cv2.INTER_NEAREST)
            gm_rgb = np.stack([(gm > 0).astype(np.uint8) * 255] * 3, axis=-1)
            cells.append(_label(gm_rgb, "gt_mask"))
        else:
            cells.append(_label(np.full((H, W, 3), 40, np.uint8), "gt_mask (n/a)"))

        # One cell per intermediate map.
        ordered_map_keys = [k for k in _MAP_ORDER if k in maps] + \
                           [k for k in maps if k not in _MAP_ORDER]
        for name in ordered_map_keys:
            ov = _heat_overlay(q, maps.get(name), score=score)
            cap = name
            if name == "final" and score is not None:
                cap = f"final  s={score:.3f}"
            elif signals is not None and name in signals:
                try:
                    cap = f"{name}  {float(signals[name]):.3f}"
                except (TypeError, ValueError):
                    pass
            cells.append(_label(ov, cap))

        # Pad to a full grid and tile.
        ncols = max(1, int(ncols))
        nrows = math.ceil(len(cells) / ncols)
        blank = np.full((H, W, 3), 255, np.uint8)
        while len(cells) < nrows * ncols:
            cells.append(blank)

        gap = 4
        row_imgs = []
        for r in range(nrows):
            row = cells[r * ncols:(r + 1) * ncols]
            stripe = []
            for c, cell in enumerate(row):
                stripe_cell = cell if c == 0 else np.concatenate(
                    [np.full((H, gap, 3), 255, np.uint8), cell], axis=1)
                stripe.append(stripe_cell)
            row_imgs.append(np.concatenate(stripe, axis=1))
        full_w = max(r.shape[1] for r in row_imgs)
        row_imgs = [
            np.concatenate([r, np.full((H, full_w - r.shape[1], 3), 255, np.uint8)],
                           axis=1) if r.shape[1] < full_w else r
            for r in row_imgs
        ]
        grid_rows = []
        for i, r in enumerate(row_imgs):
            grid_rows.append(r if i == 0 else
                             np.concatenate([np.full((gap, full_w, 3), 255, np.uint8), r],
                                            axis=0))
        grid = np.concatenate(grid_rows, axis=0)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), grid[:, :, ::-1])   # RGB -> BGR
        return True
    except Exception as exc:                            # pragma: no cover
        _LOG.warning("save_signal_panel failed: %s", exc)
        return False


# --------------------------------------------------------------------------- #
#  Top-level per-image entry point
# --------------------------------------------------------------------------- #
def log_and_record_intermediate(out_dir: Path,
                                idx: int,
                                label: int,
                                atype: Optional[str],
                                result: Dict,
                                query_rgb: np.ndarray,
                                gt_mask: Optional[np.ndarray],
                                records: List[Dict],
                                category: str,
                                save_panel: bool = True,
                                console_writer=None) -> None:
    """
    For one query image:
      1. read result['signals'] / result['maps'] (added in main.detect()),
      2. log the full scalar breakdown (console + log.txt),
      3. append the breakdown to scores.jsonl and scores.txt,
      4. accumulate the record (for the category summary),
      5. save the intermediate-map panel PNG.

    Fails soft: any error is logged and swallowed so evaluation continues.
    Re-raises only OSError (disk failure) so the caller can disable saving.
    """
    signals: Dict[str, float] = dict(result.get("signals") or {})
    maps: Dict[str, Optional[np.ndarray]] = dict(result.get("maps") or {})
    final_score = float(result.get("anomaly_score", signals.get("final", 0.0)))

    # ── Record + persist scalar scores ─────────────────────────────────── #
    record = {
        "idx":     idx,
        "label":   int(label),
        "atype":   atype,
        "score":   round(final_score, 6),
        "signals": {k: round(float(v), 6) for k, v in signals.items()
                    if _is_num(v)},
    }
    records.append(record)

    line = format_score_line(category, idx, label, atype, signals)
    _LOG.info(line)
    if console_writer is not None:
        try:
            console_writer(line)
        except Exception:
            pass

    out_dir = Path(out_dir)
    append_jsonl(out_dir / "scores.jsonl", record)     # may raise OSError
    append_text_line(out_dir / "scores.txt", line)     # may raise OSError

    # ── Save the intermediate-map panel ────────────────────────────────── #
    if save_panel:
        save_signal_panel(
            query_rgb, maps, gt_mask,
            out_path=out_dir / f"{idx:04d}_signals.png",
            score=final_score,
            signals=signals,
        )


def _is_num(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- #
#  Per-category summary
# --------------------------------------------------------------------------- #
def write_category_summary(out_dir: Path, category: str,
                           records: List[Dict]) -> Optional[Dict]:
    """
    Aggregate each scalar signal over normal vs. anomalous images and write
    summary.json.  Reports mean/min/max per group and the normal→anomaly
    separation (mean_anom − mean_normal), the single most useful quantity for
    judging whether a signal contributes.
    """
    if not records:
        return None
    try:
        keys = sorted({k for r in records for k in r.get("signals", {})})
        norm = [r for r in records if r["label"] == 0]
        anom = [r for r in records if r["label"] == 1]

        def _stats(group, key):
            vals = [r["signals"][key] for r in group
                    if key in r.get("signals", {})]
            if not vals:
                return {"mean": None, "min": None, "max": None, "n": 0}
            return {
                "mean": round(float(np.mean(vals)), 6),
                "min":  round(float(np.min(vals)), 6),
                "max":  round(float(np.max(vals)), 6),
                "n":    len(vals),
            }

        per_signal = {}
        for k in keys:
            sn = _stats(norm, k)
            sa = _stats(anom, k)
            sep = (round(sa["mean"] - sn["mean"], 6)
                   if sn["mean"] is not None and sa["mean"] is not None else None)
            per_signal[k] = {"normal": sn, "anomaly": sa, "separation": sep}

        # Label-aware signal audit for evaluation only.  This does not affect
        # inference.  It identifies which intermediate scores are genuinely useful
        # for image-level ranking and which ones should remain diagnostics only.
        signal_audit = {}
        try:
            y = np.asarray([int(r["label"]) for r in records], dtype=np.int32)
            if len(np.unique(y)) == 2:
                try:
                    from sklearn.metrics import roc_auc_score, average_precision_score
                except Exception:  # lightweight fallback: leave audit without AUROC/AP
                    roc_auc_score = average_precision_score = None
                for k in keys:
                    vals = np.asarray([float(r.get("signals", {}).get(k, 0.0) or 0.0)
                                       for r in records], dtype=np.float64)
                    if len(np.unique(vals)) < 2:
                        continue
                    sep = per_signal.get(k, {}).get("separation", None)
                    rec = {
                        "separation": sep,
                        "enabled_for_score_suggestion": bool(sep is not None and sep > 0),
                    }
                    if roc_auc_score is not None:
                        try:
                            rec["auroc"] = round(float(roc_auc_score(y, vals)), 6)
                            rec["ap"] = round(float(average_precision_score(y, vals)), 6)
                        except Exception:
                            pass
                    # Conservative recommendation: only scores with positive
                    # separation and AUROC above 0.60 are candidates; negative
                    # or near-random scores should never lift final_score.
                    au = rec.get("auroc", None)
                    rec["recommendation"] = (
                        "candidate_score_signal" if (sep is not None and sep > 0 and (au is None or au >= 0.60))
                        else "diagnostic_only_or_disable"
                    )
                    signal_audit[k] = rec
        except Exception as _audit_exc:
            signal_audit = {"error": str(_audit_exc)}

        summary = {
            "category":  category,
            "n_images":  len(records),
            "n_normal":  len(norm),
            "n_anomaly": len(anom),
            "per_signal": per_signal,
            "signal_audit": signal_audit,
        }
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(out_dir / "signal_audit.json", "w") as f:
            json.dump(signal_audit, f, indent=2)

        # Log a short, ranked separation table so the most discriminative
        # signals are visible at a glance in the run log.
        ranked = sorted(
            ((k, v["separation"]) for k, v in per_signal.items()
             if v["separation"] is not None),
            key=lambda kv: kv[1], reverse=True,
        )
        if ranked:
            tbl = "  ".join(f"{k}={s:+.3f}" for k, s in ranked[:8])
            _LOG.info("  intermediate-summary[%s] sep(anom-norm) top: %s",
                      category, tbl)
        if isinstance(signal_audit, dict) and signal_audit:
            ranked_auc = sorted(
                ((k, v.get("auroc")) for k, v in signal_audit.items()
                 if isinstance(v, dict) and v.get("auroc") is not None),
                key=lambda kv: kv[1], reverse=True,
            )
            if ranked_auc:
                tbl = "  ".join(f"{k}={a:.3f}" for k, a in ranked_auc[:8])
                _LOG.info("  signal-audit[%s] auroc top: %s", category, tbl)
        return summary
    except Exception as exc:                            # pragma: no cover
        _LOG.warning("write_category_summary failed for %s: %s", category, exc)
        return None
