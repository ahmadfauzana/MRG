"""
modules/fusion/fusion_policy.py
───────────────────────────────
Per-category fusion of the universal signals (MRG / foreground)
with the base structural score.

WHY THIS EXISTS
───────────────
The base pipeline fuses ~10 signals with a chain of max(). Because raw patch-NN
(weight 1.0) and CAPM already dominate, the universal signals enter a max() they
almost never win, so MRG/foreground were effectively inert: turning
them on or off, or routing them, produced byte-identical scores. A max() over
many signals is also a false-positive amplifier (any single spurious spike on a
normal image raises its score).

This module replaces the universal max() with a per-category policy that:
  1. GATES which universal signals are allowed to influence each category
     (active / inactive), so signals that only add noise on a category are
     excluded rather than maxed in; and
  2. lets the ACTIVE signals genuinely INFLUENCE the fused score through a
     gated soft-OR, instead of only being able to win a max().

It also returns an instrumentation breakdown (per-signal contribution + winner)
so you can see exactly what moved each score.

SAFETY
──────
`mode='legacy_max'` reproduces the previous behavior bit-for-bit (max over the
weighted universal signals). The influencing behavior is `mode='gated_softor'`,
opt-in via configs/model_config.yaml -> fusion.mode. Nothing changes until you
flip it, and it can never push a score outside [0, 1].
"""

from __future__ import annotations
from typing import Dict, Set, Tuple, Optional
import logging

logger = logging.getLogger("scenevad")

# ── Which universal signals may INFLUENCE the fused score, per category ──── #
# Empty / missing  => no universal influence for that category (stays at base).
# Rationale mirrors the regime structure: MRG for logical/multi-component,
# FFT for periodic textures, foreground for metallic/cluttered-background.
_UNIVERSAL_ACTIVE: Dict[str, Set[str]] = {
    # logical / multi-component (missing / extra / misplaced content) -> MRG
    "transistor": {"mrg"},
    "breakfast_box": {"mrg"}, "juice_bottle": {"mrg"}, "pushpins": {"mrg"},
    "screw_bag": {"mrg"}, "splicing_connectors": {"mrg"},
    "pcb1": {"mrg"}, "pcb2": {"mrg"}, "pcb3": {"mrg"}, "pcb4": {"mrg"},
    "capsules": {"mrg"},
    # metallic / cluttered background -> foreground
    "bracket_black": {"fg"}, "bracket_brown": {"fg"}, "bracket_white": {"fg"},
    "connector": {"fg"}, "metal_plate": {"fg"}, "tubes": {"fg"}, "screw": {"fg"},
}

_DEFAULT_BASELINES = {"mrg": 0.30, "fg": 0.30}
_DEFAULT_LEGACY_W  = {"mrg": 0.90, "fg": 0.92}
_SIGNALS = ("mrg", "fg")


def active_signals(category: str) -> Set[str]:
    """Universal signals allowed to influence the given category."""
    return set(_UNIVERSAL_ACTIVE.get((category or "").strip().lower(), set()))


def fuse(base_score: float,
         universal: Dict[str, float],
         category: str,
         mode: str = "legacy_max",
         alpha: float = 0.5,
         legacy_weights: Optional[Dict[str, float]] = None,
         baselines: Optional[Dict[str, float]] = None) -> Tuple[float, dict]:
    """
    Combine the base structural score with the universal signals.

    Parameters
    ----------
    base_score : max() over the core signals (NN / CAPM / CLIP / Mahalanobis / ...)
    universal  : {'mrg':v, 'fft':v, 'fg':v}, each calibrated to ~[0,1]
    category   : category name (controls the active set)
    mode       : 'legacy_max' (reproduce old behavior) or 'gated_softor' (influence)
    alpha      : max fraction of the remaining headroom a single active signal can add
    legacy_weights / baselines : optional overrides

    Returns
    -------
    (final_score, info) where info = {winner, breakdown, active, mode}
    """
    lw  = {**_DEFAULT_LEGACY_W, **(legacy_weights or {})}
    bl  = {**_DEFAULT_BASELINES, **(baselines or {})}
    act = active_signals(category)
    base = float(base_score)
    breakdown: Dict[str, float] = {"base": round(base, 4)}

    if mode == "legacy_max":
        contribs = {k: lw.get(k, 0.9) * float(universal.get(k, 0.0)) for k in _SIGNALS}
        cand = max(contribs.values(), default=0.0)
        final = max(base, cand)
        for k, v in contribs.items():
            breakdown[k] = round(v, 4)
        winner = "base" if final <= base else max(contribs, key=contribs.get)
        return float(final), {"winner": winner, "breakdown": breakdown,
                              "active": sorted(act), "mode": mode}

    if mode == "gated_softor":
        # Only ACTIVE signals influence. Each adds toward 1.0 proportional to the
        # remaining headroom (1 - current), but only for evidence ABOVE its
        # baseline (a hinge), so a normal image (signal ~ baseline) is left
        # essentially unchanged while a confident anomaly signal lifts the score.
        final = base
        for k in _SIGNALS:
            if k not in act:
                breakdown[k] = 0.0
                continue
            s = float(universal.get(k, 0.0))
            b = bl.get(k, 0.30)
            # normalized hinge in [0, alpha]
            inc  = alpha * max(0.0, s - b) / max(1e-6, 1.0 - b)
            gain = (1.0 - final) * inc           # soft-OR toward 1.0
            final += gain
            breakdown[k] = round(gain, 4)
        final = min(1.0, max(0.0, final))
        winner = max(breakdown, key=breakdown.get)
        return float(final), {"winner": winner, "breakdown": breakdown,
                              "active": sorted(act), "mode": mode}

    # Unknown mode: safe fallback to the base score (no influence).
    logger.warning("fusion_policy: unknown mode '%s'; falling back to base.", mode)
    return base, {"winner": "base", "breakdown": breakdown,
                  "active": sorted(act), "mode": "fallback"}
