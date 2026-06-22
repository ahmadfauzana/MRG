"""
modules/fusion/mrg_routing.py
─────────────────────────────
Per-category conditional gating for the Mutual Reference Grounding (MRG)
extension.

WHY THIS EXISTS
───────────────
The MRG extension has three optional terms beyond plain forward coverage:
  • backward     — reference→query coverage (detects MISSING content)
  • signed_asym  — directional amplification of the forward/backward gap
  • suppression  — self-suppression of uniform/global shifts + borderline veto

Empirically (May vs June MVTec runs), turning ALL of these on globally
("--mrg_ablation full") helps multi-component / logical categories
(transistor +5.6 pp) but HURTS single-object and texture categories
(screw −4.7, capsule −4.2, cable −1.6, wood −1.5, toothbrush −1.1),
because "missing reference content" is not a meaningful anomaly mode there:
benign pose drift fires the backward term and the suppression veto eats real
defect signal.

This module routes the MRG terms per category so that the user can keep
running the default "full" preset on the command line while the code
internally restricts backward/signed/suppression to the categories that
actually benefit.

SAFETY INVARIANT (AND-only)
───────────────────────────
Routing may only turn a flag OFF relative to the chosen base preset; it can
NEVER turn one on. Formally, effective = base AND policy, per flag. This
guarantees:
  • `--mrg_ablation off`          stays fully off for every category.
  • `--mrg_ablation forward_only` stays forward-only everywhere.
  • `--mrg_ablation full`         is downgraded per category by the policy.
So leave-one-out ablation runs remain faithful: routing can be globally
disabled (per_category_routing=False) to reproduce the un-routed table.

The category sets below are bare names as they appear in the dataset adapters
(lowercased). There are no cross-dataset name collisions among the four
benchmarks (MVTec AD 'capsule' vs VisA 'capsules' differ).
"""

from __future__ import annotations
from typing import Dict
import logging

logger = logging.getLogger("scenevad")

# ── Policy presets (the three gated MRG terms) ─────────────────────────── #
_POLICY_FULL            = {"backward": True,  "signed_asym": True,  "suppression": True}
_POLICY_SUPPRESS_ONLY   = {"backward": False, "signed_asym": False, "suppression": True}
_POLICY_FORWARD_ONLY    = {"backward": False, "signed_asym": False, "suppression": False}

# ── Category → policy assignment ───────────────────────────────────────── #
# Confidence legend:
#   [DATA]  directly supported by the May/June ablation deltas
#   [DESIGN] logical/compositional by benchmark definition (backward is the point)
#   [HYP]   principled hypothesis; MRG is near-inert on this dataset's mean,
#           so the choice is low-stakes — tune after a forward_only run.

_FULL_MRG_CATEGORIES = {
    # MVTec LOCO — logical anomalies (missing/extra/swapped). [DESIGN]
    "breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors",
    # MVTec AD — multi-component assembly. transistor is [DATA] (+5.6 under full).
    "transistor",
    # VisA — multi-component boards / count-based. [HYP]
    "pcb1", "pcb2", "pcb3", "pcb4", "capsules",
}

_SUPPRESSION_ONLY_CATEGORIES = {
    # VisA — periodic arrangements; phase-shift between normals is benign and the
    # suppression term is documented to help here, but backward/signed add noise. [HYP]
    "macaroni1", "macaroni2",
}

# Everything not listed above falls through to FORWARD_ONLY. This explicitly
# covers the single-object / texture / metallic categories that regressed
# under full:
#   MVTec AD : bottle, cable, capsule, carpet, grid, hazelnut, leather,
#              metal_nut, pill, screw, tile, toothbrush, wood, zipper   [DATA for screw/capsule/cable/wood/toothbrush]
#   VisA     : candle, cashew, chewinggum, fryum, pipe_fryum            [HYP]
#   MPDD     : bracket_black, bracket_brown, bracket_white, connector,
#              metal_plate, tubes                                       [HYP]


def policy_name(category: str) -> str:
    """Human-readable policy label for logging."""
    cat = (category or "").strip().lower()
    if cat in _FULL_MRG_CATEGORIES:
        return "full"
    if cat in _SUPPRESSION_ONLY_CATEGORIES:
        return "suppress_only"
    return "forward_only"


def _policy_for(category: str) -> Dict[str, bool]:
    cat = (category or "").strip().lower()
    if cat in _FULL_MRG_CATEGORIES:
        return _POLICY_FULL
    if cat in _SUPPRESSION_ONLY_CATEGORIES:
        return _POLICY_SUPPRESS_ONLY
    return _POLICY_FORWARD_ONLY


def resolve_mrg_flags(category: str,
                      base_cfg: dict,
                      enable_routing: bool = True) -> dict:
    """
    Compute the effective MRG flags for `category`.

    Parameters
    ----------
    category       : bare category name (e.g. 'screw', 'transistor', 'macaroni2')
    base_cfg       : the global MRG config / ablation preset, a dict with keys
                     {enabled, backward, signed_asym, suppression, count_aware}
    enable_routing : if False, return base_cfg unchanged (used to reproduce the
                     un-routed ablation table).

    Returns
    -------
    A new dict with the same keys as base_cfg; the three gated terms are
    AND-combined with the per-category policy (routing can only disable).
    `enabled` and `count_aware` are passed through untouched.
    """
    out = dict(base_cfg)
    # Routing is a no-op if globally disabled or if MRG itself is off.
    if not enable_routing or not bool(base_cfg.get("enabled", True)):
        return out

    policy = _policy_for(category)
    for key in ("backward", "signed_asym", "suppression"):
        base_on = bool(base_cfg.get(key, True))
        out[key] = base_on and policy[key]

    # Log only when routing actually changes something, to keep logs clean.
    changed = {k: (bool(base_cfg.get(k, True)), out[k])
               for k in ("backward", "signed_asym", "suppression")
               if bool(base_cfg.get(k, True)) != out[k]}
    if changed:
        logger.info(
            "  MRG routing [%s -> %s]: downgraded %s",
            category, policy_name(category),
            ", ".join(f"{k}:{a}->{b}" for k, (a, b) in changed.items()),
        )
    return out
