"""
Shared results table utility for all SceneVAD evaluation scripts.
Provides consistent log format:
    | objects              | auroc_sp |   ap | auroc_px |     f1 |
    |----------------------|----------|----------|--------|
    | category_name        |     XX.X |     XX.X |   XX.X |
    | mean                 |     XX.X |     XX.X |   XX.X |
"""
from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def build_table(rows: List[List], headers: List[str] = None) -> str:
    """
    Render a plain-text pipe table.
    rows    : list of [name, auroc_sp_str, auroc_px_str, f1_str]
    headers : column headers (default: objects | auroc_sp | auroc_px | f1)
    """
    if headers is None:
        headers = ["objects", "auroc_sp", "ap", "auroc_px", "aupro", "f1"]
    col_w = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_w[i] = max(col_w[i], len(str(cell)))

    def fmt_row(cells):
        return "| " + " | ".join(
            str(c).rjust(col_w[i]) for i, c in enumerate(cells)
        ) + " |"

    sep   = "|" + "|".join("-" * (w + 2) for w in col_w) + "|"
    lines = [fmt_row(headers), sep]
    for row in rows:
        lines.append(fmt_row(row))
    return "\n".join(lines)


def _fmt(v, na_str: str = "N/A") -> str:
    """Format a metric value: float → 'XX.X', nan or na_str → 'N/A'."""
    if v is None or v == na_str:
        return na_str
    try:
        import math
        if math.isnan(float(v)):
            return na_str
        return "%.1f" % float(v)
    except (TypeError, ValueError):
        return na_str


def log_and_save(
    dataset_name: str,
    save_path: str | Path,
    per_category: Dict[str, Dict],
    k_shot: int = 1,
    round_num: int = 0,
    extra_meta: Optional[Dict] = None,
) -> None:
    """
    Log the standard table and save results.json for any SceneVAD dataset.

    Parameters
    ----------
    dataset_name : display name used as folder name under save_path
    save_path    : root results directory
    per_category : {cat_name: {auroc_sp, auroc_px, f1, n_normal, n_anomaly}}
                   auroc_px may be "N/A" or float("nan") when unavailable.
    k_shot       : k used for reference selection
    round_num    : seed round
    extra_meta   : any extra keys to store in results.json
    """
    import math

    out_dir = Path(save_path) / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Build table rows ────────────────────────────────────────────────── #
    rows = []
    sp_vals, ap_vals, px_vals, f1_vals = [], [], [], []

    pro_vals: list = []
    for cat, m in per_category.items():
        sp  = m.get("auroc_sp", float("nan"))
        ap  = m.get("ap",       "N/A")
        px  = m.get("auroc_px", "N/A")
        pro = m.get("aupro",    "N/A")
        f1  = m.get("f1",      float("nan"))
        rows.append([cat, _fmt(sp), _fmt(ap), _fmt(px), _fmt(pro), _fmt(f1)])
        if not (isinstance(sp, float) and math.isnan(sp)):
            sp_vals.append(float(sp))
        if isinstance(ap, float) and not math.isnan(ap):
            ap_vals.append(float(ap))
        elif isinstance(ap, str) and ap not in ("N/A", ""):
            try: ap_vals.append(float(ap))
            except ValueError: pass
        if isinstance(px, float) and not math.isnan(px):
            px_vals.append(float(px))
        elif isinstance(px, str) and px not in ("N/A", ""):
            try: px_vals.append(float(px))
            except ValueError: pass
        if isinstance(pro, float) and not math.isnan(pro):
            pro_vals.append(float(pro))
        elif isinstance(pro, str) and pro not in ("N/A", ""):
            try: pro_vals.append(float(pro))
            except ValueError: pass
        if not (isinstance(f1, float) and math.isnan(f1)):
            f1_vals.append(float(f1))

    mean_sp  = float(sum(sp_vals)  / len(sp_vals))  if sp_vals  else float("nan")
    mean_ap  = float(sum(ap_vals)  / len(ap_vals))  if ap_vals  else float("nan")
    mean_px  = float(sum(px_vals)  / len(px_vals))  if px_vals  else float("nan")
    mean_pro = float(sum(pro_vals) / len(pro_vals)) if pro_vals else float("nan")
    mean_f1  = float(sum(f1_vals)  / len(f1_vals))  if f1_vals  else float("nan")

    rows.append(["mean", _fmt(mean_sp), _fmt(mean_ap), _fmt(mean_px), _fmt(mean_pro), _fmt(mean_f1)])
    table = build_table(rows)

    # ── Log table ────────────────────────────────────────────────────────── #
    log = logging.getLogger("scenevad")
    log.info("\n-- %s k=%d \n%s", dataset_name, k_shot, table)

    # ── Save results.json ────────────────────────────────────────────────── #
    result_data = {
        "dataset":    dataset_name,
        "k_shot":     k_shot,
        "round":      round_num,
        "mean": {
            "auroc_sp": round(mean_sp, 2)  if not math.isnan(mean_sp)  else "N/A",
            "ap":       round(mean_ap, 2)  if not math.isnan(mean_ap)  else "N/A",
            "auroc_px": round(mean_px, 2)  if not math.isnan(mean_px)  else "N/A",
            "aupro":    round(mean_pro, 2) if not math.isnan(mean_pro) else "N/A",
            "f1":       round(mean_f1, 2)  if not math.isnan(mean_f1)  else "N/A",
        },
        "per_category": {
            cat: {
                "auroc_sp": m.get("auroc_sp"),
                "ap":       m.get("ap", "N/A"),
                "auroc_px": m.get("auroc_px", "N/A"),
                "f1":       m.get("f1"),
                "n_normal": m.get("n_normal", 0),
                "n_anomaly":m.get("n_anomaly", 0),
            }
            for cat, m in per_category.items()
        },
        "_meta": extra_meta or {},
    }
    result_file = out_dir / "results.json"
    with open(result_file, "w") as f:
        json.dump(result_data, f, indent=2)
    log.info("Results saved -> %s", result_file)
    log.info("Log    saved -> %s", out_dir / "log.txt")
