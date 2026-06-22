"""
test.py — SceneVAD unified evaluation script
=============================================
All datasets evaluated through the same evaluate() pipeline.

Supported datasets  (--dataset):
  Standard   : mvtec | mvtec_loco | visa
  Medical    : brainmri | chestxray | his | liverct | oct17 | resc
  Industrial : mpdd

Usage:
  python test.py --dataset mvtec      --data_path ./data/mvtec
  python test.py --dataset visa       --data_path ./data/VisA
  python test.py --dataset mvtec_loco --data_path ./data/mvtec_loco
  python test.py --dataset brainmri   --data_path ./data/BrainMRI
  python test.py --dataset chestxray  --data_path ./data/ChestXray
  python test.py --dataset his        --data_path ./data/HIS
  python test.py --dataset liverct    --data_path ./data/LiverCT
  python test.py --dataset oct17      --data_path ./data/OCT17
  python test.py --dataset resc       --data_path ./data/RESC
  python test.py --dataset mpdd       --data_path ./data/MPDD
  python test.py --dataset mpdd       --data_path ./data/MPDD --class_name bracket_black
  python test.py --dataset mvtec      --data_path ./data/mvtec --save_maps --round 0
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Suppress PIL iCCP logger warnings (GRAY PNG profile on RGB image — cosmetic)
import logging as _log
_log.getLogger('PIL').setLevel(_log.ERROR)
_log.getLogger('PIL.PngImagePlugin').setLevel(_log.ERROR)

# ── Suppress known-harmless third-party warnings ──────────────────────────
import warnings, logging as _logging

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore",
    message=".*Number of distinct clusters.*found smaller than n_clusters.*")
try:
    from sklearn.exceptions import ConvergenceWarning as _CW
    warnings.filterwarnings("ignore", category=_CW)
except ImportError:
    pass

for _noisy in ("transformers.modeling_utils", "transformers.configuration_utils",
               "transformers.tokenization_utils_base",
               "groundingdino", "timm", "huggingface_hub"):
    _logging.getLogger(_noisy).setLevel(_logging.ERROR)
del _logging, _noisy
# ──────────────────────────────────────────────────────────────────────────

from evaluate import evaluate, _DATASET_MAP   # single pipeline for all datasets

ALL_DATASETS = sorted(_DATASET_MAP.keys())

# MRG ablation presets — toggle individual branches to measure each one's
# per-dataset contribution.  'full' reproduces the default behaviour.
_MRG_ABLATION_PRESETS = {
    "off":          {"enabled": False},
    "forward_only": {"enabled": True, "backward": False, "signed_asym": False, "suppression": False, "count_aware": False},
    "backward":     {"enabled": True, "backward": True,  "signed_asym": False, "suppression": False, "count_aware": False},
    "signed":       {"enabled": True, "backward": True,  "signed_asym": True,  "suppression": False, "count_aware": False},
    "full":         {"enabled": True, "backward": True,  "signed_asym": True,  "suppression": True,  "count_aware": False},
    "full_count":   {"enabled": True, "backward": True,  "signed_asym": True,  "suppression": True,  "count_aware": True},
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SceneVAD — evaluate any dataset through a single pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset",    required=True, choices=ALL_DATASETS,
                   help="Dataset to evaluate")
    p.add_argument("--data_path",  required=True,
                   help="Root directory of the dataset")
    p.add_argument("--k_shot",     type=int, default=1,
                   help="Reference images per category: 0=zero-shot, 1=one-shot")
    p.add_argument("--round",      type=int, default=0,
                   help="Seed round  (seed = round * 1000)")
    p.add_argument("--image_size", type=int, default=448)
    p.add_argument("--save_path",  default="./results",
                   help="Root directory for results and logs")
    p.add_argument("--class_name", default=None,
                   help="Evaluate single category only (default: all)")
    p.add_argument("--device",     default="cuda")
    p.add_argument("--config",     default="configs/model_config.yaml")
    p.add_argument("--save_maps",  action="store_true",
                   help="Save per-image anomaly heatmap overlays")
    p.add_argument("--save_intermediate", action="store_true",
                   help="Show ALL intermediate results: log every per-signal "
                        "score and save intermediate anomaly-map panels + "
                        "scores.jsonl/summary.json per category")
    p.add_argument("--fast", action="store_true",
                   help="Fast mode: skip per-query RAM+GroundingDINO+SAM "
                        "segmentation (CAPM falls back to a cheap spatial grid). "
                        "Large speedup; may slightly change CAPM-driven scores.")
    p.add_argument("--no_rules",   action="store_true",
                   help="Disable Ollama rule generation (LOCO datasets only)")
    p.add_argument("--mrg_ablation", default="full",
                   choices=list(_MRG_ABLATION_PRESETS.keys()),
                   help="MRG ablation preset: toggle branches to measure each "
                        "one's contribution (default: full = all branches on)")
    p.add_argument("--ollama_host",       default=None)
    p.add_argument("--ollama_model",      default=None)
    p.add_argument("--ollama_text_model", default=None)
    return p.parse_args()


def _set_seed(round_num: int) -> None:
    import random, torch
    seed = round_num * 1000
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False


def _setup_logging(log_path: Path) -> logging.Logger:
    logger    = logging.getLogger("scenevad")
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s",
        datefmt="%y-%m-%d %H:%M:%S",
    )
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    return logger


if __name__ == "__main__":
    args = _parse_args()
    _set_seed(args.round)

    if args.fast:
        os.environ["SCENEVAD_FAST_PERCEPTION"] = "1"

    # ── Paths + logging ──────────────────────────────────────────────── #
    save_root = Path(args.save_path) / args.dataset
    try:
        save_root.mkdir(parents=True, exist_ok=True)
        log_path = save_root / "log.txt"
    except OSError as _e:
        if _e.errno in (5, 28, 30):  # EIO / ENOSPC / EROFS
            print(
                f"\n⚠  DISK I/O ERROR: cannot create {save_root}\n"
                f"   errno={_e.errno} ({_e.strerror})\n"
                f"   Please check:\n"
                f"   1. Disk space:  df -h {args.save_path}\n"
                f"   2. Disk health: dmesg | tail -20\n"
                f"   3. Filesystem:  lsblk -f\n"
                f"   Continuing without disk output (metrics to stdout only)."
            )
            import tempfile
            save_root = Path(tempfile.mkdtemp(prefix="scenevad_"))
            log_path  = save_root / "log.txt"
        else:
            raise
    logger    = _setup_logging(log_path)

    logger.info("dataset: %s",    args.dataset)
    logger.info("data_path: %s",  args.data_path)
    logger.info("k_shot: %d",     args.k_shot)
    logger.info("round: %d",      args.round)
    logger.info("image_size: %d", args.image_size)
    logger.info("save_path: %s",  args.save_path)
    logger.info("class_name: %s", args.class_name)
    logger.info("device: %s",     args.device)
    logger.info("config: %s",     args.config)
    logger.info("save_maps: %s",  args.save_maps)
    logger.info("save_intermediate: %s", args.save_intermediate)
    logger.info("fast: %s", args.fast)
    logger.info("no_rules: %s",   args.no_rules)

    import yaml as _yaml
    with open(args.config) as _f:
        _cfg = _yaml.safe_load(_f)
    _llm = {**_cfg.get("llm", {})}
    if args.ollama_host:       _llm["host"]       = args.ollama_host
    if args.ollama_model:      _llm["model"]      = args.ollama_model
    if args.ollama_text_model: _llm["text_model"] = args.ollama_text_model
    logger.info("Effective LLM config:")
    for _k, _v in _llm.items():
        logger.info("  llm.%s: %s", _k, _v)

    logger.info("Starting SceneVAD evaluation: dataset=%s  k_shot=%d  round=%d",
                args.dataset, args.k_shot, args.round)

    t_total = time.time()

    # ── Single evaluate() call for ALL datasets ───────────────────────── #
    ollama_overrides: dict = {}
    if args.ollama_host:       ollama_overrides["host"]       = args.ollama_host
    if args.ollama_model:      ollama_overrides["model"]      = args.ollama_model
    if args.ollama_text_model: ollama_overrides["text_model"] = args.ollama_text_model

    _mrg_overrides = {"mrg": dict(_MRG_ABLATION_PRESETS[args.mrg_ablation])}
    logger.info("mrg_ablation: %s -> %s", args.mrg_ablation, _mrg_overrides["mrg"])

    output = evaluate(
        dataset_name=args.dataset,
        dataset_root=args.data_path,
        few_shot_k=args.k_shot,
        round_start=args.round,
        config_path=args.config,
        ollama_overrides=ollama_overrides,
        no_rules=args.no_rules,
        output_dir=args.save_path,
        save_maps=args.save_maps,
        save_intermediate=args.save_intermediate,
        class_name=None if args.class_name in (None, "None") else args.class_name,
        config_overrides=_mrg_overrides,
    )

    if not output.get("per_category"):
        logger.error("Evaluation produced no valid results. Check dataset paths.")
        raise SystemExit(1)

    # ── Unified result table ──────────────────────────────────────────── #
    per_category = output["per_category"]
    summary      = output.get("summary", {})

    per_cat_unified = {}
    for cat, metrics in per_category.items():
        import math as _m
        _ap = metrics.get("aupro", float("nan"))
        per_cat_unified[cat] = {
            "auroc_sp": round(metrics["img_auroc"] * 100, 1),
            "ap":       round(metrics.get("img_ap", float("nan")) * 100, 1),
            "auroc_px": round(metrics["px_auroc"]  * 100, 1),
            "aupro":    round(_ap * 100, 1) if isinstance(_ap, float) and not _m.isnan(_ap) else "N/A",
            "f1":       round(metrics.get("img_f1", 0.0) * 100, 1),
        }

    from utils.results_logger import log_and_save
    log_and_save(
        dataset_name=args.dataset,
        save_path=args.save_path,
        per_category=per_cat_unified,
        k_shot=args.k_shot,
        round_num=args.round,
        extra_meta={"save_path": str(save_root)},
    )

    logger.info("Log saved -> %s",  log_path)
    logger.info("Total time -> %.0fs", time.time() - t_total)
