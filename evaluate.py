"""
evaluate.py
────────────────────────────────────────────────────────────────────────────
Core evaluation engine for SceneVAD.
"""
from __future__ import annotations
import sys
import os
import warnings
import logging
# Suppress PIL/libpng iCCP 'GRAY color space not permitted on RGB PNG'
warnings.filterwarnings('ignore', message='.*iCCP.*')
warnings.filterwarnings('ignore', message='.*profile.*GRAY.*')
warnings.filterwarnings('ignore', category=UserWarning, module='PIL')
logging.getLogger('PIL').setLevel(logging.ERROR)
logging.getLogger('PIL.PngImagePlugin').setLevel(logging.ERROR)
logging.getLogger('PIL.Image').setLevel(logging.ERROR)
# Suppress libpng C-level iCCP stderr via OS-level redirect
import os as _os
_DEVNULL_FD = _os.open(_os.devnull, _os.O_WRONLY)
def _suppress_stderr():
    """Context manager to redirect stderr to /dev/null (suppresses libpng iCCP)."""
    import contextlib
    @contextlib.contextmanager
    def _ctx():
        old = _os.dup(2)
        _os.dup2(_DEVNULL_FD, 2)
        try: yield
        finally: _os.dup2(old, 2); _os.close(old)
    return _ctx()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Suppress ALL known-harmless third-party warnings ─────────────────────
# Must be before all other imports — some libs emit at import time.
import warnings
import logging as _logging

# Catch-all for UserWarning and FutureWarning from all third-party libs
# (covers xFormers, torch.meshgrid, open_clip QuickGELU, huggingface resume_download)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# sklearn KMeans ConvergenceWarning
warnings.filterwarnings("ignore",
    message=".*Number of distinct clusters.*found smaller than n_clusters.*")
try:
    from sklearn.exceptions import ConvergenceWarning as _CW
    warnings.filterwarnings("ignore", category=_CW)
except ImportError:
    pass

# Silence verbose third-party loggers entirely
for _noisy in (
    "transformers", "transformers.modeling_utils",
    "transformers.configuration_utils", "transformers.tokenization_utils_base",
    "groundingdino", "timm", "huggingface_hub", "open_clip",
):
    _logging.getLogger(_noisy).setLevel(_logging.ERROR)
del _logging, _noisy
# ─────────────────────────────────────────────────────────────────────────

import argparse
import importlib.util
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np

# tqdm progress bars — graceful no-op fallback if not installed
try:
    from tqdm import tqdm
    _TQDM_OK = True
except ImportError:
    _TQDM_OK = False
    def tqdm(it, **kw):              # type: ignore[misc]
        desc = kw.get("desc", "")
        if desc:
            print(f"[{desc}] (install tqdm for progress bars)", flush=True)
        yield from it

from main import build_scenevad
from utils.metrics import (
    compute_auroc,
    compute_ap,
    _AUPROAccumulator,
    compute_f1_max,
    compute_pixel_auroc,
    aupro as _compute_aupro,
)
from utils.visualization import visualize_result

logger = logging.getLogger(__name__)

_DATASET_MAP = {
    # ── Standard industrial datasets ──────────────────────────────────── #
    "mvtec":      ("mvtec",      "MVTecAD"),
    "mvtec_loco": ("mvtec_loco", "MVTecLOCO"),
    "visa":       ("visa",       "VisA"),
    # ── Medical imaging datasets (meta.json format) ───────────────────── #
    "brainmri":   ("brain_mri",  "BrainMRI"),
    "chestxray":  ("chest_xray", "ChestXray"),
    "his":        ("his",        "HIS"),
    "liverct":    ("liver_ct",   "LiverCT"),
    "oct17":      ("oct17",      "OCT17"),
    "resc":       ("resc",       "RESC"),
    # ── Industrial multi-category (MVTec-like folder structure) ────────── #
    "mpdd":       ("mpdd",       "MPDD"),
}


def load_dataset(name: str, root: str, image_size: int = 448):
    key = name.lower().replace("-", "_")
    if key not in _DATASET_MAP:
        raise ValueError(
            f"Unknown dataset '{name}'. "
            f"Supported: {list(_DATASET_MAP.keys())}"
        )
    stem, class_name = _DATASET_MAP[key]
    data_dir    = Path(__file__).parent / "data"
    module_path = data_dir / f"{stem}.py"
    if not module_path.exists():
        raise FileNotFoundError(
            f"Dataset module not found: {module_path}\n"
            f"Make sure {stem}.py exists under the data/ directory."
        )
    # Ensure _adapter_base.py (base class) is importable from data/
    import sys as _sys
    _data_dir = str(data_dir)
    if _data_dir not in _sys.path:
        _sys.path.insert(0, _data_dir)
    spec   = importlib.util.spec_from_file_location(stem, str(module_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, class_name)
    return cls(root, image_size)


def evaluate(
    dataset_name: str,
    dataset_root: str,
    few_shot_k: int = 1,
    round_start: int = 0,
    config_path: str = "configs/model_config.yaml",
    openai_api_key: Optional[str] = None,   # kept for back-compat, unused
    ollama_overrides: Optional[dict] = None, # overrides model_config.yaml llm.*
    no_rules: bool = False,
    output_dir: str = "results",
    save_maps: bool = False,
    save_intermediate: bool = False,
    categories: Optional[list] = None,
    class_name: Optional[str] = None,
    config_overrides: Optional[dict] = None,
) -> dict:
    output_path = Path(output_dir) / dataset_name / f"k{few_shot_k}"
    _disk_ok = True   # becomes False on first I/O error; disables all saving
    try:
        output_path.mkdir(parents=True, exist_ok=True)
    except OSError as _e:
        import errno as _errno_mod
        _disk_ok = False
        if _e.errno in (5, 28, 30):  # EIO, ENOSPC, EROFS
            tqdm.write(
                f"\n⚠  DISK I/O ERROR: cannot write to {output_path}\n"
                f"   errno={_e.errno} ({_e.strerror})\n"
                f"   Check disk space and filesystem health.\n"
                f"   Evaluation will CONTINUE — results printed to console only."
            )
        else:
            raise

    model = build_scenevad(
        config_path,
        # openai_api_key=None,          # Ollama needs no key
        ollama_overrides=ollama_overrides or {},
        no_rules=no_rules,
        config_overrides=config_overrides,
    )

    # ── Load pool + TTA config ─────────────────────────────────────── #
    import yaml as _yaml
    _cfg = _yaml.safe_load(open(config_path)) if isinstance(config_path, str) else {}
    _pool_cfg = _cfg.get('extra_ref_pool_n', {})
    _tta_n_base = int(_cfg.get('tta_n_views', 1))
    # Per-dataset override: medical datasets benefit from TTA rotation
    _tta_override = _cfg.get('tta_n_views_override', {})
    _tta_n = int(_tta_override.get(dataset_name, _tta_n_base))

    logger.info(f"Loading dataset '{dataset_name}' from {dataset_root} …")
    dataset = load_dataset(dataset_name, dataset_root)

    if class_name and class_name != "None":
        cats = [class_name]
    elif categories:
        cats = categories
    else:
        cats = dataset.categories

    logger.info(f"Categories to evaluate: {cats}")

    per_category: dict = {}
    raw: dict          = {}

    # ── Outer bar: one tick per category ─────────────────────────────────── #
    cat_bar = tqdm(
        cats,
        desc=f"[{dataset_name} k={few_shot_k}]",
        unit="cat",
        dynamic_ncols=True,
        leave=True,
    )

    for category in cat_bar:
        cat_bar.set_description(f"[{dataset_name}] {category}")

        # k=0 → zero-shot: no reference image needed
        if few_shot_k == 0:
            refs = []
            tqdm.write(f"  k=0 (zero-shot): CLIP text scoring for '{category}'")
        else:
            try:
                refs = dataset.get_normal_references(
                    category, k=few_shot_k, seed=round_start
                )
            except (FileNotFoundError, ValueError) as e:
                tqdm.write(f"  ⚠  Skipping '{category}': {e}")
                continue

        # Training pool for bank expansion
        _pool_n = int(_pool_cfg.get(category, 0))
        _pool_imgs = []
        if _pool_n > 0 and hasattr(dataset, 'get_train_pool'):
            try:
                _pool_imgs = dataset.get_train_pool(category, n=_pool_n)
                tqdm.write(f"  Pool: {len(_pool_imgs)} extra training images")
            except Exception as _pe:
                tqdm.write(f"  Pool load failed: {_pe}")

        constraint = None
        if hasattr(dataset, "get_constraint_description"):
            constraint = dataset.get_constraint_description(category)

        model.setup_category(
            category=category,
            normal_images=refs,
            constraint_description=constraint,
            cache_dir=str(output_path / "memory_bank"),
            data_root=dataset_root,
            train_pool_images=_pool_imgs or None,
        )

        # ── CAPM status (v4.9.8) — always visible, not overwritten by tqdm ── #
        _n_capm_masks = len(getattr(model, '_ref_masks_capm', []))
        _has_ram = (
            getattr(model, 'segmentation', None) is not None and
            getattr(model.segmentation, '_ram_model', None) is not None
        )
        _capm_line = (
            f"  CAPM [{category}]: {_n_capm_masks} ref masks"
            f" | RAM={'ON' if _has_ram else 'OFF'}"
            f" | {'✓ ready' if _n_capm_masks >= 2 else '⚠ no masks (object-only GDINO)'}"
        )
        tqdm.write(_capm_line)
        logger.info(_capm_line)

        # ── CDVQA (VQA) status — always visible, not overwritten by tqdm ──── #
        _cdvqa = getattr(model, '_claude_scorer', None)
        if _cdvqa is None:
            _vqa_line = f"  CDVQA [{category}]: DISABLED (no VLM backend)"
        elif _cdvqa.is_ready:
            _n_std = len(_cdvqa._questions_std)
            _n_cmp = sum(1 for q,_,_ in getattr(_cdvqa,'_questions_cmp',[]) if q.startswith('[CMP]'))
            _vqa_line = (
                f"  CDVQA [{category}]: READY"
                f" — backend={_cdvqa.backend_name}"
                f", comparative={'YES' if _cdvqa.comparative_mode else 'NO'}"
                f", questions={_n_std} std + {_n_cmp} cmp"
            )
        else:
            _vqa_line = f"  CDVQA [{category}]: NOT READY"
        tqdm.write(_vqa_line)
        logger.info(_vqa_line)

        img_scores:        list = []
        img_labels:        list = []
        structural_scores: list = []  # patch_nn+CLIP — best for structural anomalies
        logical_scores:    list = []  # CLIP+density+rules — best for logical anomalies
        # LOCO needs indexed anomaly_maps (structural_indices split).
        # Non-LOCO (VisA/MVTec): we stream and accumulate flat pixel chunks
        # to avoid materialising all 2-D maps at once.  See memory note below.
        anomaly_maps:      list = []
        gt_masks:          list = []
        cat_aupro:         float = float("nan")
        anomaly_types:     list = []  # per-sample: "good"|"logical_anomalies"|"structural_anomalies"
        _inter_records:    list = []  # per-image intermediate signal records (save_intermediate)
        # Logical anomaly pixel-level evaluation lists
        _logical_maps:     list = []  # anomaly maps for good+logical images
        _logical_gt_masks: list = []  # GT masks for good+logical images
        _logical_labels:   list = []  # labels for good+logical images
        # ── Per-dataset metric eligibility ────────────────────────────── #
        # Derived from class-level attributes set on the dataset object:
        #   DATASET_FAMILY   "loco" | "medical" | "industrial"
        #   _HAS_PIXEL_MASK  bool — whether anomalous images carry GT masks
        #   AUPRO_ELIGIBLE   bool — whether AUPRO is meaningful for this dataset
        #
        # medical datasets: img-AUROC + img-F1 always; px-AUROC when masks
        #   exist; AUPRO suppressed (diffuse lesions violate the connected-
        #   component assumption that AUPRO is built on)
        # industrial:       img-AUROC + px-AUROC + AUPRO when masks available
        # loco:             structural/logical split; AUPRO on structural only
        _ds_family      = getattr(dataset, "DATASET_FAMILY",   "industrial")
        _ds_has_px_mask = getattr(dataset, "_HAS_PIXEL_MASK",  True)
        _ds_aupro_ok    = getattr(dataset, "AUPRO_ELIGIBLE",   True)
        is_loco_category = (_ds_family == "loco")

        # ── Memory: flat pixel accumulators for non-LOCO datasets ─────── #
        # Accumulating 2-D anomaly_maps causes OOM for large datasets:
        #   VisA: 1100 imgs × 448×448 × 4 B ≈ 883 MB per category, plus
        #   883 MB images (from list()) + stays alive in raw[] across all cats.
        # Instead: flatten + copy immediately → free the 2-D array → keep only
        # 1-D pixel data.  Peak extra RAM ≈ 1 image at a time + flat arrays.
        px_score_chunks: list = []  # 1-D float32 arrays (non-LOCO only)
        px_label_chunks: list = []  # 1-D uint8   arrays (non-LOCO only)

        # Memory-efficient AUPRO: streaming accumulator instead of full-map lists.
        # _AUPROAccumulator extracts sorted pixel values per region immediately,
        # discarding the full (H,W) arrays — reduces peak RAM ~70% for BrainMRI.
        _aupro_acc = _AUPROAccumulator()
        # ── Stream test samples — never call list() on the generator ─── #
        # list() materialises every image at once:
        #   VisA candle: 1100 × (663 MB images + 221 MB masks) = 884 MB spike.
        # get_test_samples() is a generator; iterate it directly.
        # count_test_samples() gives the total for tqdm without loading images.
        _n = (dataset.count_test_samples(category)
              if hasattr(dataset, "count_test_samples") else None)

        PIXEL_BUDGET  = 5_000_000   # 5M px → 165 MB peak; error < 0.05%
        _px_per_image = max(1, PIXEL_BUDGET // max(_n or 1, 1))
        _px_rng       = np.random.default_rng(42)

        # ── Inner bar: one tick per test image ───────────────────────────── #
        _cat_label = f"[{dataset_name}] {category}"
        img_bar = tqdm(
            dataset.get_test_samples(category),
            desc=_cat_label,
            total=_n,
            unit="img",
            dynamic_ncols=True,
            leave=True,
        )

        for idx, sample in enumerate(img_bar):
            # Handle both 3-tuple (MVTec/VisA) and 4-tuple (LOCO) loaders
            if len(sample) == 4:
                img, gt_mask, label, atype = sample
            else:
                img, gt_mask, label = sample
                atype = "good" if label == 0 else "structural_anomalies"

            if few_shot_k == 0:
                # Zero-shot: CLIP text scoring only
                result = model.detect_zero_shot(img, category)
            elif _tta_n > 1:
                result = model.detect_tta(img, category, n_views=_tta_n)
            else:
                result = model.detect(img, category)
            score  = result["anomaly_score"]
            _amap_for_aupro = result.get("anomaly_map")

            # ── AUPRO collection (unconditional, before subsampling) ── #
            if (not is_loco_category and _ds_aupro_ok and _ds_has_px_mask
                    and label == 1 and
                    _amap_for_aupro is not None and gt_mask is not None):
                import cv2 as _cv2_a
                _gm = gt_mask
                if _gm.shape[:2] != _amap_for_aupro.shape[:2]:
                    _gm = _cv2_a.resize(
                        _gm.astype(np.uint8),
                        (_amap_for_aupro.shape[1], _amap_for_aupro.shape[0]),
                        interpolation=_cv2_a.INTER_NEAREST,
                    )
                if _gm.max() > 0:
                    _aupro_acc.add(_gm.astype(bool),
                                   _amap_for_aupro.astype(np.float32))

            # First-image CAPM + CDVQA diagnostics (always visible via tqdm.write)
            if idx == 0:
                _capm_s = result.get('capm_score', None)
                if _capm_s is not None:
                    _has_ref = getattr(model, '_ref_patch_feats', None) is not None
                    _n_q_masks = len(getattr(model, '_last_query_masks', []))
                    _n_qm = len(getattr(model, '_last_query_masks', []) or [])
                    if _capm_s > 0.05:
                        _status = f'CAPM ACTIVE ✓ (qmasks={_n_qm})'
                    elif not _has_ref:
                        _status = 'capm=0 ✗ _ref_patch_feats is None'
                    elif _n_qm == 0:
                        _status = 'capm=0 ✗ GDINO found 0 objects (RAM tags too generic?)'
                    else:
                        _status = f'capm=0 ✗ qmasks={_n_qm} — all too small at 32×32 scale'
                    _first = (
                        f"  CAPM [{category}] first image:"
                        f" capm_score={_capm_s:.3f}"
                        f", structural={result.get('structural_score',0):.3f}"
                        f" ({_status})"
                    )
                    tqdm.write(_first)
                    logger.info(_first)


            img_scores.append(score)
            img_labels.append(label)
            anomaly_types.append(atype)

            # Store per-subtype scores from detect() (LOCO-specific)
            structural_scores.append(result.get("structural_score", score))
            logical_scores.append(result.get("logical_score", score))

            if is_loco_category:
                # LOCO needs indexed access to maps after the loop
                # (structural_indices split) — keep 2-D arrays.
                anomaly_maps.append(result["anomaly_map"])
                gt_masks.append(gt_mask)
                if atype == "logical_anomalies" or atype == "good":
                    _logical_maps.append(result["anomaly_map"])
                    _logical_gt_masks.append(gt_mask)
                    _logical_labels.append(label)
            else:
                # Non-LOCO: flatten + release 2-D arrays immediately.
                # Only accumulate pixel data when the dataset has GT masks —
                # medical datasets without masks (_HAS_PIXEL_MASK=False) skip
                # this block entirely, leaving px_score_chunks empty.
                if _ds_has_px_mask:
                    _amap = result["anomaly_map"]
                    # Resize gt_mask to match anomaly_map spatial resolution
                    _amask = gt_mask
                    if _amask is not None and _amask.shape[:2] != _amap.shape[:2]:
                        import cv2 as _cv2
                        _amask = _cv2.resize(
                            _amask.astype(np.uint8),
                            (_amap.shape[1], _amap.shape[0]),
                            interpolation=_cv2.INTER_NEAREST,
                        )
                    elif _amask is None:
                        _amask = np.zeros(_amap.shape[:2], dtype=np.uint8)
                    _flat_score = _amap.ravel().astype(np.float32)
                    _flat_label = _amask.ravel().astype(np.uint8)
                    if len(_flat_score) > _px_per_image:
                        _pos_idx = np.where(_flat_label > 0)[0]
                        _neg_idx = np.where(_flat_label == 0)[0]
                        _neg_budget = max(0, _px_per_image - len(_pos_idx))
                        if _neg_budget < len(_neg_idx):
                            _neg_idx = _px_rng.choice(_neg_idx, _neg_budget, replace=False)
                        _keep = np.concatenate([_pos_idx, _neg_idx])
                        _flat_score = _flat_score[_keep]
                        _flat_label = _flat_label[_keep]
                    px_score_chunks.append(_flat_score.copy())
                    px_label_chunks.append(_flat_label.copy())

                    # AUPRO: stream immediately into accumulator — no full map retained.
                    # Gate on _ds_aupro_ok: medical datasets with diffuse masks skip this.
                    if _ds_aupro_ok and label == 1:
                        if _amask is not None and _amask.max() > 0:
                            _aupro_acc.add(_amask.astype(bool),
                                           _amap.astype(np.float32))
                        else:
                            logger.warning(
                                "AUPRO skip [%s img %d]: label=1 but mask empty"
                                " max=%s shape=%s",
                                category, idx,
                                None if _amask is None else int(_amask.max()),
                                None if _amask is None else _amask.shape,
                            )
                    # Release only the local flat arrays used above.
                    # Do NOT pop result["anomaly_map"] here — the save_maps
                    # block below still needs it.  result is deleted after
                    # save_maps via `del img, gt_mask, result` at loop end.
                    del _flat_score, _flat_label
            # Periodic GC for large medical datasets (BrainMRI/LiverCT)
            # Every 100 images: force Python to reclaim unreferenced allocations
            # from feature extraction (torch tensors, numpy intermediates).
            if idx > 0 and idx % 100 == 0:
                import gc as _gc
                _gc.collect()

            _pf = dict(lbl="A" if label else "N", score=f"{score:.3f}")
            if is_loco_category:
                _pf["type"] = atype[:3]
            img_bar.set_postfix(**_pf)

            if save_maps and _disk_ok:
                try:
                    maps_dir = output_path / "anomaly_maps" / category
                    maps_dir.mkdir(parents=True, exist_ok=True)
                    visualize_result(
                        img, result["anomaly_map"], gt_mask,
                        score=score,
                        save_path=str(maps_dir / f"{idx+1:04d}.png"),
                    )
                    # Three intermediate-phase maps (structural / logical /
                    # fusion) written as separate PNGs + a side-by-side triptych.
                    from modules.util.map_viz import save_three_maps as _save3
                    _save3(
                        img,
                        result.get("structural_map"),
                        result.get("logical_map"),
                        result.get("anomaly_map"),
                        str(maps_dir / f"{idx+1:04d}_phases"),
                        score=score,
                    )
                except OSError as _io_e:
                    _disk_ok = False
                    tqdm.write(
                        f"\n⚠  DISK I/O ERROR at image {idx+1}: {_io_e}\n"
                        f"   Disabling save_maps for remainder of [{category}].\n"
                        f"   Evaluation metrics will still be computed normally."
                    )

            if save_intermediate and _disk_ok:
                try:
                    from utils.intermediate_logger import (
                        log_and_record_intermediate as _log_inter,
                    )
                    _log_inter(
                        out_dir=output_path / "intermediate" / category,
                        idx=idx + 1,
                        label=label,
                        atype=atype,
                        result=result,
                        query_rgb=img,
                        gt_mask=gt_mask,
                        records=_inter_records,
                        category=category,
                        save_panel=True,
                        console_writer=tqdm.write,
                    )
                except OSError as _io_e:
                    _disk_ok = False
                    tqdm.write(
                        f"\n⚠  DISK I/O ERROR at image {idx+1}: {_io_e}\n"
                        f"   Disabling intermediate logging for remainder of "
                        f"[{category}].\n"
                        f"   Evaluation metrics will still be computed normally."
                    )
                except Exception as _ie:
                    logger.warning("intermediate logging failed [%s img %d]: %s",
                                   category, idx + 1, _ie)

            # ── Release per-sample large arrays immediately ───────────── #
            # After detect() and optional save_maps, the image and gt_mask
            # are no longer needed.  Explicit del lets the GC reclaim them
            # before the next iteration allocates another 448×448×3 image.
            del img, gt_mask, result

        img_bar.close()

        if save_intermediate and _disk_ok and _inter_records:
            try:
                from utils.intermediate_logger import (
                    write_category_summary as _write_inter_summary,
                )
                _write_inter_summary(
                    out_dir=output_path / "intermediate" / category,
                    category=category,
                    records=_inter_records,
                )
            except Exception as _se:
                logger.warning("intermediate summary failed [%s]: %s",
                               category, _se)

        if len(set(img_labels)) < 2:
            tqdm.write(
                f"  ⚠  Skipping metrics for '{category}': "
                f"only one class present in ground truth."
            )
            continue

        # ── Image-level and pixel-level AUROC ─────────────────────────── #
        #
        # MVTec LOCO paper protocol (Bergmann et al. 2022, Table 1):
        #
        #   auroc_sp = mean(AUROC_logical, AUROC_structural)
        #   where:
        #     AUROC_logical    = AUROC on (good + logical_anomalies)
        #                        using the logical_score (CLIP + density + rules)
        #     AUROC_structural = AUROC on (good + structural_anomalies)
        #                        using the structural_score (patch_nn + CLIP)
        #
        #   auroc_px = pixel-AUROC on (good + structural_anomalies) only
        #              logical anomalies have no pixel GT by design
        #
        # Why separate scores matter:
        #   Mixing logic_score into the structural ranking contaminates it:
        #   noisy rule firing on normal images elevates their structural score,
        #   which reduces separation from structural anomalies → AUROC drops.
        #   Using structural_score for structural images and logical_score for
        #   logical images prevents this cross-contamination.
        #
        # Standard datasets (MVTec AD, VisA): no logical_anomalies present →
        #   is_loco=False → img_auroc computed as normal, fully backward-compatible.
        is_loco          = any(t == "logical_anomalies" for t in anomaly_types)
        auroc_logical    = 0.0   # only populated for LOCO datasets
        auroc_structural = 0.0   # only populated for LOCO datasets

        if is_loco:
            structural_indices = [
                i for i, t in enumerate(anomaly_types)
                if t in ("good", "structural_anomalies")
            ]
            logical_indices = [
                i for i, t in enumerate(anomaly_types)
                if t in ("good", "logical_anomalies")
            ]

            # ── Structural AUROC: use structural_score (patch_nn+CLIP) ─── #
            auroc_structural = 0.0
            if len(structural_indices) >= 2:
                s_scores = [structural_scores[i] for i in structural_indices]
                s_labels = [img_labels[i]        for i in structural_indices]
                if len(set(s_labels)) >= 2:
                    auroc_structural = compute_auroc(s_scores, s_labels)

            # ── Logical AUROC: use logical_score (CLIP+density+rules) ──── #
            auroc_logical = 0.0
            if len(logical_indices) >= 2:
                l_scores = [logical_scores[i] for i in logical_indices]
                l_labels = [img_labels[i]     for i in logical_indices]
                if len(set(l_labels)) >= 2:
                    auroc_logical = compute_auroc(l_scores, l_labels)

            # ── Combined auroc_sp = paper formula ──────────────────────── #
            img_auroc = (auroc_logical + auroc_structural) / 2.0
            img_ap     = compute_ap(img_scores, img_labels)
            img_f1    = compute_f1_max(img_scores, img_labels)

            # ── Pixel-level: structural only, GT masks exist only there ── #
            px_auroc = 0.0
            if len(structural_indices) >= 2:
                struct_maps  = [anomaly_maps[i] for i in structural_indices]
                struct_masks = [gt_masks[i]     for i in structural_indices]
                s_labels_all = [img_labels[i]   for i in structural_indices]
                if len(set(s_labels_all)) >= 2:
                    px_auroc = compute_pixel_auroc(struct_maps, struct_masks)
                    # AUPRO for LOCO structural subset
                    try:
                        _loco_acc = _AUPROAccumulator()
                        for _sm, _sp in zip(struct_masks, struct_maps):
                            if _sm is not None and _sp is not None:
                                _loco_acc.add(_sm.astype(bool),
                                              _sp.astype(np.float32))
                        cat_aupro = _loco_acc.compute(max_fpr=0.3)
                        _loco_acc.clear()
                        del _loco_acc
                    except Exception:
                        pass

            tqdm.write(
                f"    ↳ logical_auroc={auroc_logical*100:5.1f}  "
                f"structural_auroc={auroc_structural*100:5.1f}  "
                f"combined=({auroc_logical*100:.1f}+{auroc_structural*100:.1f})/2"
                f"={img_auroc*100:.1f}  px={px_auroc*100:.1f}"
            )
        else:
            img_auroc = compute_auroc(img_scores, img_labels)
            img_ap     = compute_ap(img_scores, img_labels)
            img_f1    = compute_f1_max(img_scores, img_labels)
            # Pixel AUROC from pre-accumulated flat chunks (no 2-D maps stored)
            if px_score_chunks and px_label_chunks:
                _all_scores = np.concatenate(px_score_chunks)
                _all_labels = np.concatenate(px_label_chunks)
                px_score_chunks.clear()
                px_label_chunks.clear()
                # Pixel AUROC: requires both classes (0=normal, 1=anomaly pixel)
                if _all_labels.max() > 0 and _all_labels.min() == 0:
                    px_auroc = float(compute_auroc(
                        _all_scores.tolist(), _all_labels.tolist()))
                else:
                    # Only one class present (no masks or all-anomaly)
                    px_auroc = float('nan')
                del _all_scores, _all_labels
            else:
                px_auroc = float('nan')  # no pixel masks available

        # AUPRO: use 2-D mask+map pairs collected during image loop
        cat_aupro = float("nan")
        logger.info("  AUPRO regions collected: %d for [%s]",
                    _aupro_acc.n_regions, category)
        if not is_loco and _ds_aupro_ok and _aupro_acc.n_regions >= 1:
            try:
                cat_aupro = _aupro_acc.compute(max_fpr=0.3)
                if not __import__("math").isnan(cat_aupro):
                    logger.info("  AUPRO [%s]: %.1f%%", category, cat_aupro * 100)
                else:
                    logger.warning("  AUPRO [%s]: NaN (not enough valid masks?)", category)
            except Exception as _ae:
                logger.warning("AUPRO FAILED [%s]: %s (%s)",
                               category, _ae, type(_ae).__name__)

        _aupro_acc.clear()   # release all region/normal data after scoring
        del _aupro_acc
        import gc; gc.collect()

        per_category[category] = {
            "img_auroc": float(img_auroc),
            "img_ap":    float(img_ap),
            "img_f1":    float(img_f1),
            "px_auroc":  float(px_auroc),
            "aupro":     float(cat_aupro),
        }
        # Store sub-type breakdown for LOCO (populated inside is_loco block above)
        if is_loco:
            per_category[category]["logical_auroc_sp"]    = float(auroc_logical)
            per_category[category]["structural_auroc_sp"] = float(auroc_structural)
            per_category[category]["structural_auroc_px"] = float(px_auroc)
            # Compute real logical_px using collected logical+good maps
            _log_px = 0.0
            if len(_logical_maps) >= 2 and len(set(_logical_labels)) >= 2:
                try:
                    _log_px = compute_pixel_auroc(_logical_maps, _logical_gt_masks)
                except Exception:
                    _log_px = 0.0
            per_category[category]["logical_auroc_px"] = float(_log_px)

        # ── Free large arrays before moving to next category ───────────── #
        # anomaly_maps and gt_masks (LOCO) are no longer needed after metrics.
        # Clearing them here prevents them accumulating in raw[] across all
        # categories:  12 cats × 1.1 GB = 13+ GB of zombie arrays on VisA.
        # The caller (test.py) never reads raw["anomaly_maps"].
        anomaly_maps.clear()
        gt_masks.clear()
        _logical_maps.clear()
        _logical_gt_masks.clear()

        raw[category] = {
            "img_scores": img_scores,
            "img_labels": img_labels,
        }

        # Running mean shown above the bars
        m_sp = np.mean([v["img_auroc"] for v in per_category.values()]) * 100
        m_px = np.mean([v["px_auroc"]  for v in per_category.values()]) * 100
        import math as _m_rl
        _aupro_str = (
            f"{cat_aupro*100:5.1f}"
            if not _m_rl.isnan(cat_aupro)
            else "  N/A"
        )
        _result_line = (
            f"  ✓ {category:<20}  "
            f"auroc_sp={img_auroc*100:5.1f}  ap={img_ap*100:5.1f}  "
            f"auroc_px={px_auroc*100:5.1f}  aupro={_aupro_str}  "
            f"f1={img_f1*100:5.1f}  ({len(img_labels)} imgs)"
        )
        tqdm.write(_result_line)
        logger.info(_result_line)
        cat_bar.set_postfix(mean_sp=f"{m_sp:.1f}", mean_px=f"{m_px:.1f}")

    cat_bar.close()

    if not per_category:
        tqdm.write("  ✗  No categories produced valid results.")
        logger.error("No categories produced valid results.")
        return {"per_category": {}, "summary": {}, "raw": {}}

    mean_img_auroc = float(np.mean([v["img_auroc"] for v in per_category.values()]))
    mean_img_ap    = float(np.mean([v.get("img_ap", float("nan")) for v in per_category.values()]))
    mean_px_auroc  = float(np.mean([v["px_auroc"]  for v in per_category.values()]))
    mean_f1        = float(np.mean([v["img_f1"]    for v in per_category.values()]))
    _aupro_vals    = [v["aupro"] for v in per_category.values()
                      if not __import__("math").isnan(v["aupro"])]
    mean_aupro     = float(np.mean(_aupro_vals)) if _aupro_vals else float("nan")

    summary = {
        "dataset":        dataset_name,
        "few_shot_k":     few_shot_k,
        "round_start":    round_start,
        "mean_img_auroc": mean_img_auroc,
        "mean_img_ap":    mean_img_ap,
        "mean_px_auroc":  mean_px_auroc,
        "mean_aupro":     mean_aupro,
        "mean_f1":        mean_f1,
        "n_categories":   len(per_category),
    }

    # ── LOCO extended sub-type summary ─────────────────────────────── #
    is_loco_dataset = any("logical_auroc_sp" in v for v in per_category.values())
    if is_loco_dataset:
        # Build the detailed LOCO breakdown table
        loco_rows = []
        log_sp_list, str_sp_list, str_px_list, log_px_list = [], [], [], []
        px_auroc_list = []
        for cat, v in per_category.items():
            log_sp  = v.get("logical_auroc_sp",    0.0) * 100
            str_sp  = v.get("structural_auroc_sp", 0.0) * 100
            str_px  = v.get("structural_auroc_px", 0.0) * 100
            log_px  = v.get("logical_auroc_px",    0.0) * 100
            comb_sp = v["img_auroc"] * 100
            auroc_px_val = v.get("px_auroc", 0.0) * 100
            loco_rows.append([cat,
                f"{log_sp:.1f}", f"{str_sp:.1f}", f"{comb_sp:.1f}",
                f"{str_px:.1f}", f"{log_px:.1f}", f"{auroc_px_val:.1f}"])
            log_sp_list.append(log_sp); str_sp_list.append(str_sp)
            str_px_list.append(str_px); log_px_list.append(log_px)
            px_auroc_list.append(auroc_px_val)

        mean_log_sp = np.mean(log_sp_list)
        mean_str_sp = np.mean(str_sp_list)
        mean_str_px = np.mean(str_px_list)
        mean_log_px = np.mean(log_px_list)
        mean_px_val = np.mean(px_auroc_list)
        loco_rows.append(["mean",
            f"{mean_log_sp:.1f}", f"{mean_str_sp:.1f}",
            f"{mean_img_auroc*100:.1f}", f"{mean_str_px:.1f}",
            f"{mean_log_px:.1f}", f"{mean_px_val:.1f}"])

        # Build table string
        hdrs = ["objects", "logical_sp", "structural_sp",
                "auroc_sp", "structural_px", "logical_px", "auroc_px"]
        col_w = [max(len(h), max(len(r[i]) for r in loco_rows))
                 for i, h in enumerate(hdrs)]
        def _frow(cells):
            return "| " + " | ".join(str(c).ljust(col_w[i]) for i,c in enumerate(cells)) + " |"
        sep = "|" + "|".join("-" * (w + 2) for w in col_w) + "|"
        table_lines = [_frow(hdrs), sep] + [_frow(r) for r in loco_rows]
        loco_table = "\n".join(table_lines)

        logger.info("\nMVTec LOCO sub-type breakdown:\n%s", loco_table)
        tqdm.write(f"\nMVTec LOCO sub-type breakdown:\n{loco_table}")
        # Save breakdown table to log.txt
        _log_path = output_path / "log.txt"
        try:
            with open(_log_path, "a") as _lf:
                _lf.write(f"\n{dataset_name} k={few_shot_k} LOCO sub-type breakdown:\n")
                _lf.write(loco_table + "\n")
        except Exception as _e:
            logger.warning(f"Failed to write log.txt: {_e}")
        summary["loco_mean_logical_sp"]    = float(mean_log_sp / 100)
        summary["loco_mean_structural_sp"] = float(mean_str_sp / 100)
        summary["loco_mean_structural_px"] = float(mean_str_px / 100)
        summary["loco_mean_logical_px"] = float(mean_log_px / 100)

    import math as _math_final
    _mean_aupro_str = (
        f"{mean_aupro*100:.1f}" if not _math_final.isnan(mean_aupro) else "N/A"
    )
    tqdm.write(
        f"\n── {dataset_name} k={few_shot_k} ──  "
        f"mean auroc_sp={mean_img_auroc*100:.1f}  "
        f"ap={mean_img_ap*100:.1f}  "
        f"auroc_px={mean_px_auroc*100:.1f}  "
        f"aupro={_mean_aupro_str}  "
        f"f1={mean_f1*100:.1f}  "
        f"({len(per_category)} categories)"
    )

    logger.info(
        f"\n── {dataset_name} k={few_shot_k} summary ──\n"
        f"  Mean img_auroc : {mean_img_auroc * 100:.1f}\n"
        f"  Mean img_ap    : {mean_img_ap    * 100:.1f}\n"
        f"  Mean px_auroc  : {mean_px_auroc  * 100:.1f}\n"
        f"  Mean aupro     : {_mean_aupro_str}\n"
        f"  Mean f1_max    : {mean_f1        * 100:.1f}"
    )

    json_out    = {**per_category, "_summary": summary}
    if _disk_ok:
        result_file = output_path / "results.json"
        try:
            with open(result_file, "w") as f:
                json.dump(json_out, f, indent=2)
            logger.info(f"Results saved → {result_file}")
        except OSError as _je:
            tqdm.write(f"\n⚠  Cannot write results.json: {_je}")
    else:
        import json as _json
        tqdm.write("\n[Results — disk unavailable, printing to console]")
        tqdm.write(_json.dumps(json_out, indent=2))

    return {"per_category": per_category, "summary": summary, "raw": raw}


def _parse_args():
    p = argparse.ArgumentParser(
        description="SceneVAD evaluate.py — standalone evaluation CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset",     required=True,
                   choices=["mvtec", "mvtec_loco", "visa"])
    p.add_argument("--data_root",   required=True)
    p.add_argument("--few_shot_k",  type=int, default=1)
    p.add_argument("--round",       type=int, default=0)
    p.add_argument("--config",      default="configs/model_config.yaml")
    p.add_argument("--openai_key",  default=None)
    p.add_argument("--output_dir",  default="results")
    p.add_argument("--save_maps",   action="store_true")
    p.add_argument("--save_intermediate", action="store_true",
                   help="Log all per-signal intermediate scores and save "
                        "intermediate anomaly-map panels per image")
    p.add_argument("--categories",  nargs="*", default=None)
    p.add_argument("--class_name",  type=str,  default=None)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args    = _parse_args()
    api_key = args.openai_key or os.environ.get("OPENAI_API_KEY")
    evaluate(
        dataset_name=args.dataset,
        dataset_root=args.data_root,
        few_shot_k=args.few_shot_k,
        round_start=args.round,
        config_path=args.config,
        openai_api_key=api_key,
        output_dir=args.output_dir,
        save_maps=args.save_maps,
        save_intermediate=args.save_intermediate,
        categories=args.categories,
        class_name=args.class_name,
    )