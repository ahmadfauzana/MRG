"""
Segmentation Module: RAM + Grounding DINO + SAM (C3-style)
Optimised for RTX 3090 24 GB with FP16 inference.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
import cv2
import logging

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
#  Module-level RAM import helper
#  Tried once at load time so _load_ram() stays clean.
# ──────────────────────────────────────────────────────────────────────────

def _try_import_ram():
    """
    Return (builder_fn, infer_fn, builder_kwargs) or (None, None, {}).

    Handles every known public API variation of the 'ram' package:
      • ram.ram_plus(...)           — very old builds
      • ram.models.ram_plus(...)    — current RAM++ API
      • ram.models.ram(...)         — plain RAM
      • ram.<get_model|build_model> — any generic factory
    """
    builder        = None
    builder_kwargs = {}

    # Attempt 1 — top-level ram_plus (oldest API)
    try:
        from ram import ram_plus as _b
        builder        = _b
        builder_kwargs = dict(pretrained="recognize-anything-plus-model",
                              image_size=384, vit="swin_l")
        logger.debug("RAM: using ram.ram_plus")
    except (ImportError, AttributeError):
        pass

    # Attempt 2 — ram.models.ram_plus  (standard current API)
    if builder is None:
        try:
            from ram.models import ram_plus as _b
            builder        = _b
            builder_kwargs = dict(pretrained="recognize-anything-plus-model",
                                  image_size=384, vit="swin_l")
            logger.debug("RAM: using ram.models.ram_plus")
        except (ImportError, AttributeError):
            pass

    # Attempt 3 — plain ram.models.ram
    if builder is None:
        try:
            from ram.models import ram as _b
            builder        = _b
            builder_kwargs = dict(pretrained="ram_swin_large_14m.pth",
                                  image_size=384, vit="swin_l")
            logger.debug("RAM: using ram.models.ram")
        except (ImportError, AttributeError):
            pass

    # Attempt 4 — inspect top-level package for any generic factory
    if builder is None:
        try:
            import ram as _ram_pkg
            for attr in ("get_model", "build_model", "create_model"):
                fn = getattr(_ram_pkg, attr, None)
                if callable(fn):
                    builder        = fn
                    builder_kwargs = dict(pretrained="recognize-anything-plus-model",
                                         image_size=384, vit="swin_l")
                    logger.debug(f"RAM: using ram.{attr}")
                    break
        except ImportError:
            pass

    if builder is None:
        return None, None, {}

    # ── inference helper (optional) ───────────────────────────────────
    infer_fn = None
    try:
        from recognize_anything.utils import inference_ram as _inf
        infer_fn = _inf
        logger.debug("RAM: using recognize_anything.utils.inference_ram")
    except ImportError:
        pass

    return builder, infer_fn, builder_kwargs


_RAM_BUILDER, _RAM_INFER_FN, _RAM_BUILDER_KWARGS = _try_import_ram()


# ──────────────────────────────────────────────────────────────────────────
#  Grounding DINO dtype fix — forward pre-hook approach
#
#  WHY weight-casting doesn't work
#  ─────────────────────────────────
#  Grounding DINO fuses a vision backbone with a BERT text encoder via
#  several cross-attention / projection layers.  At those fusion points,
#  tensors from both branches meet.  If we cast any weights to fp16, the
#  activations arriving from the fp32 BERT branch still land as Float,
#  while the fp16 weight expects Half → "mat1 and mat2 must have the same
#  dtype".  Selectively skipping BERT modules by name is fragile because:
#    1. named_children() is only 1 level deep.
#    2. named_modules() + name-fragment matching misses fusion layers
#       (input_proj, cross_attn, etc.) that receive BERT activations but
#       whose names don't contain "bert".
#
#  ROBUST FIX — don't touch weights, patch activations at runtime
#  ───────────────────────────────────────────────────────────────
#  Register a forward pre-hook on every nn.Linear and nn.Conv2d.
#  The hook casts the incoming activation to match the layer's own
#  weight dtype.  This is:
#    • Zero-overhead when dtypes already match (no-op cast).
#    • Architecture-agnostic — works for any GDino fork.
#    • Side-effect-free — model weights are never modified.
#
#  The entire model stays in fp32; the hooks handle all internal
#  fp32↔fp16 boundaries transparently.
# ──────────────────────────────────────────────────────────────────────────

def _register_gdino_dtype_hooks(model: torch.nn.Module) -> list:
    """
    Register forward pre-hooks on all Linear and Conv2d layers so that
    input activations are cast to match the layer's weight dtype at
    runtime.  Returns hook handles — call handle.remove() to clean up.
    """
    handles = []

    def _make_hook(module):
        def _hook(mod, args):
            if not args:
                return args
            inp = args[0]
            if isinstance(inp, torch.Tensor) and inp.dtype != mod.weight.dtype:
                inp = inp.to(dtype=mod.weight.dtype)
            return (inp,) + args[1:]
        return _hook

    for _, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            h = module.register_forward_pre_hook(_make_hook(module))
            handles.append(h)

    logger.debug(
        f"GDino dtype hooks registered on {len(handles)} Linear/Conv2d modules."
    )
    return handles


class SegmentationModule:
    """
    Implements the Contextual Component Clustering (C3) pipeline:
      1. Recognize Anything Model (RAM) → content tags
      2. Grounding DINO → bounding boxes per tag
      3. SAM ViT-H → instance masks from boxes
      4. K-means clustering → refine mask granularity
    """

    MAX_CLUSTERS     = 8
    FULL_IMAGE_GAMMA = 0.90

    def __init__(self, config: dict, memory_manager):
        self.config = config
        self.mm     = memory_manager
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._ram_model       = None
        self._gdino_model     = None
        self._gdino_hooks     = []   # dtype-fix hook handles
        self._sam_predictor   = None
        self._load_models()

    # ------------------------------------------------------------------ #
    #  Model loading                                                       #
    # ------------------------------------------------------------------ #

    def _load_models(self):
        with self.mm.model_context("RAM"):
            self._load_ram()
        with self.mm.model_context("Grounding DINO"):
            self._load_gdino()
        with self.mm.model_context("SAM ViT-H"):
            self._load_sam()

    def _load_ram(self):
        if _RAM_BUILDER is None:
            # INFO not WARNING — the pipeline degrades gracefully without RAM.
            logger.info(
                "RAM package not found (no compatible entry-point detected). "
                "Segmentation will rely on category_hint text only. "
                "Install 'recognize-anything' to enable RAM tagging."
            )
            return
        try:
            # v4.9.3: Resolve pretrained path — try local file first,
            # then fall back to HuggingFace download.
            import os, glob
            kwargs = dict(_RAM_BUILDER_KWARGS)
            # 1. Environment variable override
            env_ckpt = os.environ.get('RAM_CHECKPOINT', '')
            # 2. Auto-search for .pth files in common locations
            search_dirs = [
                '.',
                os.path.join(os.path.dirname(__file__), '..', '..'),
                os.path.expanduser('~/.cache/ram'),
                'recognize-anything',
                'recognize-anything/checkpoints',
            ]
            _pth_patterns = ['ram_plus*.pth', 'recognize*.pth', '*ram*.pth']
            local_ckpt = env_ckpt
            if not local_ckpt:
                for d in search_dirs:
                    for pat in _pth_patterns:
                        hits = glob.glob(os.path.join(d, pat))
                        if hits:
                            local_ckpt = hits[0]
                            break
                    if local_ckpt:
                        break
            if local_ckpt:
                kwargs['pretrained'] = local_ckpt
                logger.info(f'RAM: using local checkpoint: {local_ckpt}')
            else:
                logger.info(
                    'RAM: no local checkpoint found, attempting HuggingFace download.\n'
                    '  Download manually with:\n'
                    '  wget https://huggingface.co/xinyu1205/recognize_anything_plus_model'
                    '/resolve/main/ram_plus_swin_large_14m.pth'
                )
            self._ram_model = (
                _RAM_BUILDER(**kwargs)
                .to(self.device).half().eval()
            )
            logger.info('RAM loaded successfully.')
        except Exception as e:
            logger.info(
                f'RAM model instantiation failed ({e}). '
                'Continuing without RAM — tags will be empty.\n'
                '  To fix: download ram_plus_swin_large_14m.pth and set\n'
                '  RAM_CHECKPOINT=/path/to/ram_plus_swin_large_14m.pth'
            )
            self._ram_model = None

    def _load_gdino(self):
        try:
            from groundingdino.util.inference import load_model

            # Load in fp32 — NEVER call .half() on the whole model.
            # The dtype pre-hooks registered below handle all internal
            # fp32/fp16 boundaries at runtime without touching weights.
            self._gdino_model = (
                load_model(
                    self.config["grounding_dino"]["config"],
                    self.config["grounding_dino"]["checkpoint"],
                )
                .to(self.device)
                .float()
                .eval()
            )

            # Register dtype-normalising hooks on every Linear / Conv2d.
            self._gdino_hooks = _register_gdino_dtype_hooks(self._gdino_model)

            logger.info("Grounding DINO loaded.")
        except Exception as e:
            logger.warning(f"Grounding DINO unavailable ({e}).")
            self._gdino_model = None

    def _load_sam(self):
        try:
            from segment_anything import sam_model_registry, SamPredictor
            sam = sam_model_registry[self.config["sam"]["variant"]](
                checkpoint=self.config["sam"]["checkpoint"]
            ).to(self.device)
            if self.config["sam"]["precision"] == "fp16":
                sam = sam.half()
            self._sam_predictor = SamPredictor(sam)
            logger.info("SAM ViT-H loaded.")
        except Exception as e:
            logger.warning(f"SAM unavailable ({e}).")
            self._sam_predictor = None

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def segment(self, image: np.ndarray, category_hint: str = None):
        """
        Full C3 segmentation pipeline.

        Parameters
        ----------
        image         : np.ndarray  H×W×3, uint8, RGB
        category_hint : str  optional extra text hint

        Returns
        -------
        masks   : list[np.ndarray]  bool H×W
        labels  : list[str]
        scores  : list[float]  detection confidence
        """
        h, w = image.shape[:2]

        tags = self._get_tags(image)
        if category_hint:
            tags = f"{tags} . {category_hint}" if tags else category_hint

        raw_masks, raw_labels, raw_scores = self._grounded_sam(image, tags)

        if len(raw_masks) == 0:
            return [np.ones((h, w), dtype=bool)], ["object"], [1.0]

        if len(raw_masks) == 1:
            if raw_masks[0].sum() / (h * w) > self.FULL_IMAGE_GAMMA:
                return [raw_masks[0]], [raw_labels[0]], [raw_scores[0]]

        return self._refine_with_clustering(
            image, raw_masks, raw_labels, raw_scores
        )

    def count_objects(
        self, image: np.ndarray, text_query: str,
        box_threshold: float = 0.20, text_threshold: float = 0.20,
    ) -> int:
        """
        Count objects matching text_query using GroundingDINO only (no SAM).

        Much faster than full segment() because it skips SAM mask generation.
        Used for counting pushpins ("pushpin") and screw_bag components.

        Parameters
        ----------
        image          : H×W×3 uint8 RGB
        text_query     : text prompt, e.g. "pushpin" or "screw . nut . washer"
        box_threshold  : minimum box confidence to count (default 0.20)
        text_threshold : minimum phrase confidence (default 0.20)

        Returns
        -------
        int: number of detected objects (0 if GDINO unavailable)
        """
        if self._gdino_model is None:
            return 0
        try:
            from groundingdino.util.inference import predict
            import torchvision.transforms as T
            from PIL import Image as _PIL

            transform = T.Compose([
                T.Resize((800, 800)),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            img_t = transform(_PIL.fromarray(image)).to(self.device)
            with torch.cuda.amp.autocast(enabled=False), torch.no_grad():
                boxes, logits, phrases = predict(
                    model=self._gdino_model,
                    image=img_t,
                    caption=text_query,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold,
                )
            return int(len(boxes)) if boxes is not None else 0
        except Exception as e:
            logger.debug(f"count_objects({text_query!r}): {e}")
            return 0

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _get_tags(self, image: np.ndarray) -> str:
        if self._ram_model is None:
            return "object"
        try:
            pil   = Image.fromarray(image).resize((384, 384))
            img_t = (
                torch.tensor(np.array(pil) / 255.0, dtype=torch.float16)
                .permute(2, 0, 1).unsqueeze(0).to(self.device)
            )
            if _RAM_INFER_FN is not None:
                with torch.no_grad():
                    tags = _RAM_INFER_FN(img_t, self._ram_model)
            else:
                with torch.no_grad():
                    res  = self._ram_model.generate_tag(img_t)
                    tags = res[0] if isinstance(res, (list, tuple)) else res
            return tags if isinstance(tags, str) else " . ".join(tags)
        except Exception as e:
            logger.warning(f"RAM inference failed: {e}")
            return "object"

    def _grounded_sam(self, image: np.ndarray, text_prompt: str):
        if self._gdino_model is None or self._sam_predictor is None:
            return self._fallback_segment(image)

        try:
            from groundingdino.util.inference import predict
            import torchvision.transforms as T

            transform = T.Compose([
                T.Resize((800, 800)),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
            ])
            # fp32 input — the pre-hooks cast activations internally as needed.
            # Disable autocast entirely to prevent silent fp16 coercion.
            img_t = transform(Image.fromarray(image)).to(self.device)  # float32

            with torch.cuda.amp.autocast(enabled=False), torch.no_grad():
                boxes, logits, phrases = predict(
                    model=self._gdino_model,
                    image=img_t,
                    caption=text_prompt,
                    box_threshold=self.config["grounding_dino"]["box_threshold"],
                    text_threshold=self.config["grounding_dino"]["text_threshold"],
                )

            if boxes is None or len(boxes) == 0:
                return self._fallback_segment(image)

            masks  = self._sam_from_boxes(image, boxes)
            labels = list(phrases)
            scores = (
                logits.cpu().numpy().tolist()
                if hasattr(logits, "cpu") else [1.0] * len(masks)
            )
            return masks, labels, scores

        except Exception as e:
            logger.warning(f"Grounded SAM failed: {e}")
            return self._fallback_segment(image)

    def _sam_from_boxes(self, image: np.ndarray, boxes):
        self._sam_predictor.set_image(image)
        h, w      = image.shape[:2]
        masks_out = []
        boxes_np  = boxes.cpu().numpy() if hasattr(boxes, "cpu") else boxes

        for box in boxes_np:
            if len(box) == 4:
                cx, cy, bw, bh = box
                x1 = int((cx - bw / 2) * w);  y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w);  y2 = int((cy + bh / 2) * h)
                box_xyxy = np.array([[x1, y1, x2, y2]])
            else:
                box_xyxy = box.reshape(1, -1)

            try:
                # Disable autocast so SAM runs in its native dtype (fp32
                # or fp16 depending on how it was loaded) without silent
                # coercion — mirrors the approach used for Grounding DINO.
                with torch.cuda.amp.autocast(enabled=False), torch.no_grad():
                    mask, _, _ = self._sam_predictor.predict(
                        box=box_xyxy, multimask_output=False,
                    )
                masks_out.append(mask[0].astype(bool))
            except Exception:
                masks_out.append(np.zeros((h, w), dtype=bool))

        return masks_out

    def _refine_with_clustering(self, image, masks, labels, scores):
        n = len(masks)
        k = min(n, self.MAX_CLUSTERS)
        if k <= 1:
            return masks, labels, scores

        features = np.array([self._mask_feature(image, m) for m in masks])

        # Clamp k to the number of actually distinct feature rows to avoid
        # sklearn ConvergenceWarning: "Number of distinct clusters found
        # smaller than n_clusters".
        n_distinct = len(np.unique(features, axis=0))
        k = min(k, n_distinct)
        if k <= 1:
            return masks, labels, scores

        try:
            km          = KMeans(n_clusters=k, n_init=10, random_state=42)
            cluster_ids = km.fit_predict(features)
        except Exception:
            return masks, labels, scores

        merged_masks, merged_labels, merged_scores = [], [], []
        for c in range(k):
            idxs = np.where(cluster_ids == c)[0]
            if len(idxs) == 0:
                continue
            combined = np.zeros_like(masks[0])
            for i in idxs:
                combined |= masks[i]
            merged_masks.append(combined)
            merged_labels.append(labels[idxs[0]])
            merged_scores.append(float(np.mean([scores[i] for i in idxs])))

        return merged_masks, merged_labels, merged_scores

    def _mask_feature(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        masked = image[mask] if mask.any() else image.reshape(-1, 3)
        colour = masked.mean(axis=0) / 255.0
        ys, xs = np.where(mask) if mask.any() else (
            np.array([image.shape[0] / 2]),
            np.array([image.shape[1] / 2]),
        )
        pos  = np.array([xs.mean() / image.shape[1], ys.mean() / image.shape[0]])
        area = np.array([mask.sum() / mask.size])
        return np.concatenate([colour, pos, area])   # 6-dim

    def _fallback_segment(self, image: np.ndarray):
        h, w = image.shape[:2]
        return [np.ones((h, w), dtype=bool)], ["object"], [1.0]