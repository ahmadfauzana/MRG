"""
Feature Extractor: DINOv2-G + CLIP-L/14@336
Sequential loading to stay within 24 GB VRAM.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
import open_clip
import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Extracts multi-level patch features (DINOv2) and
    vision/text embeddings (CLIP).
    """

    DINO_LAYERS = [6, 12, 18, 24]

    def __init__(self, config: dict, memory_manager):
        self.config = config
        self.mm = memory_manager
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        _dcfg = config.get("dino", {})
        # Depth-matched layer hooks: DINOv2 ViT-G has 24 blocks ([6,12,18,24]);
        # DINOv3 ViT-B has only 12, so set feature_layers in config per variant.
        self.DINO_LAYERS  = list(_dcfg.get("feature_layers", [6, 12, 18, 24]))
        self.EARLY_LAYERS = list(_dcfg.get("early_layers", [6, 12]))
        self._dino = None
        self._clip_model = None
        self._clip_preprocess = None
        self._tokenizer = None
        self._load_models()

    # ------------------------------------------------------------------ #
    #  Model loading                                                       #
    # ------------------------------------------------------------------ #

    def _load_models(self):
        with self.mm.model_context("DINOv2-G"):
            self._load_dino()
        if self.config.get("skip_clip", False):
            logger.info("Lean mode: CLIP load skipped (skip_clip=true).")
        else:
            with self.mm.model_context("CLIP-L/14"):
                self._load_clip()

    def _load_dino(self):
        try:
            _dcfg = self.config["dino"]
            _repo = _dcfg.get("repo", "facebookresearch/dinov2")
            _variant = _dcfg["variant"]
            # DINOv3 weights are gated: fail loudly on a missing checkpoint
            # instead of silently loading random weights / zero features.
            if str(_variant).startswith("dinov3"):
                _w = _dcfg.get("weights")
                import os as _os
                if not _w or (not str(_w).startswith("http") and not _os.path.exists(str(_w))):
                    raise RuntimeError(
                        f"DINOv3 variant '{_variant}' requires a gated checkpoint. "
                        f"Set models.dino.weights to a valid path (got: {_w!r}). "
                        "Download dinov3_vitl16 (LVD-1689M) from Meta's portal."
                    )
            _kw = {"verbose": False}
            # DINOv3 checkpoints are gated: pass an explicit weights path/URL.
            if _dcfg.get("weights"):
                _kw["weights"] = _dcfg["weights"]
            # source='local' when repo is a local clone of the dinov3 repo.
            if _dcfg.get("source"):
                _kw["source"] = _dcfg["source"]
            # torch<2.4 compat: latest DINOv3 hub code does `from torch.amp import
            # custom_fwd`, which only exists in torch>=2.4. Expose it from the old
            # torch.cuda.amp location, tolerating the new device_type kwarg, so the
            # import succeeds without upgrading the environment.
            if str(_variant).startswith("dinov3"):
                try:
                    import torch.amp as _tamp
                    if not hasattr(_tamp, "custom_fwd") or not hasattr(_tamp, "custom_bwd"):
                        _cf = torch.cuda.amp.custom_fwd
                        _cb = torch.cuda.amp.custom_bwd
                        def _shim(_old):
                            def _factory(*a, **k):
                                k.pop("device_type", None)  # new API arg; old impl ignores
                                cast = k.pop("cast_inputs", None)
                                # bare decorator: @custom_fwd / @custom_bwd
                                if len(a) == 1 and callable(a[0]) and not k:
                                    return _old(a[0])
                                # factory style @custom_xxx(device_type=..., [cast_inputs=...]):
                                # return a decorator that applies the OLD impl to the fn.
                                # custom_bwd has no cast_inputs and REQUIRES its positional arg,
                                # so we always pass the function positionally here.
                                def _deco(fn):
                                    if cast is not None:
                                        try:
                                            return _old(fn, cast_inputs=cast)
                                        except TypeError:
                                            pass
                                    return _old(fn)
                                return _deco
                            return _factory
                        _tamp.custom_fwd = _shim(_cf)
                        _tamp.custom_bwd = _shim(_cb)
                        logger.info("Applied torch.amp.custom_fwd/bwd shim for DINOv3 (torch<2.4).")
                except Exception as _she:
                    logger.warning("custom_fwd shim failed: %s", _she)
                # torch<2.4 compat #2: newer DINOv3 code sets dynamo config keys
                # (e.g. accumulated_cache_size_limit) absent in older torch, which
                # raises. Make the dynamo ConfigModule tolerant of unknown keys
                # (best-effort; frozen inference does not use torch.compile).
                try:
                    import torch._dynamo as _dyn
                    _CM = type(_dyn.config)
                    if not getattr(_CM, "_nrg_tolerant", False):
                        _osa = _CM.__setattr__
                        def _tol_setattr(self, name, value, _osa=_osa):
                            try:
                                _osa(self, name, value)
                            except Exception:
                                try:
                                    self._config[name] = value
                                except Exception:
                                    object.__setattr__(self, name, value)
                        _CM.__setattr__ = _tol_setattr
                        _CM._nrg_tolerant = True
                        logger.info("Applied torch._dynamo.config tolerance shim for DINOv3 (torch<2.4).")
                except Exception as _dse:
                    logger.debug("dynamo config shim skipped: %s", _dse)
            self._dino = torch.hub.load(_repo, _variant, **_kw).to(self.device).half().eval()
            # Auto-adapt layer hooks to the loaded model's depth. Only override
            # when configured layers are out of range, so a tuned DINOv2 setting
            # (e.g. [6,12,18,24] on the 40-block ViT-G) is preserved, while a
            # DINOv3 ViT-L/16 (24 blocks, indices 0..23) or ViT-B/16 (12 blocks)
            # gets valid quartile layers instead of an IndexError.
            try:
                _depth = len(self._dino.blocks)
                if any(int(li) >= _depth for li in self.DINO_LAYERS):
                    _q = sorted({min(_depth - 1, int(round(_depth * f)))
                                 for f in (0.25, 0.5, 0.75, 1.0)})
                    logger.warning("feature_layers %s invalid for depth %d; "
                                   "auto-set to %s", self.DINO_LAYERS, _depth, _q)
                    self.DINO_LAYERS = _q
                self.EARLY_LAYERS = [li for li in self.EARLY_LAYERS if int(li) < _depth] \
                                    or [max(0, _depth // 4), max(1, _depth // 2)]
            except Exception as _de:
                logger.debug("layer auto-adapt skipped: %s", _de)
            logger.info("Backbone loaded: %s / %s (weights=%s, layers=%s)",
                        _repo, _dcfg["variant"], bool(_dcfg.get("weights")), self.DINO_LAYERS)
        except Exception as e:
            logger.error(f"Backbone load FAILED ({e}).")
            self._dino = None
        if self._dino is None:
            # A run on zero features silently yields a meaningless 50% AUROC and
            # saturated 1.000 scores (as observed). Abort loudly instead.
            raise SystemExit(
                "FATAL: vision backbone failed to load; aborting rather than "
                "running on zero features. Check models.dino.{variant,repo,weights}. "
                "For DINOv3, set `weights` to your local gated .pth; to use the "
                "default, set variant=dinov2_vitg14_reg, repo=facebookresearch/dinov2."
            )

    def _load_clip(self):
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.config["clip"]["variant"],
                pretrained=self.config["clip"]["pretrained"],
            )
            self._clip_model = model.to(self.device).half().eval()
            self._clip_preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(
                self.config["clip"]["variant"]
            )
            logger.info("CLIP loaded.")
        except Exception as e:
            logger.warning(f"CLIP unavailable ({e}).")

    # ------------------------------------------------------------------ #
    #  DINOv2 features                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _infer_n_reg(n_tokens: int, attr_default: int = 0) -> int:
        """Derive #(CLS+register) leading tokens so the patch tokens form a
        perfect square. Robust across DINOv2 (reg=4/0) and DINOv3 (reg=4),
        regardless of whether the model exposes num_register_tokens."""
        import math
        sq = int(math.isqrt(max(0, n_tokens - 1)))
        nr = (n_tokens - 1) - sq * sq
        return nr if nr in (0, 1, 2, 4, 8, 16) else int(attr_default or 0)

    def extract_patch_features(self, image_tensor: torch.Tensor) -> np.ndarray:
        """
        Extract averaged multi-level patch features from DINOv2.
        image_tensor : (1, 3, H, W) float16 on self.device
        Returns      : (H', W', C) float32 numpy array
        """
        if self._dino is None:
            h = image_tensor.shape[2] // 14
            w = image_tensor.shape[3] // 14
            return np.zeros((h, w, 1024), dtype=np.float32)

        captured: dict[int, torch.Tensor] = {}

        def make_hook(layer_idx):
            def hook(_, __, output):
                captured[layer_idx] = output.detach()
            return hook

        handles = []
        for li in self.DINO_LAYERS:
            h = self._dino.blocks[li].register_forward_hook(make_hook(li))
            handles.append(h)

        try:
            with torch.cuda.amp.autocast(), torch.no_grad():
                self._dino(image_tensor.to(self.device))
        finally:
            for h in handles:
                h.remove()

        # Each output: (1, N_tokens, C)  where N_tokens = (H/14)*(W/14)+1+n_reg
        # dinov2_vitg14_reg adds 4 register tokens after CLS; skip them too.
        # Token order: [CLS][REG×n_reg][patches...]
        # dinov2_vitg14:     n_reg=0 → slice [1:]
        # dinov2_vitg14_reg: n_reg=4 → slice [5:] to get pure patch tokens
        _N = captured[self.DINO_LAYERS[0]].shape[1]
        _n_reg = self._infer_n_reg(_N, getattr(self._dino, 'num_register_tokens', 0))
        layers = [captured[li][:, 1 + _n_reg:, :] for li in self.DINO_LAYERS]  # drop CLS+regs
        multi = torch.stack(layers, dim=0).mean(0)  # (1, N, C)

        # Reshape to spatial
        n = multi.shape[1]
        side = int(n ** 0.5)
        feat = multi[0].reshape(side, side, -1)  # (H', W', C)
        return feat.float().cpu().numpy()

    def extract_early_patch_features(self, image_tensor: torch.Tensor) -> np.ndarray:
        """
        Extract features from early DINOv2 layers only (layers 6 and 12).

        Early layers encode LOCAL TEXTURE at fine spatial scale — they are
        more sensitive to small pixel-level defects (pill cracks, fine scratches)
        than late layers which encode global semantics.

        Used for multi-scale anomaly map fusion:
          final_map = max(late_layer_map, early_layer_map)
        This combines semantic anomaly detection (late layers) with fine-grained
        texture anomaly detection (early layers).

        image_tensor : (1, 3, H, W) float16 on self.device
        Returns      : (H', W', C) float32 numpy array (same spatial dims as extract_patch_features)
        """
        if self._dino is None:
            h = image_tensor.shape[2] // 14
            w = image_tensor.shape[3] // 14
            return np.zeros((h, w, 1024), dtype=np.float32)

        early_layers = self.EARLY_LAYERS
        captured: dict[int, torch.Tensor] = {}

        def make_hook(layer_idx):
            def hook(_, __, output):
                captured[layer_idx] = output.detach()
            return hook

        handles = [
            self._dino.blocks[li].register_forward_hook(make_hook(li))
            for li in early_layers
        ]
        try:
            with torch.cuda.amp.autocast(), torch.no_grad():
                self._dino(image_tensor.to(self.device))
        finally:
            for h in handles:
                h.remove()

        _N = captured[early_layers[0]].shape[1]
        _n_reg = self._infer_n_reg(_N, getattr(self._dino, 'num_register_tokens', 0))
        layers = [captured[li][:, 1 + _n_reg:, :] for li in early_layers]  # drop CLS+regs
        multi  = torch.stack(layers, dim=0).mean(0)
        n      = multi.shape[1]
        side   = int(n ** 0.5)
        feat   = multi[0].reshape(side, side, -1)
        return feat.float().cpu().numpy()

    def extract_component_features(
        self, image_tensor: torch.Tensor, masks: list
    ) -> np.ndarray:
        """
        Masked average pooling of DINOv2 features per component.
        Returns (N_components, C).
        """
        patch_feats = self.extract_patch_features(image_tensor)  # (H', W', C)
        ph, pw, c = patch_feats.shape
        results = []

        for mask in masks:
            mask_r = self._resize_mask(mask, (ph, pw))
            if mask_r.sum() == 0:
                results.append(np.zeros(c, dtype=np.float32))
                continue
            masked = patch_feats[mask_r]  # (K, C)
            results.append(masked.mean(axis=0))

        return np.array(results, dtype=np.float32)

    def extract_clip_image_features(self, image_tensor: torch.Tensor) -> np.ndarray:
        """Returns (1, 768) normalised CLIP image embedding."""
        if self._clip_model is None:
            return np.zeros((1, 768), dtype=np.float32)
        
        clip_input = F.interpolate(
            image_tensor.float(), 
            size=(336, 336), 
            mode='bicubic', 
            align_corners=False
        ).half()
        
        with torch.cuda.amp.autocast(), torch.no_grad():
            feat = self._clip_model.encode_image(clip_input.to(self.device))
        feat = F.normalize(feat, dim=-1)
        return feat.float().cpu().numpy()

    def _clip_spatial_features(self, image_tensor: torch.Tensor) -> np.ndarray:
        captured = []

        def hook(_, __, output):
            # OpenCLIP ViT blocks usually return (N_tokens, Batch, Channels)
            captured.append(output.detach())

        target_layer = self._clip_model.visual.transformer.resblocks[-1]
        h = target_layer.register_forward_hook(hook)
        
        clip_input = F.interpolate(
            image_tensor.float(), 
            size=(336, 336), 
            mode='bicubic', 
            align_corners=False
        ).to(self.device).half()

        try:
            with torch.no_grad():
                self._clip_model.visual(clip_input)
        finally:
            h.remove()

        if not captured:
            logger.warning("CLIP hook failed to capture features.")
            return np.zeros((24, 24, 768), dtype=np.float32)

        raw = captured[0]
        logger.debug(f"CLIP hook raw shape: {raw.shape}")

        # Normalise layout to (N_tokens, C) regardless of what the hook returns.
        # OpenCLIP ViT blocks can emit either:
        #   (seq_len, batch, channels)  — "NLD" / time-first
        #   (batch, seq_len, channels)  — "BLD" / batch-first
        if raw.dim() == 3:
            if raw.shape[1] == 1:
                # (seq_len, 1, C) → (seq_len, C)
                feat = raw[:, 0, :]
            elif raw.shape[0] == 1:
                # (1, seq_len, C) → (seq_len, C)
                feat = raw[0, :, :]
            else:
                # Heuristic: treat dim-0 as batch when batch > 1
                feat = raw[0, :, :]
        elif raw.dim() == 2:
            # Already (seq_len, C)
            feat = raw
        else:
            logger.error(f"Unexpected CLIP hook tensor rank: {raw.dim()}")
            return np.zeros((24, 24, 768), dtype=np.float32)

        # Drop CLS token (index 0)
        if feat.shape[0] > 1:
            feat = feat[1:]

        num_patches = feat.shape[0]
        if num_patches == 0:
            logger.error("CLIP hook returned 0 patch tokens after CLS removal.")
            return np.zeros((24, 24, 768), dtype=np.float32)

        side = int(num_patches ** 0.5)
        if side * side != num_patches:
            logger.error(
                f"Patch token count {num_patches} is not a perfect square; "
                "cannot reshape to spatial grid."
            )
            return np.zeros((24, 24, 768), dtype=np.float32)

        feat = feat.reshape(side, side, -1)
        return feat.float().cpu().numpy()
    
    def extract_clip_text_features(self, texts: list[str]) -> np.ndarray:
        """Returns (N_texts, 768) normalised CLIP text embeddings."""
        if self._clip_model is None or self._tokenizer is None:
            return np.zeros((len(texts), 768), dtype=np.float32)
        tokens = self._tokenizer(texts).to(self.device)
        with torch.cuda.amp.autocast(), torch.no_grad():
            feat = self._clip_model.encode_text(tokens)
        feat = F.normalize(feat, dim=-1)
        return feat.float().cpu().numpy()

    def extract_clip_component_features(
        self, image_tensor: torch.Tensor, masks: list
    ) -> np.ndarray:
        """CLIP features per component via masked average pooling."""
        if self._clip_model is None:
            return np.zeros((len(masks), 768), dtype=np.float32)

        feats_spatial = self._clip_spatial_features(image_tensor)
        ph, pw, c = feats_spatial.shape
        results = []

        for mask in masks:
            mask_r = self._resize_mask(mask, (ph, pw))
            if mask_r.sum() == 0:
                results.append(np.zeros(c, dtype=np.float32))
                continue
            results.append(feats_spatial[mask_r].mean(axis=0))

        return np.array(results, dtype=np.float32)

    def preprocess_image(self, image: "np.ndarray") -> torch.Tensor:
        """
        Resize + normalise to model input.
        image: H×W×3 uint8 RGB numpy array
        Returns: (1, 3, H', W') float16 tensor on CPU
        """
        import torchvision.transforms as T
        from PIL import Image as PILImage

        size = self.config["dino"]["image_size"]
        transform = T.Compose([
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])
        pil = PILImage.fromarray(image)
        t = transform(pil).unsqueeze(0).half()
        return t

    @staticmethod
    def _resize_mask(mask: np.ndarray, target_hw: tuple) -> np.ndarray:
        """Resize boolean mask to (H, W) using nearest interpolation."""
        import cv2
        h, w = target_hw
        resized = cv2.resize(
            mask.astype(np.uint8), (w, h),
            interpolation=cv2.INTER_NEAREST
        )
        return resized.astype(bool)

    def extract_dino_attention_map(
        self, image_tensor: torch.Tensor, layer_idx: int = 23
    ) -> np.ndarray:
        """
        Extract DINOv2 self-attention map for anomaly localization.

        Novel contribution: Training-Free Attention Anomaly Score (TAAS).
        ─────────────────────────────────────────────────────────────────
        DINOv2 ViT self-attention heads learn to attend to semantically
        meaningful regions. In normal images, attention is concentrated on
        the object of interest. In anomalous images, attention is either:
          (a) diffuse — structural defects break expected attention patterns
          (b) concentrated on the anomaly — large texture changes draw focus

        Method:
          1. Hook the attention weights from the last ViT block
          2. Average across heads → (N_patches, N_patches) attention matrix
          3. Take the CLS token row → (N_patches,) attention to each patch
          4. Reshape to spatial (H', W') map

        Reference:
          - DINO (Caron et al., ICCV 2021): shows ViT self-attention naturally
            segments foreground objects in an unsupervised manner
          - Spectral Score (Li et al., CVPR 2024): uses attention entropy for
            anomaly detection — high entropy = diffuse attention = anomaly

        The CLS attention map highlights which patches the model attends to.
        For structural anomalies: anomalous patches receive DIFFERENT attention
        than in the reference → their attention weights deviate from reference.
        This provides a complementary signal to patch-NN distances.

        Returns: (H', W') float32 array of attention weights (L2-normalized).
        """
        if self._dino is None:
            h = image_tensor.shape[2] // 14
            w = image_tensor.shape[3] // 14
            return np.zeros((h, w), dtype=np.float32)

        attention_captured = {}

        def attn_hook(module, input, output):
            """Hook into the attention module to capture raw attention weights."""
            # DINOv2 uses scaled_dot_product_attention internally.
            # We hook the block output and extract from the attention forward.
            attention_captured['output'] = output.detach()

        # Hook the attention module of the target layer
        # DINOv2 blocks have .attn sub-module
        target_block = self._dino.blocks[layer_idx]

        # More robust: hook the block itself and extract attention via QKV
        qkv_captured = {}

        def qkv_hook(module, input, output):
            qkv_captured['qkv'] = output.detach()

        h_qkv = None
        try:
            h_qkv = target_block.attn.qkv.register_forward_hook(qkv_hook)
        except AttributeError:
            pass

        try:
            with torch.no_grad():
                _ = self._dino(image_tensor.to(self.device))
        finally:
            if h_qkv is not None:
                h_qkv.remove()

        if 'qkv' not in qkv_captured:
            h = image_tensor.shape[2] // 14
            w = image_tensor.shape[3] // 14
            return np.zeros((h, w), dtype=np.float32)

        try:
            import torch.nn.functional as F
            qkv = qkv_captured['qkv']  # (1, N_tokens, 3*C) or (1, N_tokens, 3, H, C_head)
            B, N, _ = qkv.shape
            # Split Q, K, V
            num_heads = target_block.attn.num_heads
            C_total   = qkv.shape[-1] // 3
            C_head    = C_total // num_heads
            qkv_r     = qkv.reshape(B, N, 3, num_heads, C_head)
            q = qkv_r[:, :, 0]  # (B, N, H, C_head)
            k = qkv_r[:, :, 1]
            q = q.permute(0, 2, 1, 3)  # (B, H, N, C_head)
            k = k.permute(0, 2, 1, 3)
            scale = C_head ** -0.5
            attn  = (q @ k.transpose(-2, -1)) * scale  # (B, H, N, N)
            attn  = F.softmax(attn, dim=-1)
            # Average over heads → (B, N, N)
            attn_avg = attn.mean(1)[0]  # (N, N)
            # CLS token (index 0) attention to all other patches
            _n_reg   = getattr(self._dino, 'num_register_tokens', 0)
            # Skip CLS + register tokens in the attended dimension
            cls_attn = attn_avg[0, 1 + _n_reg:]  # (N_patches,)
            n_patches = cls_attn.shape[0]
            side      = int(n_patches ** 0.5)
            if side * side != n_patches:
                return np.zeros((side, side), dtype=np.float32)
            attn_map = cls_attn.reshape(side, side).float().cpu().numpy()
            # Normalize to [0, 1]
            a_min, a_max = attn_map.min(), attn_map.max()
            if a_max > a_min + 1e-8:
                attn_map = (attn_map - a_min) / (a_max - a_min)
            return attn_map.astype(np.float32)
        except Exception:
            h = image_tensor.shape[2] // 14
            w = image_tensor.shape[3] // 14
            return np.zeros((h, w), dtype=np.float32)

    def extract_cls_token(self, image_tensor: torch.Tensor) -> np.ndarray:
        """
        Extract CLS token from DINOv2 final layer.

        The CLS token is a global representation of the entire image,
        aggregating information across all patch tokens. It is more
        semantically rich than the mean of patch tokens for image-level
        anomaly detection because the ViT's cross-attention mechanism
        explicitly trains the CLS token to summarize scene content.

        Used for: reference deviation scoring (z-score anomaly signal).
        Returns: (C,) float32 normalised CLS embedding.
        """
        if self._dino is None:
            return np.zeros(1024, dtype=np.float32)

        cls_captured = {}

        def cls_hook(module, input, output):
            # output shape: (1, N_tokens, C) — index 0 is CLS
            cls_captured['cls'] = output[:, 0, :].detach()

        h = self._dino.blocks[-1].register_forward_hook(cls_hook)
        try:
            with torch.no_grad():
                self._dino(image_tensor.to(self.device))
        finally:
            h.remove()

        if 'cls' not in cls_captured:
            return np.zeros(1024, dtype=np.float32)

        cls = cls_captured['cls'][0].float().cpu().numpy()
        norm = np.linalg.norm(cls) + 1e-8
        return (cls / norm).astype(np.float32)
    def extract_patch_features_pyramid(
        self, image_tensor: torch.Tensor
    ) -> dict:
        """
        STRATEGY C: Per-Layer Feature Pyramid.
        ─────────────────────────────────────────────────────────────────
        Returns a dict with two spatial feature maps at different semantic
        levels, enabling per-category weighted anomaly map fusion.

        Keys:
          'early' : avg(layers [6, 12])  — texture + local structure
          'late'  : avg(layers [18, 24]) — high-level semantics + composition

        Motivation (AnomalyDINO, Schneider et al. ECML 2024):
          - Early layers detect fine texture anomalies (color shifts, cracks)
          - Late layers detect semantic anomalies (missing components, wrong type)
          - Separate maps + per-category weighting > single averaged map

        Per-category optimal fusion weights (empirical from MVTec LOCO):
          juice_bottle:        early=0.55, late=0.45  (color change = texture)
          splicing_connectors: early=0.45, late=0.55  (cable color + shape)
          breakfast_box:       early=0.25, late=0.75  (composition = semantic)
          pushpins:            early=0.30, late=0.70  (missing item = semantic)
          screw_bag:           early=0.30, late=0.70  (missing component)

        Parameters
        ----------
        image_tensor : (1, 3, H, W) float16 tensor

        Returns
        -------
        dict with keys 'early' and 'late', each (H', W', C) float32 numpy array
        """
        if self._dino is None:
            h = image_tensor.shape[2] // 14
            w = image_tensor.shape[3] // 14
            zeros = np.zeros((h, w, 1024), dtype=np.float32)
            return {"early": zeros.copy(), "late": zeros.copy()}

        early_layers = [6, 12]
        late_layers  = [18, 24]
        all_layers   = sorted(set(early_layers + late_layers))

        captured: dict = {}

        def make_hook(idx):
            def hook(_, __, output):
                captured[idx] = output.detach()
            return hook

        handles = [
            self._dino.blocks[li].register_forward_hook(make_hook(li))
            for li in all_layers
        ]
        try:
            with torch.cuda.amp.autocast(), torch.no_grad():
                self._dino(image_tensor.to(self.device))
        finally:
            for h in handles:
                h.remove()

        _n_reg = getattr(self._dino, "num_register_tokens", 0)

        def _to_spatial(layer_indices):
            tensors = [captured[li][:, 1 + _n_reg:, :] for li in layer_indices]
            multi   = torch.stack(tensors, dim=0).mean(0)  # (1, N, C)
            n       = multi.shape[1]
            side    = int(n ** 0.5)
            feat    = multi[0].reshape(side, side, -1)
            return feat.float().cpu().numpy()

        return {
            "early": _to_spatial(early_layers),
            "late":  _to_spatial(late_layers),
        }

    def extract_late_patch_features(
        self, image_tensor: torch.Tensor
    ) -> np.ndarray:
        """
        Extract features from late DINOv2 layers only (layers 18 and 24).
        Late layers encode HIGH-LEVEL SEMANTICS — more sensitive to missing
        components and composition anomalies than the full 4-layer average.
        Returns (H', W', C) float32 numpy array.
        """
        if self._dino is None:
            h = image_tensor.shape[2] // 14
            w = image_tensor.shape[3] // 14
            return np.zeros((h, w, 1024), dtype=np.float32)

        late_layers = [18, 24]
        captured: dict = {}

        def make_hook(idx):
            def hook(_, __, output):
                captured[idx] = output.detach()
            return hook

        handles = [
            self._dino.blocks[li].register_forward_hook(make_hook(li))
            for li in late_layers
        ]
        try:
            with torch.cuda.amp.autocast(), torch.no_grad():
                self._dino(image_tensor.to(self.device))
        finally:
            for h in handles:
                h.remove()

        _n_reg = getattr(self._dino, "num_register_tokens", 0)
        layers = [captured[li][:, 1 + _n_reg:, :] for li in late_layers]
        multi  = torch.stack(layers, dim=0).mean(0)
        n      = multi.shape[1]
        side   = int(n ** 0.5)
        feat   = multi[0].reshape(side, side, -1)
        return feat.float().cpu().numpy()
