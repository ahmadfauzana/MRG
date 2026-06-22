"""
claude_vision_scorer.py — CDVQA: Constraint-Driven Visual Question Answering
v4.4 — Robust VQA with adaptive context management and fallback mode.

Root cause of VQA returning 0.0 in v4.3:
─────────────────────────────────────────
LLaVA-1.6 (llava:latest on modern Ollama installs) uses 2880 tokens per image.
With 2 images (ref + query) at num_ctx=4096:
  input = 2880*2 + ~100 = 5860 tokens > 4096 → context overflow
  Ollama returns empty string or truncated non-parseable response
  _parse_yn returns None → n_answered=0 → score() returns 0.0
  All images score 0.0 → AUROC = 50% (random baseline)

Fixes in v4.4:
──────────────
1. num_ctx=8192 default (handles LLaVA-1.5 AND 1.6 with 2 images)
2. Adaptive fallback: if 2-image call returns None/empty, retry with 1 image
3. Batch question strategy: skip [CMP] questions in 1-image fallback mode
4. Explicit debug logging per question to diagnose future failures
5. Increased timeout: 90s for 2-image LLaVA-1.6 inference
"""
from __future__ import annotations

import base64, json, logging, math, os, time, urllib.error, urllib.request
from io import BytesIO
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image as PILImage

logger = logging.getLogger(__name__)

_ANTHROPIC_URL   = "https://api.anthropic.com/v1/messages"
_ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
_TIMEOUT_1IMG    = 60   # 1-image inference timeout
_TIMEOUT_2IMG    = 90   # 2-image inference timeout (LLaVA-1.6 is slow)
_CTX_2IMG        = 8192  # num_ctx for 2-image mode (covers LLaVA-1.6 @ 2880 tok/img)
_CTX_1IMG        = 4096  # num_ctx for 1-image mode

NORMALITY_DEFINITIONS: Dict[str, str] = {
    "breakfast_box": (
        "A breakfast box with five compartments: 2 round fruits (oranges or nectarines), "
        "banana chips, cereals/granola, and nuts/almonds. Each compartment has one food type."
    ),
    "juice_bottle": (
        "A juice bottle filled with orange-colored liquid (orange juice). "
        "Liquid must be orange, fill level 80-100%."
    ),
    "pushpins": (
        "A white plastic tray with exactly 15 pushpins arranged in a regular grid. "
        "Every slot has exactly one upright colored pin; no slots are empty."
    ),
    "screw_bag": (
        "A transparent bag with exactly 6 items: 1 long screw, 1 short screw, "
        "2 hexagonal nuts, 2 flat washers. All item types must be present."
    ),
    "splicing_connectors": (
        "Exactly two identical splicing connectors linked by exactly one cable. "
        "Cable color must match connector lever color. Left-right symmetry."
    ),
}

# 3-tuple: (question, weight, violation_on_yes)
# violation_on_yes=False: YES=normal → NO=violation (normality-phrased)
# violation_on_yes=True:  YES=anomaly → YES=violation (anomaly-phrased)
# [CMP] prefix: comparative questions (used with ref image; skipped in 1-image fallback)
CONSTRAINT_QUESTIONS: Dict[str, List[Tuple[str, float, bool]]] = {
    "breakfast_box": [
        ("Are there round fruits (oranges or nectarines) visible in the box?",           0.90, False),
        ("Does the box have multiple different food compartments, all filled?",           0.80, False),
        ("Is there a variety of food types - both fruits AND dry items (cereals/nuts)?",  0.90, False),
        ("Are all visible sections of the box filled (no obviously empty sections)?",    0.85, False),
        ("[CMP] Does the RIGHT image show the same types of food items as LEFT?",        0.95, False),
        ("[CMP] Are any food types present in LEFT but completely missing from RIGHT?",   0.95, True),
    ],
    "juice_bottle": [
        ("Is the liquid inside the bottle orange in color?",                              1.00, False),
        ("Does the liquid look like orange juice (NOT red, green, yellow, or clear)?",   1.00, False),
        ("Is the bottle at least three-quarters full with liquid?",                      0.80, False),
        ("[CMP] Does the liquid color in RIGHT match the liquid color in LEFT?",          1.00, False),
        ("[CMP] Does the fill level in RIGHT appear similar to the fill level in LEFT?",  0.80, False),
    ],
    "pushpins": [
        # Single-image normality questions (primary — work in both modes)
        ("Do you see a dense grid of colored pushpins filling the white tray?",          0.90, False),
        ("Does the tray appear completely packed with pins (no visible empty spots)?",   0.95, False),
        ("Are ALL pin positions in the tray occupied by a pushpin?",                    0.90, False),
        # Single-image anomaly question (works in both modes)
        ("Are there any obvious EMPTY holes or gaps where a pushpin is missing?",        1.00, True),
        # Comparative questions (only in 2-image mode)
        ("[CMP] Does the RIGHT image appear to have the same number of pins as LEFT?",   0.95, False),
        ("[CMP] Does the RIGHT tray look as densely packed with pins as the LEFT?",      0.90, False),
        ("[CMP] Are there any clearly MISSING pins in RIGHT that are present in LEFT?",  1.00, True),
        ("[CMP] Are there empty white holes in RIGHT that are filled with pins in LEFT?", 0.95, True),
    ],
    "screw_bag": [
        # Single-image normality
        ("Does the bag contain screws of clearly DIFFERENT lengths (both long AND short)?", 0.95, False),
        ("Are there small flat ROUND washers visible in the bag (disc-shaped items)?",   0.90, False),
        ("Are there small HEXAGONAL nuts visible in the bag?",                           0.90, False),
        ("Does the bag contain at least four distinct hardware pieces?",                 0.85, False),
        # Single-image anomaly
        ("Are there any items that appear to be the wrong type (e.g. bolts instead of screws)?", 0.75, True),
        # Comparative
        ("[CMP] Does the RIGHT bag contain the same TYPES of items as the LEFT bag?",   1.00, False),
        ("[CMP] Do both bags appear to have a similar total number of items?",           0.90, False),
        ("[CMP] Are any item types visible in LEFT that are completely absent from RIGHT?", 0.95, True),
    ],
    "splicing_connectors": [
        ("Are there exactly two connector blocks visible (not one, not three)?",          1.00, False),
        ("Is there exactly one cable connecting the two connectors?",                    1.00, False),
        ("Do both connector blocks appear to be the same type and size?",                0.90, False),
        ("Does the cable color match the color of the connector levers?",                1.00, False),
        ("[CMP] Does the cable color in RIGHT match the cable color in LEFT?",            1.00, False),
        ("[CMP] Are there the same number of cables in RIGHT as in LEFT?",                1.00, False),
    ],
}

# Prompt templates
_OLLAMA_PROMPT_SINGLE = (
    "Quality check for {category}. Normal: {norm_def}\n"
    "Question: {question}\n"
    "Look carefully. End with exactly 'Answer: YES' or 'Answer: NO'."
)
_COT_PROMPT_SINGLE = (
    "Quality inspection for: {category}\n"
    "Normal specification: {norm_def}\n\n"
    "Question: {question}\n\n"
    "Step 1 - Observe: What do you see? (1 sentence)\n"
    "Step 2 - Answer: EXACTLY 'Answer: YES' or 'Answer: NO'."
)
_OLLAMA_PROMPT_CMP = (
    "LEFT image = NORMAL {category}. RIGHT image = under inspection.\n"
    "Normal spec: {norm_def}\n"
    "Question about RIGHT (compare to LEFT): {question}\n"
    "End with 'Answer: YES' or 'Answer: NO'."
)
_COT_PROMPT_CMP = (
    "LEFT = NORMAL {category}. RIGHT = image under inspection.\n"
    "Normal spec: {norm_def}\n"
    "Question: {question}\n"
    "Step 1 - LEFT: What is shown? (1 sentence)\n"
    "Step 2 - RIGHT: What is shown? (1 sentence)\n"
    "Step 3 - Answer: EXACTLY 'Answer: YES' or 'Answer: NO'."
)


def _encode_image(image: np.ndarray, max_side: int = 336) -> str:
    pil = PILImage.fromarray(image.astype(np.uint8))
    w, h = pil.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        pil = pil.resize((int(w * s), int(h * s)), PILImage.LANCZOS)
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _parse_yn(text: Optional[str]) -> Optional[bool]:
    if not text or not text.strip():
        return None
    t = text.strip().lower()
    for line in reversed(t.split("\n")):
        line = line.strip()
        if line.startswith("answer:"):
            ans = line[7:].strip()
            if "yes" in ans:
                return True
            if "no" in ans:
                return False
    yes = t.count("yes")
    no  = t.count("no")
    if yes > no:
        return True
    if no > yes:
        return False
    return None


class _Anthropic:
    def __init__(self, key: str):
        self.key = key

    def ask(
        self, b64_images: List[str], prompt: str,
        num_predict: int = 200, num_ctx: int = 4096,
    ) -> Optional[str]:
        content = []
        for b64 in b64_images:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
            })
        content.append({"type": "text", "text": prompt})
        body = json.dumps({
            "model": _ANTHROPIC_MODEL,
            "max_tokens": min(num_predict, 400),
            "messages": [{"role": "user", "content": content}],
        }).encode()
        for i in range(3):
            try:
                req = urllib.request.Request(
                    _ANTHROPIC_URL, data=body,
                    headers={"Content-Type": "application/json",
                             "x-api-key": self.key,
                             "anthropic-version": "2023-06-01"},
                    method="POST",
                )
                timeout = _TIMEOUT_2IMG if len(b64_images) > 1 else _TIMEOUT_1IMG
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    d = json.loads(r.read())
                    for b in d.get("content", []):
                        if b.get("type") == "text":
                            return b["text"]
            except urllib.error.HTTPError as e:
                if e.code == 529 and i < 2:
                    time.sleep(2 ** i)
                    continue
                return None
            except Exception:
                return None
        return None

    @property
    def name(self):
        return "anthropic"


class _Ollama:
    def __init__(self, host: str = "http://localhost:11434", model: str = "llava"):
        self.host  = host.rstrip("/")
        self.model = model

    def ask(
        self, b64_images: List[str], prompt: str,
        num_predict: int = 250, num_ctx: int = 4096,
    ) -> Optional[str]:
        """
        Send prompt + images to Ollama.
        num_ctx is set per-call: 8192 for 2-image (LLaVA-1.6 safe), 4096 for 1-image.
        """
        body = json.dumps({
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": prompt,
                "images": b64_images,
            }],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": num_predict,
                "num_ctx": num_ctx,
            },
        }).encode()
        timeout = _TIMEOUT_2IMG if len(b64_images) > 1 else _TIMEOUT_1IMG
        for i in range(2):
            try:
                req = urllib.request.Request(
                    f"{self.host}/api/chat", data=body,
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    resp = json.loads(r.read()).get("message", {}).get("content", "")
                    return resp if resp else None
            except Exception as e:
                logger.debug(f"Ollama ask attempt {i}: {e}")
                if i == 0:
                    time.sleep(1)
        return None

    def ping(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.host}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=5) as r:
                data   = json.loads(r.read())
                models = [m["name"] for m in data.get("models", [])]
                vis    = [m for m in models
                          if any(v in m.lower()
                                 for v in ["llava", "vision", "bakllava", "moondream",
                                           "minicpm", "qwen-vl", "internvl"])]
                if vis:
                    self.model = vis[0]
                    logger.info(f"  CDVQA Ollama: found vision model '{self.model}'")
                    return True
                logger.warning(f"  CDVQA Ollama: connected but no vision model found. "
                               f"Available: {models[:5]}")
                return False
        except Exception as e:
            logger.debug(f"  CDVQA Ollama ping failed: {e}")
            return False

    @property
    def name(self):
        return f"ollama:{self.model}"


class ClaudeVisionLogicScorer:
    """
    CDVQA v4.4 — Adaptive context management with 1-image fallback.

    Key improvements over v4.3:
    1. Per-call num_ctx: 8192 for 2-image (avoids LLaVA-1.6 overflow), 4096 for 1-image
    2. Adaptive retry: if 2-image call returns None/empty, auto-retry with 1 image only
    3. [CMP] questions skipped in 1-image fallback (they need ref image for comparison)
    4. Extended timeout: 90s for 2-image (LLaVA-1.6 is slow with 2 images)
    5. Explicit per-question debug logging to diagnose silent failures
    """

    def __init__(
        self,
        ollama_host:     str  = "http://localhost:11434",
        ollama_model:    str  = "llava",
        image_max_side:  int  = 336,
        num_predict_vqa: int  = 250,
    ):
        self._category:        Optional[str]                     = None
        self._questions_std:   List[Tuple[str, float, bool]]     = []
        self._questions_cmp:   List[Tuple[str, float, bool]]     = []
        self._norm_def:        str                               = ""
        self._backend:         Optional[object]                  = None
        self._ready:           bool                              = False
        self._cache:           Dict[str, float]                  = {}
        self._call_count:      int                               = 0
        self._fail_count:      int                               = 0  # track failures
        self._ref_b64:         Optional[str]                     = None
        self._has_ref:         bool                              = False
        self._ollama_host      = ollama_host
        self._ollama_model     = ollama_model
        self._image_max_side   = image_max_side
        self._num_predict_vqa  = num_predict_vqa
        self._detect_backend()

    def _detect_backend(self) -> None:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if key:
            self._backend = _Anthropic(key)
            logger.info("  CDVQA backend: Anthropic API")
            return
        ol = _Ollama(self._ollama_host, self._ollama_model)
        if ol.ping():
            self._backend = ol
            logger.info(f"  CDVQA backend: Ollama ({ol.model})")
            return
        logger.warning("  CDVQA: no VLM backend available")

    def setup(self, category: str, normal_images: List[np.ndarray]) -> None:
        self._category = category
        self._norm_def = NORMALITY_DEFINITIONS.get(category, "")
        self._cache.clear()
        self._call_count = 0
        self._fail_count = 0

        all_qs = CONSTRAINT_QUESTIONS.get(category, [])
        self._questions_std = [(q, w, v) for q, w, v in all_qs if not q.startswith("[CMP]")]
        self._questions_cmp = all_qs

        self._ref_b64  = None
        self._has_ref  = False
        if normal_images:
            try:
                self._ref_b64 = _encode_image(normal_images[0], max_side=self._image_max_side)
                self._has_ref = True
            except Exception as e:
                logger.debug(f"  CDVQA: ref encode failed: {e}")

        self._ready = self._backend is not None and bool(self._questions_std)
        if self._ready:
            mode  = "comparative+fallback" if self._has_ref else "single-image"
            n_cmp = sum(1 for q, _, _ in self._questions_cmp if q.startswith("[CMP]"))
            n_inv = sum(1 for _, _, v in all_qs if v)
            logger.info(
                f"  CDVQA ready: {len(self._questions_std)} std + {n_cmp} cmp Qs "
                f"({n_inv} anomaly-phrased), backend={self._backend.name}, mode={mode}"
            )

    def score(self, query_image: np.ndarray) -> float:
        """
        Return anomaly score in [0.05, 0.97].

        Strategy (v4.4 adaptive):
        1. If reference available: try 2-image comparative mode (num_ctx=8192)
        2. If 2-image call fails (empty response): fall back to 1-image + std questions
        3. If 1-image also fails: return 0.0 with debug log
        """
        if not self._ready:
            return 0.0

        cache_key = str(hash(query_image.tobytes()))
        if cache_key in self._cache:
            return self._cache[cache_key]

        query_b64 = _encode_image(query_image, max_side=self._image_max_side)
        is_ollama = isinstance(self._backend, _Ollama)

        # === 2-image comparative mode (preferred) ===
        use_cmp = self._has_ref and self._ref_b64 is not None
        if use_cmp:
            score_val = self._score_comparative(query_b64, is_ollama)
            if score_val is not None:
                self._cache[cache_key] = score_val
                return score_val
            logger.debug(
                f"  CDVQA [{self._category}]: 2-image mode returned None, "
                "falling back to 1-image mode"
            )

        # === 1-image fallback mode ===
        score_val = self._score_single(query_b64, is_ollama)
        if score_val is None:
            self._fail_count += 1
            logger.debug(
                f"  CDVQA [{self._category}]: 1-image fallback also failed "
                f"(fail_count={self._fail_count})"
            )
            self._cache[cache_key] = 0.0
            return 0.0

        self._cache[cache_key] = score_val
        return score_val

    def _score_comparative(self, query_b64: str, is_ollama: bool) -> Optional[float]:
        """2-image mode: ref+query. Returns None if any question fails to parse."""
        images = [self._ref_b64, query_b64]
        tmpl   = _OLLAMA_PROMPT_CMP if is_ollama else _COT_PROMPT_CMP
        weighted_viol, total_w, n_ok, n_fail = 0.0, 0.0, 0, 0

        for q, w, violation_on_yes in self._questions_cmp:
            is_cmp_q = q.startswith("[CMP]")
            q_clean  = q[5:].strip() if is_cmp_q else q
            prompt   = tmpl.format(
                category=self._category, norm_def=self._norm_def, question=q_clean
            )
            resp = self._backend.ask(
                images, prompt,
                num_predict=self._num_predict_vqa,
                num_ctx=_CTX_2IMG,
            )
            self._call_count += 1
            ans = _parse_yn(resp)
            if ans is None:
                n_fail += 1
                logger.debug(
                    f"  CDVQA 2img [{self._category}] Q#{self._call_count}: "
                    f"no parse (resp={repr(resp)[:60]})"
                )
                continue
            n_ok    += 1
            total_w += w
            is_viol  = (ans is True) if violation_on_yes else (ans is False)
            if is_viol:
                weighted_viol += w

        # If >50% of questions failed to parse, treat as backend failure
        total_q = len(self._questions_cmp)
        if n_ok == 0 or (n_fail / total_q) > 0.5:
            logger.debug(
                f"  CDVQA 2img [{self._category}]: too many failures "
                f"({n_fail}/{total_q}), treating as backend failure"
            )
            return None

        return self._vr_to_score(weighted_viol, total_w)

    def _score_single(self, query_b64: str, is_ollama: bool) -> Optional[float]:
        """1-image fallback: query only, std questions only (no [CMP])."""
        images = [query_b64]
        tmpl   = _OLLAMA_PROMPT_SINGLE if is_ollama else _COT_PROMPT_SINGLE
        weighted_viol, total_w, n_ok, n_fail = 0.0, 0.0, 0, 0

        for q, w, violation_on_yes in self._questions_std:
            prompt = tmpl.format(
                category=self._category, norm_def=self._norm_def, question=q
            )
            resp = self._backend.ask(
                images, prompt,
                num_predict=self._num_predict_vqa,
                num_ctx=_CTX_1IMG,
            )
            self._call_count += 1
            ans = _parse_yn(resp)
            if ans is None:
                n_fail += 1
                logger.debug(
                    f"  CDVQA 1img [{self._category}] Q#{self._call_count}: "
                    f"no parse (resp={repr(resp)[:60]})"
                )
                continue
            n_ok    += 1
            total_w += w
            is_viol  = (ans is True) if violation_on_yes else (ans is False)
            if is_viol:
                weighted_viol += w

        if n_ok == 0:
            return None
        return self._vr_to_score(weighted_viol, total_w)

    @staticmethod
    def _vr_to_score(weighted_viol: float, total_w: float) -> float:
        if total_w < 1e-8:
            return 0.0
        vr = weighted_viol / total_w
        return max(0.05, min(0.97, 1.0 / (1.0 + math.exp(-10.0 * (vr - 0.15)))))

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def backend_name(self) -> str:
        return self._backend.name if self._backend else "none"

    @property
    def api_calls(self) -> int:
        return self._call_count

    @property
    def fail_count(self) -> int:
        return self._fail_count

    @property
    def comparative_mode(self) -> bool:
        return self._has_ref and self._ready
