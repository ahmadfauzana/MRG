"""
Rule Generator: Ollama (local, offline) generates executable Python
verification rules for each dataset category.

Falls back to cached rules → text-only retry → default rules.

Ollama setup (one-time):
    curl -fsSL https://ollama.ai/install.sh | sh
    ollama pull llava        # vision model
    ollama pull llama3.1     # text-only fallback

Configure in model_config.yaml:
    llm:
      provider: "ollama"
      model: "llava"
      text_model: "llama3.1"
      host: "http://localhost:11434"
      offline_rules_cache: "cache/rules"

CLI overrides (test_scenevad.py):
    --ollama_host       http://localhost:11434
    --ollama_model      llava
    --ollama_text_model llama3.1
    --no_rules          skip rule generation entirely
"""

from __future__ import annotations
import base64
import json
import logging
import re
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are an expert at visual anomaly detection rule engineering.
Given reference normal images and a constraint description, generate
Python verification functions that check each logical/structural rule.

Each function MUST:
1. Accept exactly one argument: scene_graph (dict with keys 'nodes' and 'edges')
2. Return a tuple: (is_normal: bool, confidence: float, explanation: str)
3. Use ONLY: built-ins (len, min, max, abs, sum, any, all, range, list,
   dict, set, float, int, str), numpy as np, and the scene_graph dict.
4. Be self-contained (no imports inside the function body).
5. Handle empty nodes/edges gracefully (return True, 0.5, "no data").

scene_graph node fields:
  id, label (str), confidence (float), area (float 0-1),
  centroid ([x,y] normalised 0-1), bbox ([x1,y1,x2,y2]),
  color_mean ([R,G,B] 0-255), orientation (float radians),
  count (float|None), count_confidence (float|None)

scene_graph edge fields:
  source (int), target (int),
  spatial_relation (str: left/right/above/below/contains),
  relative_position ([dx,dy]), semantic_similarity (float),
  distance (float)

Output ONLY a valid JSON array — no markdown, no explanation outside JSON:
[
  {
    "rule_name": "snake_case_name",
    "description": "one sentence",
    "python_code": "def snake_case_name(scene_graph):\\n    ...",
    "anomaly_type": "logical" | "structural" | "density"
  }
]

CRITICAL — Python 3.10 compatibility for python_code values:
Never use [ ] or dict subscripts inside f-string braces. Always assign to a variable first.
  WRONG:  f"labels: {[n['label'] for n in nodes]}"
  WRONG:  f"area: {nodes[0]['area']}"
  RIGHT:  _labels = [n['label'] for n in nodes]\n    return True, 0.9, f"labels: {_labels}"
  RIGHT:  _area = nodes[0]['area']\n    return True, 0.8, f"area: {_area}"
"""


class RuleGenerator:
    """
    Generates executable scene-graph verification rules via local Ollama.

    Priority order per category:
      1. Disk cache           — instant, no LLM call
      2. Ollama vision model  — uses reference images when available
      3. Ollama text-only     — retry when vision output is unparseable
      4. Default rules        — always succeeds, minimal functionality
    """

    def __init__(
        self,
        api_key: str | None = None,       # unused, kept for back-compat
        cache_dir: str = "cache/rules",
        ollama_host: str = "http://localhost:11434",
        vision_model: str = "llava",
        text_model: str = "llama3.1",
        no_rules: bool = False,
        num_ctx: int = 4096,
        num_predict: int = 4096,
        max_ref_images: int = 1,
    ):
        self.cache_dir      = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ollama_host    = ollama_host.rstrip("/")
        self.vision_model   = vision_model
        self.text_model     = text_model
        self.no_rules       = no_rules
        # num_predict cannot exceed num_ctx — clamp so misconfigured YAML
        # values never silently truncate output.
        self.num_ctx        = num_ctx
        self.num_predict    = min(num_predict, num_ctx)
        self.max_ref_images = max_ref_images
        self._ollama_ok     = None  # None = not yet probed

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def generate_rules(
        self,
        category: str,
        normal_images: list,
        constraint_description: str | None = None,
    ) -> list[dict]:
        # --no_rules: skip LLM entirely, use minimal defaults
        if self.no_rules:
            logger.info(
                f"Rule generation disabled (--no_rules). "
                f"Using defaults for '{category}'."
            )
            return self._default_rules(category)

        # Cache hit — avoids redundant LLM calls across runs
        cache_file = self.cache_dir / f"{category}_rules.json"
        if cache_file.exists():
            logger.info(f"Loading cached rules for '{category}'.")
            with open(cache_file) as f:
                return json.load(f)

        # Ollama unavailable
        if not self._is_ollama_available():
            logger.warning(
                f"Ollama unreachable at {self.ollama_host}. "
                f"Using default rules for '{category}'.\n"
                f"  Start server:  ollama serve\n"
                f"  Pull model:    ollama pull {self.vision_model}"
            )
            return self._default_rules(category)

        # Generate
        logger.info(
            f"Generating rules for '{category}' via Ollama "
            f"({self.vision_model}) …"
        )
        rules = self._call_ollama(category, normal_images, constraint_description)

        with open(cache_file, "w") as f:
            json.dump(rules, f, indent=2)
        logger.info(f"  Saved {len(rules)} rules → {cache_file}")
        return rules

    # ------------------------------------------------------------------ #
    #  Ollama connectivity                                                 #
    # ------------------------------------------------------------------ #

    def _is_ollama_available(self) -> bool:
        if self._ollama_ok is not None:
            return self._ollama_ok
        try:
            import urllib.request
            with urllib.request.urlopen(
                f"{self.ollama_host}/api/tags", timeout=3
            ) as resp:
                self._ollama_ok = resp.status == 200
        except Exception:
            self._ollama_ok = False
        return self._ollama_ok

    def _available_models(self) -> list[str]:
        try:
            import urllib.request
            with urllib.request.urlopen(
                f"{self.ollama_host}/api/tags", timeout=5
            ) as resp:
                data = json.loads(resp.read())
                return [m["name"].split(":")[0] for m in data.get("models", [])]
        except Exception:
            return []

    # ------------------------------------------------------------------ #
    #  Ollama calls                                                        #
    # ------------------------------------------------------------------ #

    def _call_ollama(
        self,
        category: str,
        normal_images: list,
        constraint_desc: str | None,
    ) -> list[dict]:
        """
        Smart dispatch: text-only is PRIMARY for categories without a
        constraint description (MVTec, VisA).  Vision model is used ONLY
        when a constraint description is explicitly provided (MVTec LOCO).

        Without constraint_desc, llava outputs prose descriptions or
        malformed JSON rather than valid Python functions.  Sending to
        the text model directly avoids this failure mode entirely.
        """
        has_constraint = bool(constraint_desc and constraint_desc.strip())

        if has_constraint:
            # Vision model + images + semantic context gives best results
            images_b64 = [
                b for b in (
                    self._encode_image(i)
                    for i in normal_images[:self.max_ref_images]
                ) if b
            ]
            available = self._available_models()
            vision_ok = self.vision_model in available or not available

            if images_b64 and vision_ok:
                logger.info(
                    f"Generating rules for '{category}' via vision model "
                    f"({self.vision_model}) — constraint description available."
                )
                rules = self._call_model(
                    self.vision_model, category, constraint_desc, images_b64
                )
                if rules:
                    return rules
                logger.info(
                    f"Vision model output unparseable for '{category}', "
                    f"falling back to text-only model ({self.text_model})."
                )
        else:
            logger.info(
                f"Generating rules for '{category}' via text-only model "
                f"({self.text_model}) — no constraint description."
            )

        return self._call_ollama_text_only(category, constraint_desc)

    def _call_model(
        self,
        model: str,
        category: str,
        constraint_desc: str | None,
        images_b64: list | None = None,
    ) -> list[dict]:
        """Single Ollama /api/chat call. Returns validated rules or [] on failure."""
        system_prompt = (
            _SYSTEM_PROMPT if self.num_ctx >= 4096 else _SYSTEM_PROMPT_COMPACT
        )
        user_text = (
            f"Category: {category}\n"
            f"Constraints: {constraint_desc or 'General visual inspection.'}\n"
            "Output ONLY a JSON array, no markdown."
        )
        user_msg: dict = {"role": "user", "content": user_text}
        if images_b64:
            user_msg["images"] = images_b64

        payload = {
            "model":    model,
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
            "stream":  False,
            "options": {
                "temperature": 0,
                "num_predict": self.num_predict,
                "num_ctx":     self.num_ctx,
            },
        }
        try:
            import urllib.request
            req = urllib.request.Request(
                f"{self.ollama_host}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = json.loads(resp.read()).get("message", {}).get("content", "")
            return self._parse(raw)
        except Exception as e:
            logger.error(f"Ollama call failed for '{category}' (model={model}): {e}")
            return []

    def _call_ollama_text_only(
        self,
        category: str,
        constraint_desc: str | None,
    ) -> list[dict]:
        """
        Text-only generation with a concrete example in the prompt to
        maximise JSON compliance and Python 3.10 f-string safety.
        """
        example = json.dumps([{
            "rule_name": "check_nodes_present",
            "description": "Verify at least one component is detected.",
            "python_code": (
                "def check_nodes_present(scene_graph):\n"
                "    nodes = scene_graph.get('nodes', [])\n"
                "    if not nodes:\n"
                "        return True, 0.5, 'no nodes detected'\n"
                "    node_count = len(nodes)\n"
                "    return True, 0.9, f'{node_count} nodes found'"
            ),
            "anomaly_type": "structural",
        }], indent=2)

        user_text = (
            f"Category: {category}\n"
            f"Constraints: {constraint_desc or 'General visual inspection.'}\n\n"
            "Respond with ONLY a valid JSON array matching this format exactly:\n"
            f"{example}\n\n"
            "Remember: NEVER use [ ] inside f-string braces. "
            "Assign to a variable first."
        )
        system_prompt = (
            _SYSTEM_PROMPT if self.num_ctx >= 4096 else _SYSTEM_PROMPT_COMPACT
        )
        payload = {
            "model":    self.text_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_text},
            ],
            "stream":  False,
            "options": {
                "temperature": 0,
                "num_predict": self.num_predict,
                "num_ctx":     self.num_ctx,
            },
        }
        try:
            import urllib.request
            req = urllib.request.Request(
                f"{self.ollama_host}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = json.loads(resp.read()).get("message", {}).get("content", "")

            rules = self._parse(raw)
            if rules:
                return rules
            logger.warning(
                f"Text-only retry also failed for '{category}'. Using defaults."
            )
            return self._default_rules(category)

        except Exception as e:
            logger.error(f"Text-only Ollama call failed for '{category}': {e}")
            return self._default_rules(category)

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _encode_image(image: np.ndarray) -> str | None:
        try:
            import cv2
            _, buf = cv2.imencode(
                ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            )
            return base64.b64encode(buf.tobytes()).decode("utf-8")
        except Exception:
            return None

    @staticmethod
    def _parse(raw: str) -> list[dict]:
        """
        Extract and validate the JSON rule array from a model response.

        Handles all known local-model formatting quirks:
          - BOM / non-printable leading bytes
          - ```json ... ``` markdown fences
          - Preamble text before the array ("Sure! Here is the JSON:")
          - Postamble text after the closing ]
          - Trailing commas before } or ] (invalid JSON some models emit)
          - Literal \\n sequences instead of real newlines in python_code
        """
        if not raw or not raw.strip():
            logger.error("Rule parsing error: empty response from model.")
            return []

        try:
            # 1. Strip BOM and non-printable leading bytes
            cleaned = raw.lstrip("\ufeff\x00").strip()

            # 2. Remove all markdown code fences
            cleaned = re.sub(r"```[a-zA-Z]*", "", cleaned).replace("```", "")

            # 3. Find outermost [ ... ] via bracket-depth scan
            #    (safer than rfind — handles nested arrays correctly)
            start = cleaned.find("[")
            if start == -1:
                raise ValueError("No JSON array found in model response.")

            depth = 0; end = -1; in_str = False; escape = False
            for i, ch in enumerate(cleaned[start:], start):
                if escape:      escape = False; continue
                if ch == "\\":  escape = True;  continue
                if ch == '"':   in_str = not in_str; continue
                if in_str:      continue
                if   ch == "[": depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break

            if end == -1:
                raise ValueError("Unmatched brackets in model response.")

            json_str = cleaned[start:end]

            # 4. Fix trailing commas (common model mistake)
            json_str = re.sub(r",\s*([}\]])", r"\1", json_str)

            rules = json.loads(json_str)
            if not isinstance(rules, list):
                raise ValueError(
                    f"Expected JSON array, got {type(rules).__name__}."
                )

            valid = []
            for rule in rules:
                if not isinstance(rule, dict):
                    continue
                required = ("rule_name", "python_code", "anomaly_type")
                if all(k in rule for k in required):
                    # Fix literal \n sequences that some models emit
                    code = RuleGenerator._sanitize_string_literals(
                        rule["python_code"]
                    )  # fixes bare newlines in string literals
                    # Fix f-strings with subscript/list-comp expressions inside
                    # braces — valid Python 3.12+ but SyntaxError in 3.10.
                    # Pattern:  f"...{expr[...]}..."  or  f"...{[x for x in y]}..."
                    # Fix:  extract the inner expression to a temp variable before
                    #        the f-string so the f-string only sees a plain name.
                    code = RuleGenerator._fix_fstring_brackets(code)
                    rule["python_code"] = code
                    try:
                        compile(code, "<string>", "exec")
                        valid.append(rule)
                    except SyntaxError as e:
                        logger.warning(
                            f"Skipping rule '{rule.get('rule_name')}' "
                            f"(syntax error): {e}"
                        )
                else:
                    missing = [k for k in required if k not in rule]
                    logger.debug(
                        f"Skipping incomplete rule — missing keys: {missing}"
                    )
            return valid

        except Exception as e:
            logger.error(
                f"Rule parsing error: {e}\n"
                f"Raw response (first 500 chars):\n{raw[:500]}"
            )
            return []


    @staticmethod
    def _sanitize_string_literals(code):
        # Fix bare newlines inside single-line string literals.
        # Root cause: json.loads already converts JSON \\n -> \n;
        # a bare newline inside an open string literal then causes
        # "unterminated string literal" on compile().
        # Triple-quoted strings are passed through unchanged.
        TRIPLE = ('"""', "'''")
        result = []
        in_str = False
        str_q  = None
        i      = 0
        while i < len(code):
            ch = code[i]
            if in_str:
                if ch == '\\' and i + 1 < len(code):
                    result.append(ch)
                    result.append(code[i + 1])
                    i += 2
                    continue
                if ch == '\n':
                    result.append('\\n')
                    i += 1
                    continue
                if ch == str_q:
                    in_str = False
                result.append(ch)
            else:
                if ch in ('"', "'"):
                    tq = code[i:i + 3]
                    if tq in TRIPLE:
                        end = code.find(tq, i + 3)
                        if end >= 0:
                            result.append(code[i:end + 3])
                            i = end + 3
                            continue
                    in_str = True
                    str_q  = ch
                result.append(ch)
            i += 1
        return ''.join(result)

    @staticmethod
    def _fix_fstring_brackets(code: str) -> str:
        """
        Rewrite f-string expression slots to be Python 3.10 compatible.

        Python 3.10 has TWO restrictions that LLM-generated code routinely hits:

        RESTRICTION 1 — brackets inside braces:
          f"x: {nodes[0]['label']}"      → SyntaxError on 3.10
          f"x: {[n['a'] for n in ns]}"   → SyntaxError on 3.10
          Fix: extract to a temp variable on the preceding line.

        RESTRICTION 2 — same-quote conflict:
          f'id: {node.get('id')}'        → SyntaxError on 3.10
          (Python 3.10 terminates the f-string at the first inner ' that
          matches the outer delimiter, leaving 'id')} ...' as garbage outside
          the f-string.  The reported error is "f-string: unmatched '('"
          because the open paren from .get( is now unmatched.)
          Fix: replace inner quote chars that match the outer f-string
          delimiter with the other quote type inside the expression.
          node.get('id')  →  node.get("id")   (when outer delimiter is ')

        Both fixes are applied unconditionally to every expression slot:
          1. Quote-conflict fix first (cheap, in-place, always safe).
          2. Bracket-extraction fix second (only when [ or ] remains).

        Python 3.12 allows both constructs, so these rewrites are
        semantically neutral and safe to apply regardless of Python version.
        """
        lines   = code.split("\n")
        out     = []
        counter = [0]

        def _fix_expr_quotes(expr: str, outer_q: str) -> str:
            """
            Inside an f-string expression, replace any string-literal
            delimiters that match outer_q with the other quote character.

            e.g. outer_q="'", expr="node.get('id')"  →  'node.get("id")'
                 outer_q='"', expr='d["key"]'          →  "d['key']"
            """
            other_q = '"' if outer_q == "'" else "'"
            result  = []
            in_str  = False
            str_q   = None
            esc     = False
            for ch in expr:
                if esc:
                    result.append(ch); esc = False
                elif ch == "\\":
                    result.append(ch); esc = True
                elif in_str:
                    if ch == str_q:
                        result.append(other_q if str_q == outer_q else ch)
                        in_str = False
                    else:
                        result.append(ch)
                elif ch in ('"', "'"):
                    in_str = True; str_q = ch
                    result.append(other_q if ch == outer_q else ch)
                else:
                    result.append(ch)
            return "".join(result)

        def _rewrite_line(line: str, indent: str) -> tuple[str, list[str]]:
            extras = []
            result = []
            i      = 0
            n      = len(line)

            while i < n:
                # Detect f-string start: f" or f' (case-insensitive F prefix)
                if (line[i] in ("f", "F")
                        and i + 1 < n
                        and line[i + 1] in ('"', "'")):
                    outer_q = line[i + 1]
                    result.append(line[i])
                    result.append(line[i + 1])
                    i += 2

                    while i < n:
                        ch = line[i]

                        # Closing quote ends the f-string
                        if ch == outer_q:
                            result.append(ch); i += 1; break

                        # Escape sequence — pass through
                        if ch == "\\" and i + 1 < n:
                            result.append(ch)
                            result.append(line[i + 1])
                            i += 2; continue

                        if ch == "{":
                            if i + 1 < n and line[i + 1] == "{":
                                result.append("{{"); i += 2; continue

                            # Expression slot — find matching }
                            j = i + 1; depth = 1
                            sq = dq = esc_e = False
                            k = j
                            while k < n and depth > 0:
                                c = line[k]
                                if esc_e:
                                    esc_e = False
                                elif c == "\\":
                                    esc_e = True
                                elif c == "'" and not dq:
                                    sq = not sq
                                elif c == '"' and not sq:
                                    dq = not dq
                                elif not sq and not dq:
                                    if   c == "{": depth += 1
                                    elif c == "}":
                                        depth -= 1
                                        if depth == 0: break
                                k += 1
                            expr = line[j:k]

                            # Fix 1: resolve same-quote conflict (Python 3.10)
                            expr = _fix_expr_quotes(expr, outer_q)

                            # Fix 2: extract bracket expressions to temp var
                            if "[" in expr or "]" in expr:
                                counter[0] += 1
                                tmp = f"_fstr_t{counter[0]}"
                                extras.append(f"{indent}{tmp} = {expr}")
                                result += ["{", tmp, "}"]
                            else:
                                result += ["{", expr, "}"]

                            i = k + 1
                        else:
                            result.append(ch); i += 1
                else:
                    result.append(line[i]); i += 1

            return "".join(result), extras

        for line in lines:
            if (("f'" not in line and 'f"' not in line
                 and "F'" not in line and 'F"' not in line)
                    or "{" not in line):
                out.append(line); continue
            indent   = " " * (len(line) - len(line.lstrip()))
            new_line, extras = _rewrite_line(line, indent)
            out.extend(extras)
            out.append(new_line)

        return "\n".join(out)

    @staticmethod
    def _default_rules(category: str) -> list[dict]:
        """Minimal fallback rules — always succeeds."""
        code = (
            "def check_components_present(scene_graph):\n"
            "    nodes = scene_graph.get('nodes', [])\n"
            "    if not nodes:\n"
            "        return True, 0.5, 'no nodes'\n"
            "    return True, 0.9, f'{len(nodes)} components found'\n"
        )
        return [{
            "rule_name":    "check_components_present",
            "description":  "Verify at least one component is detected.",
            "python_code":  code,
            "anomaly_type": "structural",
        }]