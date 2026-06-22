"""
Rule Executor: deterministic CPU execution of GPT-4o generated rules.
"""

from __future__ import annotations
import numpy as np
import logging
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

_SAFE_BUILTINS = {
    "len": len, "min": min, "max": max, "abs": abs,
    "sum": sum, "any": any, "all": all, "range": range,
    "list": list, "dict": dict, "set": set, "tuple": tuple,
    "isinstance": isinstance, "float": float, "int": int, "str": str,
    "print": print, "enumerate": enumerate, "zip": zip,
    "sorted": sorted, "reversed": reversed,
    "__builtins__": {},
}


class RuleExecutor:
    """Compiles and executes logical / structural / density rules."""

    def __init__(self):
        self._rules: Dict[str, dict] = {}

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def load_rules(self, rules: List[dict]):
        self._rules.clear()
        for rule in rules:
            name = rule["rule_name"]
            code = rule["python_code"]
            namespace = {"np": np, **_SAFE_BUILTINS}
            try:
                exec(code, namespace)
                if name in namespace and callable(namespace[name]):
                    self._rules[name] = {
                        "func":     namespace[name],
                        "metadata": rule,
                    }
                    logger.debug(f"  Rule loaded: {name}")
            except Exception as e:
                logger.warning(f"  Could not load rule '{name}': {e}")
        logger.info(f"RuleExecutor: {len(self._rules)} rules loaded.")

    def execute_all(
        self,
        scene_graph_dict: dict,
        perception_confidences: Dict[str, float],
    ) -> Tuple[float, List[dict]]:
        """
        Run all rules and return (final_anomaly_score, detailed_results).
        """
        results = []
        avg_conf = float(np.mean(list(perception_confidences.values()))) \
                   if perception_confidences else 1.0

        for name, obj in self._rules.items():
            try:
                out = obj["func"](scene_graph_dict)
                if isinstance(out, (list, tuple)) and len(out) >= 2:
                    is_normal   = bool(out[0])
                    rule_conf   = float(out[1])
                    explanation = str(out[2]) if len(out) > 2 else ""
                else:
                    is_normal, rule_conf, explanation = bool(out), 0.5, ""

                # Weight by perception quality
                weighted_conf  = rule_conf * avg_conf
                anomaly_score  = (1.0 - float(is_normal)) * weighted_conf

                results.append({
                    "rule":          name,
                    "is_normal":     is_normal,
                    "anomaly_score": anomaly_score,
                    "confidence":    weighted_conf,
                    "explanation":   explanation,
                    "type":          obj["metadata"].get("anomaly_type", "unknown"),
                })
            except Exception as e:
                logger.debug(f"Rule '{name}' raised: {e}")
                results.append({
                    "rule":          name,
                    "is_normal":     True,
                    "anomaly_score": 0.0,
                    "confidence":    0.0,
                    "explanation":   f"Execution error: {e}",
                    "type":          "unknown",
                })

        if not results:
            return 0.0, []

        final_score = float(max(r["anomaly_score"] for r in results))
        return final_score, results

    def get_rule_names(self) -> List[str]:
        return list(self._rules.keys())

    def rule_count(self) -> int:
        return len(self._rules)
