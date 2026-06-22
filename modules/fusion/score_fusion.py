"""
Robust score calibration and fusion using Median Absolute Deviation (MAD).
"""

from __future__ import annotations
import numpy as np
from scipy.special import expit
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class RobustScoreFusion:
    def __init__(self):
        self._stats: Dict[str, Dict[str, float]] = {}

    def fit_calibration(self, reference_scores: Dict[str, List[float]]):
        for score_type, scores in reference_scores.items():
            arr    = np.array(scores, dtype=np.float64)
            median = float(np.median(arr))
            mad    = float(np.median(np.abs(arr - median)))
            mad_scaled = 1.4826 * mad
            self._stats[score_type] = {
                "median": median,
                "mad":    max(mad_scaled, 1e-8),
            }

    def calibrate_score(self, score: float, score_type: str) -> float:
        if score_type not in self._stats:
            return float(expit(score))
        s = self._stats[score_type]
        z = (score - s["median"]) / s["mad"]
        return float(expit(z))

    def fuse(self, scores: Dict[str, float],
             confidence_weights: Optional[Dict[str, float]] = None):
        calibrated: Dict[str, float] = {}
        for score_type, raw in scores.items():
            cal = self.calibrate_score(raw, score_type)
            if confidence_weights and score_type in confidence_weights:
                cal *= confidence_weights[score_type]
            calibrated[score_type] = cal
        final = float(max(calibrated.values())) if calibrated else 0.0
        return final, calibrated

    @staticmethod
    def normalise_map(anomaly_map: np.ndarray) -> np.ndarray:
        lo, hi = anomaly_map.min(), anomaly_map.max()
        if hi - lo < 1e-8:
            return np.zeros_like(anomaly_map, dtype=np.float32)
        return ((anomaly_map - lo) / (hi - lo)).astype(np.float32)