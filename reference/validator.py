"""
Reference Validation Module (RVM).
Detects and removes contaminated/anomalous images from the reference set.
"""

from __future__ import annotations
import numpy as np
from scipy.spatial.distance import cosine
from typing import List
import logging

logger = logging.getLogger(__name__)


class ReferenceValidator:
    def __init__(self, feature_extractor,
                 sim_threshold: float = 0.85,
                 anomaly_threshold: float = 0.7):
        self.fe                = feature_extractor
        self.sim_threshold     = sim_threshold
        self.anomaly_threshold = anomaly_threshold

    def validate(self, candidate_images: List[np.ndarray]) -> List[np.ndarray]:
        if len(candidate_images) <= 1:
            return candidate_images
        kept_s1 = self._semantic_gate(candidate_images)
        logger.info(f"RVM stage 1: {len(candidate_images)} → {len(kept_s1)}")
        if len(kept_s1) <= 1:
            return kept_s1
        kept_s2 = self._self_anomaly_gate(kept_s1)
        logger.info(f"RVM stage 2: {len(kept_s1)} → {len(kept_s2)}")
        return kept_s2 if kept_s2 else kept_s1[:1]

    def _semantic_gate(self, images):
        embeddings = []
        for img in images:
            t    = self.fe.preprocess_image(img)
            feat = self.fe.extract_clip_image_features(t)[0]
            embeddings.append(feat)
        emb      = np.array(embeddings)
        centroid = emb.mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-8
        kept = []
        for i, (img, e) in enumerate(zip(images, embeddings)):
            sim = float(1 - cosine(e + 1e-8, centroid + 1e-8))
            if sim >= self.sim_threshold:
                kept.append(img)
            else:
                logger.debug(f"  Dropped ref #{i}: sim={sim:.3f}")
        return kept if kept else images

    def _self_anomaly_gate(self, images):
        all_feats = []
        for img in images:
            t    = self.fe.preprocess_image(img)
            feat = self.fe.extract_patch_features(t)
            all_feats.append(feat.reshape(-1, feat.shape[-1]))
        kept = []
        for i, img in enumerate(images):
            others   = [all_feats[j] for j in range(len(images)) if j != i]
            ref_bank = np.concatenate(others, axis=0)
            score    = self._patch_distance(all_feats[i], ref_bank)
            if score <= self.anomaly_threshold:
                kept.append(img)
            else:
                logger.debug(f"  Dropped ref #{i}: anomaly={score:.3f}")
        return kept if kept else images

    @staticmethod
    def _patch_distance(query, bank, sample=512):
        if len(query) > sample:
            idx = np.random.choice(len(query), sample, replace=False)
            query = query[idx]
        if len(bank) > sample * 4:
            idx = np.random.choice(len(bank), sample * 4, replace=False)
            bank = bank[idx]
        q = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-8)
        b = bank  / (np.linalg.norm(bank,  axis=1, keepdims=True) + 1e-8)
        sim    = q @ b.T
        nn_sim = sim.max(axis=1)
        return float(1 - nn_sim.mean())