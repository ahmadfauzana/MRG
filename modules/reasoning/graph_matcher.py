"""
Graph Matcher: bipartite matching + graph-attention-based component
feature aggregation (GECM-style).
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cosine
import networkx as nx
import logging
from typing import List

logger = logging.getLogger(__name__)


class GraphMatcher:
    """
    GECM-inspired graph-based anomaly scorer.
    Uses a training-free graph attention mechanism.
    """

    def __init__(self, geo_weight: float = 0.5, deep_weight: float = 0.5):
        self.geo_weight  = geo_weight
        self.deep_weight = deep_weight

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def compute_anomaly_score(
        self,
        query_graph: nx.DiGraph,
        reference_graphs: List[nx.DiGraph],
    ) -> float:
        """
        Returns a [0,1] anomaly score by comparing query graph
        against each reference graph and taking the minimum cost.
        """
        if not reference_graphs:
            return 0.0

        scores = [
            self._compare_pair(query_graph, ref)
            for ref in reference_graphs
        ]
        return float(np.min(scores))

    # ------------------------------------------------------------------ #
    #  Graph-level comparison                                             #
    # ------------------------------------------------------------------ #

    def _compare_pair(
        self, qG: nx.DiGraph, rG: nx.DiGraph
    ) -> float:
        q_nodes = [qG.nodes[n]["data"] for n in qG.nodes]
        r_nodes = [rG.nodes[n]["data"] for n in rG.nodes]

        if not q_nodes or not r_nodes:
            return 0.0

        # Aggregate features via graph attention
        q_agg = self._graph_attention(qG, q_nodes)
        r_agg = self._graph_attention(rG, r_nodes)

        # Deep feature score via bipartite matching
        deep_score  = self._bipartite_score(q_agg, r_agg, mode="dino")

        # Geometric feature score
        q_geo = np.array([self._geo_vector(n) for n in q_nodes])
        r_geo = np.array([self._geo_vector(n) for n in r_nodes])
        geo_score = self._bipartite_score_raw(q_geo, r_geo)

        return float(
            self.deep_weight * deep_score +
            self.geo_weight  * geo_score
        )

    # ------------------------------------------------------------------ #
    #  Graph attention (training-free)                                     #
    # ------------------------------------------------------------------ #

    def _graph_attention(
        self, G: nx.DiGraph, nodes: list
    ) -> list:
        """
        Apply one round of graph attention aggregation.
        Attention(Q,K,V) = softmax(Q·K^T / sqrt(d)) · V
        Q = K = V = node features.
        Returns list of aggregated feature vectors.
        """
        if len(nodes) <= 1:
            return [n.dino_feature for n in nodes]

        feats = np.stack([n.dino_feature for n in nodes])  # (N, C)
        d     = feats.shape[1]

        # Attention weights
        scores = feats @ feats.T / np.sqrt(d)          # (N, N)
        scores = scores - scores.max(axis=1, keepdims=True)  # numerical stability
        attn   = np.exp(scores)
        attn   = attn / (attn.sum(axis=1, keepdims=True) + 1e-8)

        aggregated = attn @ feats  # (N, C)
        return [aggregated[i] for i in range(len(nodes))]

    # ------------------------------------------------------------------ #
    #  Bipartite matching                                                  #
    # ------------------------------------------------------------------ #

    def _bipartite_score(
        self, q_feats: list, r_feats: list, mode: str = "dino"
    ) -> float:
        """Hungarian-algorithm minimum-cost bipartite matching."""
        q = np.array(q_feats)
        r = np.array(r_feats)
        return self._bipartite_score_raw(q, r)

    @staticmethod
    def _bipartite_score_raw(q: np.ndarray, r: np.ndarray) -> float:
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if r.ndim == 1:
            r = r.reshape(1, -1)

        cost = np.zeros((len(q), len(r)), dtype=np.float32)
        for i, qv in enumerate(q):
            for j, rv in enumerate(r):
                cost[i, j] = cosine(qv + 1e-8, rv + 1e-8)

        row, col = linear_sum_assignment(cost)
        n        = min(len(q), len(r))
        return float(cost[row, col].sum() / (n + 1e-8))

    # ------------------------------------------------------------------ #
    #  Geometric feature vector                                           #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _geo_vector(node) -> np.ndarray:
        """Concatenate normalised geometric attributes into a vector."""
        return np.array([
            node.area,
            node.centroid[0],
            node.centroid[1],
            node.orientation / np.pi,          # normalise to [0,1]
            node.color_histogram[:3].mean(),   # mean colour intensity
            node.count / 50.0 if node.count is not None else 0.0,
        ], dtype=np.float32)