"""
Scene Graph Builder and Comparator.
Core novel component of SceneVAD.
"""

from __future__ import annotations
import numpy as np
import networkx as nx
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
from scipy.spatial.distance import cosine
from scipy.stats import wasserstein_distance
import logging

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────
#  Data classes
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class ComponentNode:
    id: int
    label: str
    confidence: float

    # Visual features
    clip_feature: np.ndarray
    dino_feature: np.ndarray

    # Geometric attributes
    area: float                    # normalised [0,1]
    centroid: Tuple[float, float]  # (x,y) normalised
    bbox: Tuple[float, float, float, float]  # (x1,y1,x2,y2) normalised
    color_histogram: np.ndarray    # 48-bin histogram
    orientation: float             # principal axis angle [0, π]

    # Counting (optional)
    count: Optional[float] = None
    count_confidence: Optional[float] = None


@dataclass
class RelationEdge:
    source_id: int
    target_id: int
    spatial_relation: str           # left/right/above/below/contains
    relative_position: np.ndarray   # (dx, dy) normalised
    semantic_similarity: float
    distance: float


# ────────────────────────────────────────────────────────────────────────────
#  Scene Graph Builder
# ────────────────────────────────────────────────────────────────────────────

class SceneGraphBuilder:
    """
    Builds and compares scene graphs from perception outputs.
    """

    def __init__(self, feature_extractor, counter=None):
        self.fe = feature_extractor
        self.counter = counter

    # ------------------------------------------------------------------ #
    #  Build                                                               #
    # ------------------------------------------------------------------ #

    def build(
        self,
        image: np.ndarray,
        masks: List[np.ndarray],
        labels: List[str],
        confidences: List[float],
    ) -> nx.DiGraph:
        """Build a complete scene graph."""
        G = nx.DiGraph()
        if not masks:
            return G

        image_tensor = self.fe.preprocess_image(image)

        # Extract features for all components at once
        dino_feats = self.fe.extract_component_features(image_tensor, masks)
        clip_feats = self.fe.extract_clip_component_features(image_tensor, masks)

        nodes = self._build_nodes(
            image, masks, labels, confidences, dino_feats, clip_feats
        )
        for node in nodes:
            G.add_node(node.id, data=node)

        edges = self._build_edges(nodes)
        for edge in edges:
            G.add_edge(edge.source_id, edge.target_id, data=edge)

        return G

    def _build_nodes(
        self, image, masks, labels, confidences, dino_feats, clip_feats
    ) -> List[ComponentNode]:
        nodes = []
        h, w = image.shape[:2]

        for i, (mask, label, conf) in enumerate(zip(masks, labels, confidences)):
            # Geometric
            area = float(mask.sum()) / (h * w)
            ys, xs = np.where(mask) if mask.any() else (
                np.array([h // 2]), np.array([w // 2])
            )
            centroid = (float(xs.mean() / w), float(ys.mean() / h))
            bbox = (
                float(xs.min() / w), float(ys.min() / h),
                float(xs.max() / w), float(ys.max() / h),
            )

            # Color histogram (3×16 bins = 48 total)
            masked_pixels = image[mask] if mask.any() else image.reshape(-1, 3)
            ch = self._color_histogram(masked_pixels)

            # Orientation via PCA on pixel coordinates
            orientation = self._compute_orientation(ys, xs) if mask.any() else 0.0

            # Soft count
            count, count_conf = None, None
            if self.counter is not None:
                count, count_conf = self.counter.count(image, label)

            nodes.append(ComponentNode(
                id=i,
                label=label,
                confidence=float(conf),
                clip_feature=clip_feats[i].astype(np.float32),
                dino_feature=dino_feats[i].astype(np.float32),
                area=area,
                centroid=centroid,
                bbox=bbox,
                color_histogram=ch,
                orientation=orientation,
                count=count,
                count_confidence=count_conf,
            ))
        return nodes

    def _build_edges(self, nodes: List[ComponentNode]) -> List[RelationEdge]:
        edges = []
        for src in nodes:
            for tgt in nodes:
                if src.id == tgt.id:
                    continue
                rel = self._spatial_relation(
                    src.centroid, tgt.centroid, src.bbox, tgt.bbox
                )
                rel_pos = np.array([
                    tgt.centroid[0] - src.centroid[0],
                    tgt.centroid[1] - src.centroid[1],
                ])
                sim = float(1 - cosine(
                    src.clip_feature + 1e-8,
                    tgt.clip_feature + 1e-8,
                ))
                dist = float(np.linalg.norm(rel_pos))
                edges.append(RelationEdge(
                    source_id=src.id,
                    target_id=tgt.id,
                    spatial_relation=rel,
                    relative_position=rel_pos,
                    semantic_similarity=sim,
                    distance=dist,
                ))
        return edges

    # ------------------------------------------------------------------ #
    #  Compare                                                             #
    # ------------------------------------------------------------------ #

    def compare_graphs(
        self,
        query_graph: nx.DiGraph,
        reference_graphs: List[nx.DiGraph],
    ) -> Dict[str, float]:
        """
        Multi-granularity anomaly scores from graph comparison.
        Returns dict with keys: 'node', 'edge', 'density'.
        """
        if not reference_graphs:
            return {"node": 0.0, "edge": 0.0, "density": 0.0}

        node_scores   = [self._node_score(query_graph, r) for r in reference_graphs]
        edge_scores   = [self._edge_score(query_graph, r) for r in reference_graphs]
        density_scores = [self._density_score(query_graph, r) for r in reference_graphs]

        return {
            "node":    float(np.min(node_scores)),
            "edge":    float(np.min(edge_scores)),
            "density": float(np.min(density_scores)),
        }

    def _node_score(self, qG: nx.DiGraph, rG: nx.DiGraph) -> float:
        """Minimum-cost bipartite matching on DINO node features."""
        q_nodes = [qG.nodes[n]["data"] for n in qG.nodes]
        r_nodes = [rG.nodes[n]["data"] for n in rG.nodes]
        if not q_nodes or not r_nodes:
            return 1.0

        cost_matrix = np.array([
            [cosine(qn.dino_feature + 1e-8, rn.dino_feature + 1e-8)
             for rn in r_nodes]
            for qn in q_nodes
        ])
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        return float(cost_matrix[row_ind, col_ind].mean())

    def _edge_score(self, qG: nx.DiGraph, rG: nx.DiGraph) -> float:
        """Mean absolute deviation of edge spatial relations."""
        q_edges = [qG.edges[u, v]["data"] for u, v in qG.edges]
        r_edges = [rG.edges[u, v]["data"] for u, v in rG.edges]
        if not q_edges or not r_edges:
            return 0.0

        q_dists = np.array([e.distance for e in q_edges])
        r_dists = np.array([e.distance for e in r_edges])

        q_mean = q_dists.mean()
        r_mean = r_dists.mean()
        return float(abs(q_mean - r_mean))

    def _density_score(self, qG: nx.DiGraph, rG: nx.DiGraph) -> float:
        """
        Wasserstein distance between spatial distributions of component centroids,
        augmented with area-distribution and count deviations.

        Improvements over original:
          1. Add Wasserstein on AREA distribution — catches anomalies where
             the number of components is correct but one is unusually large or
             small (e.g. merged metal_nut, enlarged pill fragment).
          2. Raise count_dev weight 0.3 → 0.5: count deviation is a PRIMARY
             signal for logical anomalies (pushpins, screw_bag, cable wires).
             Original weight 0.3 was too conservative, diluting this signal.
          3. Node-count mismatch penalty: a difference in the raw number of
             detected components is itself strong evidence of a density anomaly
             (missing/extra component). This is orthogonal to the Wasserstein
             position distance which only compares same-sized distributions.
        """
        q_nodes = [qG.nodes[n]["data"] for n in qG.nodes]
        r_nodes = [rG.nodes[n]["data"] for n in rG.nodes]
        if not q_nodes or not r_nodes:
            return 0.0

        q_xs = np.array([n.centroid[0] for n in q_nodes])
        q_ys = np.array([n.centroid[1] for n in q_nodes])
        r_xs = np.array([n.centroid[0] for n in r_nodes])
        r_ys = np.array([n.centroid[1] for n in r_nodes])

        score_x = wasserstein_distance(q_xs, r_xs)
        score_y = wasserstein_distance(q_ys, r_ys)

        # Area-distribution Wasserstein (new):
        # Catches merged / split objects that preserve centroid position
        # but change the size distribution (e.g. two nuts merged → one large blob)
        q_areas = np.array([n.area for n in q_nodes])
        r_areas = np.array([n.area for n in r_nodes])
        area_wass = wasserstein_distance(
            np.sort(q_areas), np.sort(r_areas)
        )

        # Count deviation — raised weight 0.3 → 0.5
        count_dev = 0.0
        q_counts = [n.count for n in q_nodes if n.count is not None]
        r_counts = [n.count for n in r_nodes if n.count is not None]
        if q_counts and r_counts:
            count_dev = abs(np.mean(q_counts) - np.mean(r_counts)) / \
                        (np.mean(r_counts) + 1e-6)

        # Node-count mismatch penalty (new):
        # Penalise raw detection count differences, normalised by reference count.
        # This fires when a component is completely missing or duplicated, which
        # Wasserstein alone misses (it silently pads/truncates the distributions).
        node_diff = abs(len(q_nodes) - len(r_nodes)) / (len(r_nodes) + 1e-6)

        return float(
            (score_x + score_y) / 2
            + 0.20 * area_wass
            + 0.50 * count_dev
            + 0.30 * node_diff
        )

    # ------------------------------------------------------------------ #
    #  Serialisation helpers                                               #
    # ------------------------------------------------------------------ #

    def graph_to_dict(self, G: nx.DiGraph) -> dict:
        """Convert graph to JSON-serialisable dict for rule executor."""
        nodes_out = []
        for n in G.nodes:
            nd = G.nodes[n].get("data")
            if nd is None:
                continue
            nodes_out.append({
                "id": nd.id,
                "label": nd.label,
                "confidence": nd.confidence,
                "area": nd.area,
                "centroid": list(nd.centroid),
                "bbox": list(nd.bbox),
                "color_mean": nd.color_histogram[:3].tolist()
                              if len(nd.color_histogram) >= 3 else [0, 0, 0],
                "orientation": nd.orientation,
                "count": nd.count,
                "count_confidence": nd.count_confidence,
            })

        edges_out = []
        for u, v in G.edges:
            ed = G.edges[u, v].get("data")
            if ed is None:
                continue
            edges_out.append({
                "source": u,
                "target": v,
                "spatial_relation": ed.spatial_relation,
                "relative_position": ed.relative_position.tolist(),
                "semantic_similarity": ed.semantic_similarity,
                "distance": ed.distance,
            })

        return {"nodes": nodes_out, "edges": edges_out}

    # ------------------------------------------------------------------ #
    #  Utility                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _spatial_relation(c1, c2, b1, b2) -> str:
        # containment check
        if b1[0] <= b2[0] and b1[1] <= b2[1] and \
           b1[2] >= b2[2] and b1[3] >= b2[3]:
            return "contains"
        dx = c2[0] - c1[0]
        dy = c2[1] - c1[1]
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "below" if dy > 0 else "above"

    @staticmethod
    def _color_histogram(pixels: np.ndarray) -> np.ndarray:
        """48-bin colour histogram (16 bins per channel)."""
        hist = []
        for ch in range(3):
            h, _ = np.histogram(pixels[:, ch], bins=16, range=(0, 255))
            hist.extend(h / (h.sum() + 1e-8))
        return np.array(hist, dtype=np.float32)

    @staticmethod
    def _compute_orientation(ys: np.ndarray, xs: np.ndarray) -> float:
        """Principal axis angle via PCA on pixel coordinates."""
        coords = np.stack([xs - xs.mean(), ys - ys.mean()], axis=1)
        if len(coords) < 2:
            return 0.0
        cov = np.cov(coords.T)
        if cov.ndim < 2:
            return 0.0
        vals, vecs = np.linalg.eigh(cov)
        principal = vecs[:, np.argmax(vals)]
        return float(np.arctan2(principal[1], principal[0]))
    def compute_gecm_anomaly_score(
        self,
        query_graph:  nx.DiGraph,
        ref_graphs:   List[nx.DiGraph],
        n_hops:       int = 2,
    ) -> float:
        """
        STRATEGY E: Graph-Enhanced Component Modeling (GECM).
        ─────────────────────────────────────────────────────────────────
        Inspired by UniVAD GECM (Gu et al., CVPR 2025).

        Simple training-free graph convolution: each node aggregates features
        from its n_hop neighbourhood. After aggregation, node features encode
        BOTH local appearance AND relational context.

        Reference:
          "Graph-Enhanced Component Modeling identifies logical anomalies by
           modeling relationships between image components through graph-based
           feature aggregation."  — UniVAD, CVPR 2025

        Why this helps over raw density_score:
          density_score measures centroid position distribution (Wasserstein).
          GECM measures whether each component has the EXPECTED neighborhood
          features. For screw_bag: a missing nut means the adjacent screw's
          neighborhood context changes → detectable via GECM even when the
          screw itself looks normal.

        Algorithm:
          1. Extract node DINO features: h_0 = [dino_feat for each node]
          2. Graph convolution (mean-aggregation, n_hops):
             h^(l+1)_i = mean([h^(l)_j for j in neighbors(i)] + [h^(l)_i])
          3. Solve bipartite assignment between query and reference
             aggregated features (Hungarian algorithm)
          4. Return mean assignment cost as anomaly score

        Parameters
        ----------
        query_graph : nx.DiGraph — query scene graph
        ref_graphs  : list of nx.DiGraph — reference scene graphs
        n_hops      : number of graph convolution hops (default 2)

        Returns
        -------
        float in [0, 1] — 0 = same component context as reference, 1 = anomaly
        """
        if not ref_graphs:
            return 0.0

        q_agg = self._graph_convolve(query_graph, n_hops)
        if q_agg is None or len(q_agg) == 0:
            return 0.0

        scores = []
        for rg in ref_graphs:
            r_agg = self._graph_convolve(rg, n_hops)
            if r_agg is None or len(r_agg) == 0:
                continue
            score = self._bipartite_match_cost(q_agg, r_agg)
            scores.append(score)

        if not scores:
            return 0.0
        return float(np.min(scores))

    @staticmethod
    def _graph_convolve(
        G: nx.DiGraph,
        n_hops: int,
    ) -> Optional[np.ndarray]:
        """
        Perform n_hops of mean-aggregation graph convolution.

        Returns (N_nodes, C) float32 array of aggregated node features,
        or None if graph has < 2 nodes.
        """
        nodes = [G.nodes[n].get("data") for n in G.nodes if G.nodes[n].get("data") is not None]
        if len(nodes) < 2:
            return None

        N = len(nodes)
        C = nodes[0].dino_feature.shape[0]

        # Build initial feature matrix H: (N, C)
        H = np.stack([n.dino_feature for n in nodes], axis=0).astype(np.float32)  # (N, C)

        # Build adjacency from edges (undirected: treat all edges bidirectionally)
        id_to_idx = {n.id: i for i, n in enumerate(nodes)}
        adj = np.zeros((N, N), dtype=np.float32)
        for u, v in G.edges:
            i = id_to_idx.get(u)
            j = id_to_idx.get(v)
            if i is not None and j is not None:
                adj[i, j] = 1.0
                adj[j, i] = 1.0  # undirected

        # Degree vector (with self-loop to avoid division by zero)
        deg = adj.sum(axis=1) + 1.0  # (N,) add self

        # n_hops of mean-aggregation convolution:
        # H_new[i] = mean(neighbors(i) features + self feature)
        for _ in range(n_hops):
            # Neighborhood sum: A @ H
            neigh_sum = adj @ H            # (N, C)
            # Add self-feature (for self-loop)
            neigh_sum += H                  # (N, C)
            H = neigh_sum / deg[:, np.newaxis]  # normalize by degree+1

        # L2-normalize per node for cosine matching
        norms = np.linalg.norm(H, axis=1, keepdims=True) + 1e-8
        return (H / norms).astype(np.float32)

    @staticmethod
    def _bipartite_match_cost(
        q_feats: np.ndarray,  # (N_q, C) normalized
        r_feats: np.ndarray,  # (N_r, C) normalized
    ) -> float:
        """
        Hungarian-algorithm optimal bipartite matching cost.
        Cost = cosine distance = 1 - cosine_similarity.
        Returns mean matched cost in [0, 1].
        """
        from scipy.optimize import linear_sum_assignment
        # Cosine distance matrix: (N_q, N_r)
        cost = 1.0 - (q_feats @ r_feats.T)
        cost = np.clip(cost, 0.0, 2.0)
        row_ind, col_ind = linear_sum_assignment(cost)
        matched_costs = cost[row_ind, col_ind]

        # Penalty for unmatched nodes (missing/extra components)
        n_q, n_r  = len(q_feats), len(r_feats)
        n_matched = len(matched_costs)
        n_unmatched = abs(n_q - n_r)

        # Unmatched penalty = 0.5 (moderate anomaly signal for count mismatch)
        total_cost = (matched_costs.sum() + 0.5 * n_unmatched)
        total_n    = max(n_q, n_r)
        return float(np.clip(total_cost / (total_n + 1e-8), 0.0, 1.0))
