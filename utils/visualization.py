"""
Visualization utilities for anomaly maps and scene graphs.
"""

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from pathlib import Path


def overlay_anomaly_map(image: np.ndarray, anomaly_map: np.ndarray,
                        alpha: float = 0.5, colormap=cv2.COLORMAP_JET):
    """
    Overlay heat-map on original image using local-contrast normalization.

    Standard per-image min-max (map - min) / (max - min) is misleading for
    rotation-sensitive categories (e.g. screw): pose variation elevates the
    ENTIRE object uniformly, making the whole body appear red even when only
    a small region has an actual defect.

    Local-contrast (high-pass) normalization:
      1. Compute a smoothed "background" via large-kernel Gaussian blur.
         This captures the slow-varying "pose elevation" component.
      2. Subtract the smooth background: residual = clip(map - smooth, 0).
         Only patches that are LOCALLY elevated above their surroundings remain.
      3. Normalize the residual to [0,1].

    Result: a scratch on a screw head appears bright because it is MORE
    elevated than the surrounding screw threads — even if the whole screw is
    uniformly elevated relative to the image background. Board holes in the
    transistor background also get suppressed because they elevate uniformly,
    not locally.

    This normalization is ONLY for visualization — auroc_px is computed from
    the raw (unnormalized) anomaly maps.
    """
    h, w = anomaly_map.shape[:2]

    # Large-kernel Gaussian to estimate the slow-varying "pose elevation" baseline
    # sigma ≈ H/5 covers ~20% of image height — enough to average over the
    # entire object body while preserving local defect peaks
    sigma = max(h, w) / 5.0
    k_size = int(sigma * 6) | 1   # odd kernel, ~6σ wide
    smooth = cv2.GaussianBlur(anomaly_map, (k_size, k_size), sigma)

    # Residual: only locally elevated patches survive
    residual = np.clip(anomaly_map.astype(np.float32) - smooth, 0.0, None)

    # Normalize residual to [0,1]
    r_max = residual.max()
    if r_max > 1e-8:
        norm = residual / r_max
    else:
        # Fallback: plain min-max if map is perfectly uniform (pure normal image)
        lo, hi = anomaly_map.min(), anomaly_map.max()
        norm = (anomaly_map - lo) / max(hi - lo, 1e-8)
    norm = norm.clip(0.0, 1.0)

    # Resize anomaly map to image spatial dims if they differ
    img_h, img_w = image.shape[:2]
    if norm.shape[:2] != (img_h, img_w):
        norm = cv2.resize(norm, (img_w, img_h),
                          interpolation=cv2.INTER_LINEAR)
    heat    = cv2.applyColorMap((norm * 255).astype(np.uint8), colormap)
    heat    = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = (alpha * heat + (1 - alpha) * image).astype(np.uint8)
    return overlay


def visualize_result(image, anomaly_map, gt_mask=None,
                     score=None, save_path=None):
    ncols = 3 if gt_mask is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))

    axes[0].imshow(image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    overlay = overlay_anomaly_map(image, anomaly_map)
    axes[1].imshow(overlay)
    title = f"Anomaly Map"
    if score is not None:
        title += f"\nScore: {score:.3f}"
    axes[1].set_title(title)
    axes[1].axis("off")

    if gt_mask is not None:
        # Ensure gt_mask matches image spatial dimensions
        import cv2 as _cv2
        _gh, _gw = image.shape[:2]
        if gt_mask.shape[:2] != (_gh, _gw):
            gt_mask = _cv2.resize(
                gt_mask.astype(np.uint8), (_gw, _gh),
                interpolation=_cv2.INTER_NEAREST
            )
        axes[2].imshow(gt_mask, cmap="gray")
        axes[2].set_title("Ground Truth")
        axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def visualize_scene_graph(graph, save_path=None):
    """Draw scene graph with node labels and edge relations."""
    pos = nx.spring_layout(graph, seed=42)
    labels = {n: graph.nodes[n]["data"].label
              for n in graph.nodes if "data" in graph.nodes[n]}
    edge_labels = {(u, v): graph.edges[u, v]["data"].spatial_relation
                   for u, v in graph.edges if "data" in graph.edges[u, v]}

    fig, ax = plt.subplots(figsize=(10, 8))
    nx.draw_networkx(graph, pos, labels=labels,
                     node_color="lightblue", node_size=800,
                     font_size=9, ax=ax)
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels,
                                 font_size=7, ax=ax)
    ax.set_title("Scene Graph")
    ax.axis("off")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def save_component_masks(image, masks, labels, save_path):
    """Visualize each detected component mask."""
    n = len(masks) + 1
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")
    for i, (mask, label) in enumerate(zip(masks, labels)):
        axes[i + 1].imshow(mask, cmap="gray")
        axes[i + 1].set_title(label[:20])
        axes[i + 1].axis("off")
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=120)
    plt.close(fig)