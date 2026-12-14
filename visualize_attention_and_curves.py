"""Core attention heatmap visualization and layer-wise attention curve plotting (Figs. 1b, 2, 3, 5).

Operates on extracted attention weight tensors / hidden states or saved JSON statistics,
without bundling full MLLM model wrappers or evaluation pipelines.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def downsample_attention_matrix(mat: np.ndarray, group_size: int = 16) -> np.ndarray:
    """Average-pool a square (N_v, N_v) visual attention matrix into token groups (Fig. 2)."""
    n = mat.shape[0]
    n_groups = max(1, n // group_size)
    trimmed = mat[: n_groups * group_size, : n_groups * group_size]
    return trimmed.reshape(n_groups, group_size, n_groups, group_size).mean(axis=(1, 3))


def compute_token_cosine_similarity(visual_hidden_states: np.ndarray, num_tokens: int = 64) -> np.ndarray:
    """Compute token-to-token cosine similarity matrix over visual hidden states (Fig. 1b)."""
    feats = visual_hidden_states[:num_tokens].astype(np.float32)
    norms = np.linalg.norm(feats, axis=-1, keepdims=True).clip(min=1e-8)
    feats_norm = feats / norms
    return np.clip(feats_norm @ feats_norm.T, 0.0, 1.0)


def compute_img2img_stats_per_layer(
    layer_attn_maps: Sequence[np.ndarray],
    orig_visual_mask: np.ndarray,
    keep_mask: Optional[np.ndarray],
    merge_layer: int,
) -> Dict[str, List[float]]:
    """Compute layer-wise Mean, Max, and Mean Row Entropy of Img->Img attention (Fig. 5 right).

    Args:
        layer_attn_maps: Sequence of head-averaged (N_l, N_l) attention matrices per layer.
        orig_visual_mask: 1D boolean mask (N,) of visual tokens before merging.
        keep_mask: Optional 1D boolean mask (N,) of kept tokens after layer l* merging.
        merge_layer: 1-indexed merge layer l*.
    """
    vis_pre = orig_visual_mask.astype(bool)
    vis_post = vis_pre[keep_mask.astype(bool)] if keep_mask is not None else vis_pre

    means: List[float] = []
    maxes: List[float] = []
    entropies: List[float] = []

    for layer_idx, attn_avg in enumerate(layer_attn_maps):
        cur_vis = vis_pre if (keep_mask is None or layer_idx <= merge_layer - 1) else vis_post
        vis_idx = np.where(cur_vis)[0]
        sub = attn_avg[np.ix_(vis_idx, vis_idx)].astype(np.float64)

        means.append(float(sub.mean()))
        maxes.append(float(sub.max()))

        row_probs = sub / np.clip(sub.sum(axis=-1, keepdims=True), 1e-12, None)
        row_ent = -(row_probs * np.log(np.clip(row_probs, 1e-12, None))).sum(axis=-1)
        entropies.append(float(row_ent.mean()))

    return {"mean": means, "max": maxes, "entropy": entropies}


def project_attention_to_base_grid(
    attn_avg: np.ndarray,
    orig_visual_mask: np.ndarray,
    orig_prompt_mask: np.ndarray,
    keep_mask: Optional[np.ndarray] = None,
    post_merge_layer: bool = False,
) -> np.ndarray:
    """Project prompt-to-visual attention onto the 2D global base-view patch grid (Fig. 5 left).

    When `post_merge_layer=True` and `keep_mask` is provided, scores of surviving visual tokens
    are scattered back to their original spatial patch coordinates before reshaping.
    """
    orig_vis_idx = np.where(orig_visual_mask.astype(bool))[0]
    n_vis_orig = len(orig_vis_idx)

    if post_merge_layer and keep_mask is not None:
        km = keep_mask.astype(bool)
        vis_idx_l = np.where(orig_visual_mask.astype(bool)[km])[0]
        dec_idx_l = np.where(orig_prompt_mask.astype(bool)[km])[0]
        kept_scores = attn_avg[np.ix_(dec_idx_l, vis_idx_l)].sum(axis=0)

        full_vis_scores = np.zeros(n_vis_orig, dtype=np.float32)
        full_vis_scores[km[orig_vis_idx]] = kept_scores
    else:
        dec_idx_l = np.where(orig_prompt_mask.astype(bool))[0]
        full_vis_scores = attn_avg[np.ix_(dec_idx_l, orig_vis_idx)].sum(axis=0).astype(np.float32)

    grid_side = 14 if n_vis_orig >= 196 else int(math.isqrt(n_vis_orig))
    return full_vis_scores[: grid_side * grid_side].reshape(grid_side, grid_side)


def plot_token_cosine_similarity(sim_matrix: np.ndarray, output_path: Path) -> None:
    """Plot Fig. 1(b): Token-to-Token Cosine Similarity heatmap."""
    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=300)
    im = ax.imshow(sim_matrix, cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_title("Token-to-Token Cosine Similarity", fontsize=13)
    ax.set_xlabel("Tokens", fontsize=11)
    ax.set_ylabel("Tokens", fontsize=11)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("cosine similarity", fontsize=11)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_layer_attention_maps(
    layer_mats: Dict[int, np.ndarray],
    output_path: Path,
    group_size: int = 16,
) -> None:
    """Plot Fig. 2: Layer-wise visual attention heatmaps (Layers 1, 4, 8, 24)."""
    layers = sorted(layer_mats.keys())
    ncols = 2
    nrows = math.ceil(len(layers) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.4 * nrows), dpi=300)
    axes_flat = np.array(axes).reshape(-1)

    for idx, layer_1idx in enumerate(layers):
        ax = axes_flat[idx]
        pooled = downsample_attention_matrix(layer_mats[layer_1idx], group_size=group_size)
        im = ax.imshow(pooled, cmap="viridis", aspect="auto")
        ax.set_title(f"Layer {layer_1idx}", fontsize=13)
        ax.set_xlabel(f"Image Token Groups (each = {group_size} tokens)", fontsize=9)
        ax.set_ylabel("Query Token Group", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for idx in range(len(layers), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_token_type_attention_curve(
    system_weights: Sequence[float],
    image_weights: Sequence[float],
    user_weights: Sequence[float],
    output_path: Path,
    model_label: str = "LaViDa",
) -> None:
    """Plot Fig. 3: System / Image / User -> Output attention weights across layers."""
    layers = np.arange(1, len(system_weights) + 1)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    ax.plot(layers, system_weights, "-o", markersize=4, linewidth=1.3, label="System Weight", color="#1f77b4")
    ax.plot(layers, image_weights, "-s", markersize=4, linewidth=1.3, label="Image Weight", color="#ff7f0e")
    ax.plot(layers, user_weights, "-^", markersize=4, linewidth=1.3, label="User Weight", color="#2ca02c")
    ax.set_title(f"System/Image/User Token \u2192 Output Token Attention ({model_label})", fontsize=12)
    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("Sum weight", fontsize=11)
    ax.set_xticks(np.arange(1, len(system_weights) + 1, 5))
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_img2img_attention_stats(
    slg_stats: Dict[str, List[float]],
    vanilla_stats: Dict[str, List[float]],
    merge_layer: int,
    output_path: Path,
) -> None:
    """Plot Fig. 5 (right): Layer-wise Mean, Max, and Row Entropy of Img->Img attention."""
    num_layers = len(vanilla_stats["mean"])
    layers = np.arange(num_layers)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 6.8), dpi=300)
    configs = [
        (f"SLG-ToMe (Merge Layer = {merge_layer})", slg_stats, merge_layer),
        ("LaViDa", vanilla_stats, num_layers - 1),
    ]
    metric_specs = [
        ("mean", "Mean Img\u2192Img Attn", "#1f77b4", "o", (0.0, max(0.0025, max(slg_stats["mean"] + vanilla_stats["mean"]) * 1.1))),
        ("max", "Max Img\u2192Img Attn", "#ff7f0e", "s", (0.0, max(0.6, max(slg_stats["max"] + vanilla_stats["max"]) * 1.1))),
        ("entropy", "Mean Row Entropy", "#2ca02c", "^", (3.5, max(7.0, max(slg_stats["entropy"] + vanilla_stats["entropy"]) * 1.05))),
    ]

    for row, (row_title, stats, vline_x) in enumerate(configs):
        for col, (key, title, color, marker, ylim) in enumerate(metric_specs):
            ax = axes[row, col]
            ax.plot(layers, stats[key], f"-{marker}", color=color, markersize=4, linewidth=1.3)
            ax.axvline(x=vline_x, color="red", linestyle="--", linewidth=1.1, alpha=0.8)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("Layer", fontsize=10)
            ax.set_ylim(*ylim)
            ax.grid(alpha=0.25)
        axes[row, 1].text(
            0.5, 1.18, row_title, transform=axes[row, 1].transAxes,
            ha="center", va="bottom", fontsize=13, fontweight="bold",
        )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def overlay_cam_on_image(image: Image.Image, heatmap_2d: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Upsample a 2D attention heatmap and alpha-blend with an RGB image (Fig. 5 left)."""
    img_np = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = img_np.shape[:2]

    hm = heatmap_2d.astype(np.float32)
    hm_min, hm_max = float(hm.min()), float(hm.max())
    hm = (hm - hm_min) / (hm_max - hm_min + 1e-8) if hm_max > hm_min else np.zeros_like(hm)

    hm_img = Image.fromarray((hm * 255.0).clip(0, 255).astype(np.uint8)).resize((w, h), resample=Image.BILINEAR)
    hm_up = np.asarray(hm_img, dtype=np.float32) / 255.0
    colored = plt.get_cmap("jet")(hm_up)[..., :3]
    return np.clip((1.0 - alpha) * img_np + alpha * colored, 0.0, 1.0)


def plot_attention_cam_grid(
    images: Sequence[Image.Image],
    method_heatmaps: Dict[str, List[np.ndarray]],
    output_path: Path,
) -> None:
    """Plot Fig. 5 (left): Original | LaViDa | D3ToM | SLG-ToMe visual attention overlays."""
    methods = list(method_heatmaps.keys())
    nrows, ncols = len(images), 1 + len(methods)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows), dpi=300)
    axes_2d = np.array(axes).reshape(nrows, ncols)

    col_titles = ["Original"] + methods
    for r, img in enumerate(images):
        axes_2d[r, 0].imshow(img.convert("RGB"))
        axes_2d[r, 0].axis("off")
        if r == 0:
            axes_2d[r, 0].set_title(col_titles[0], fontsize=13, fontweight="bold")
        for c, m in enumerate(methods, start=1):
            axes_2d[r, c].imshow(overlay_cam_on_image(img, method_heatmaps[m][r], alpha=0.5))
            axes_2d[r, c].axis("off")
            if r == 0:
                axes_2d[r, c].set_title(col_titles[c], fontsize=13, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-plot layer-wise attention curves from saved JSON statistics.")
    parser.add_argument("--from-json", type=str, required=True, help="JSON containing saved layer-wise attention stats.")
    parser.add_argument("--output-dir", type=str, default="outputs/figures")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.from_json, "r", encoding="utf-8") as f:
        stats = json.load(f)

    if "fig3_token_type_attention" in stats:
        f3 = stats["fig3_token_type_attention"]
        plot_token_type_attention_curve(
            f3["system"], f3["image"], f3["user"], out_dir / "fig3_token_type_attention.png"
        )
    if "fig5_img2img_stats" in stats:
        f5 = stats["fig5_img2img_stats"]
        plot_img2img_attention_stats(
            f5["slg_tome"], f5["vanilla"], int(stats.get("merge_layer", 4)), out_dir / "fig5_img2img_attention_stats.png"
        )
    print(f"Saved attention curve figures to {out_dir}")


if __name__ == "__main__":
    main()
