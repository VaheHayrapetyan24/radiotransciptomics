"""
Cross-attention interpretability for the RadiogenomicsTransformer (decoder head).

  1. Runs the test set with return_attention=True
  2. Averages the gene → token cross-attention over samples and decoder layers
  3. Writes the (G × T) matrix, the top tokens per gene, the top genes per token and the
     overall token importance as CSVs, plus a heatmap, a token bar chart and a histogram
     of the per-gene test Pearson r

The model returns attention as (B, G, T, n_decoder_layers): how much gene g of sample b
attends to token t in decoder layer l.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

HEATMAP_TOP_GENES = 100   # genes shown in the heatmap (most attended first)


@torch.inference_mode()
def mean_cross_attention(model: torch.nn.Module, loader: DataLoader, device: str = "cuda") -> np.ndarray:
    """(G, T) cross-attention averaged over decoder layers and all samples of ``loader``."""
    model.eval()
    per_sample_attention = []
    for batch in loader:
        patch = batch.get("ct_patch")
        if patch is not None:
            patch = patch.to(device)
        model_out = model(batch["ct_features"].to(device), ct_patch=patch, return_attention=True)
        per_sample_attention.append(model_out["cross_attention"].cpu().numpy().mean(axis=-1))
    return np.vstack(per_sample_attention).mean(axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Summary tables
# ─────────────────────────────────────────────────────────────────────────────


def build_attention_summary(
    mean_attn: np.ndarray,
    gene_names: list[str],
    token_names: list[str],
    top_k_radiomic: int = 10,
    top_k_genes: int = 50,
) -> dict:
    """
    Build human-readable summary DataFrames from the mean attention matrix.

    Parameters
    ----------
    mean_attn    : (G, T)
    gene_names   : length G
    token_names  : length T (radiomic group names)

    Returns
    -------
    dict with DataFrames:
        df_full               : (G, T) attention matrix as DataFrame
        df_top_radiomic_per_gene : for each gene, top-K radiomic tokens
        df_top_genes_per_token   : for each radiomic token, top-K genes
        df_token_importance      : overall importance of each radiomic token
    """
    # Full matrix
    df_full = pd.DataFrame(mean_attn, index=gene_names, columns=token_names)

    # Top radiomic tokens per gene
    rows = []
    for gene_pos, gene in enumerate(gene_names):
        gene_attention = mean_attn[gene_pos]
        for rank, token_pos in enumerate(np.argsort(gene_attention)[::-1][:top_k_radiomic]):
            rows.append({
                "gene": gene,
                "rank": rank + 1,
                "radiomic_token": token_names[token_pos],
                "attention": float(gene_attention[token_pos]),
            })
    df_top_radiomic_per_gene = pd.DataFrame(rows)

    # Top genes per radiomic token
    rows = []
    for token_pos, token in enumerate(token_names):
        token_attention = mean_attn[:, token_pos]
        for rank, gene_pos in enumerate(np.argsort(token_attention)[::-1][:top_k_genes]):
            rows.append({
                "radiomic_token": token,
                "rank": rank + 1,
                "gene": gene_names[gene_pos],
                "attention": float(token_attention[gene_pos]),
            })
    df_top_genes_per_token = pd.DataFrame(rows)

    # Overall token importance (mean attention per radiomic token across all genes)
    token_importance = mean_attn.mean(axis=0)
    df_token_importance = (
        pd.DataFrame(
            {
                "radiomic_token": token_names,
                "mean_attention": token_importance,
            }
        )
        .sort_values("mean_attention", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "df_full": df_full,
        "df_top_radiomic_per_gene": df_top_radiomic_per_gene,
        "df_top_genes_per_token": df_top_genes_per_token,
        "df_token_importance": df_token_importance,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Visualizations
# ─────────────────────────────────────────────────────────────────────────────


def plot_global_attention_heatmap(
    mean_attn: np.ndarray,
    gene_names: list[str],
    token_names: list[str],
    output_path: str,
    top_n_genes: int = HEATMAP_TOP_GENES,
) -> None:
    """
    Heatmap of mean cross-attention (top-N genes by total attention × T tokens).
    """
    top_gene_idx = np.argsort(mean_attn.sum(axis=1))[::-1][:top_n_genes]
    attn_subset = mean_attn[top_gene_idx]
    gene_subset = [gene_names[i] for i in top_gene_idx]

    _, ax = plt.subplots(figsize=(14, 18))
    sns.heatmap(
        attn_subset,
        xticklabels=token_names,
        yticklabels=gene_subset,
        cmap="YlOrRd",
        linewidths=0.3,
        ax=ax,
        cbar_kws={"label": "Mean cross-attention weight"},
    )
    ax.set_title(
        f"Cross-Attention: Top-{top_n_genes} Genes × Radiomic Token Groups",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax.set_xlabel("Radiomic Feature Group", fontsize=11)
    ax.set_ylabel("Gene", fontsize=11)
    plt.xticks(rotation=35, ha="right", fontsize=10)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved global attention heatmap → {output_path}")


def plot_token_importance_bar(
    df_token_importance: pd.DataFrame,
    output_path: str,
) -> None:
    """Bar chart of overall radiomic token attention importance."""
    _, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.Oranges(np.linspace(0.4, 0.9, len(df_token_importance))[::-1])
    bars = ax.barh(
        df_token_importance["radiomic_token"],
        df_token_importance["mean_attention"],
        color=colors,
    )
    ax.set_xlabel("Mean Cross-Attention Weight (averaged over genes)", fontsize=11)
    ax.set_title("Radiomic Token Group Importance", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    for bar, val in zip(bars, df_token_importance["mean_attention"]):
        ax.text(
            val + 0.0005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved token importance bar chart → {output_path}")


def plot_per_gene_pearson_histogram(
    per_gene_pearson: np.ndarray,
    output_path: str,
) -> None:
    """Histogram of per-gene Pearson r on the test set (genes with undefined r are skipped)."""
    per_gene_pearson = np.asarray(per_gene_pearson)
    per_gene_pearson = per_gene_pearson[~np.isnan(per_gene_pearson)]
    if per_gene_pearson.size == 0:
        logger.warning("All per-gene Pearson r are NaN — skipping histogram")
        return
    _, ax = plt.subplots(figsize=(9, 5))
    ax.hist(
        per_gene_pearson,
        bins=60,
        color="#2196F3",
        edgecolor="white",
        linewidth=0.5,
        alpha=0.85,
    )
    ax.axvline(
        np.median(per_gene_pearson),
        color="#E91E63",
        linewidth=2,
        label=f"Median r = {np.median(per_gene_pearson):.3f}",
    )
    ax.axvline(
        np.mean(per_gene_pearson),
        color="#FF9800",
        linewidth=2,
        linestyle="--",
        label=f"Mean r = {np.mean(per_gene_pearson):.3f}",
    )
    ax.set_xlabel("Per-Gene Pearson Correlation (r)", fontsize=11)
    ax.set_ylabel("Number of Genes", fontsize=11)
    ax.set_title(
        "Distribution of Per-Gene Pearson r — Test Set", fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved per-gene Pearson histogram → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Run full interpretability pipeline
# ─────────────────────────────────────────────────────────────────────────────


def run_attention_analysis(
    model: torch.nn.Module,
    test_loader: DataLoader,
    gene_names: list[str],
    token_names: list[str],
    per_gene_pearson: np.ndarray,
    output_dir: Path,
    device: str = "cuda",
    top_k_radiomic: int = 10,
    top_k_genes: int = 50,
) -> None:
    """
    Attention maps of the test set → CSV reports and plots in ``output_dir``.
    ``per_gene_pearson`` (test metrics, in ``gene_names`` order) is only plotted.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("Extracting cross-attention maps from test set...")
    mean_attn = mean_cross_attention(model, test_loader, device=device)

    # ── Attention summaries ───────────────────────────────────────────────────
    summary = build_attention_summary(
        mean_attn,
        gene_names,
        token_names,
        top_k_radiomic=top_k_radiomic,
        top_k_genes=top_k_genes,
    )

    # ── Save CSVs ─────────────────────────────────────────────────────────────
    summary["df_full"].to_csv(output_path / "attention_matrix_full.csv")
    summary["df_top_radiomic_per_gene"].to_csv(
        output_path / "top_radiomic_per_gene.csv", index=False
    )
    summary["df_top_genes_per_token"].to_csv(
        output_path / "top_genes_per_radiomic_token.csv", index=False
    )
    summary["df_token_importance"].to_csv(
        output_path / "radiomic_token_importance.csv", index=False
    )
    logger.info(f"Saved attention CSV reports → {output_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_global_attention_heatmap(
        mean_attn,
        gene_names,
        token_names,
        str(output_path / "attention_heatmap.png"),
    )
    plot_token_importance_bar(
        summary["df_token_importance"],
        str(output_path / "token_importance.png"),
    )
    plot_per_gene_pearson_histogram(per_gene_pearson, str(output_path / "per_gene_pearson_hist.png"))
