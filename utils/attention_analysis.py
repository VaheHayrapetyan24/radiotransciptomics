"""
attention_analysis.py
─────────────────────────────────────────────────────────────────────────────
Cross-attention interpretability for RadiogenomicsTransformer.

After training, this module:
  1. Runs inference with return_attention=True on the test set
  2. Averages cross-attention maps across samples and decoder layers
  3. Produces a (G × T) radiomic-to-gene attention matrix
  4. Identifies top radiomic token groups per gene (and vice versa)
  5. Saves heatmaps and CSV reports to outputs/attention_maps/

Attention map shape from model: (B, G, T, n_dec_layers)
  B = batch size
  G = n_genes
  T = n_radiomic_tokens (one per semantic group)
  n_dec_layers = number of decoder layers

Interpretation:
  attention[b, g, t, l] = how much gene g in sample b attends to radiomic token t
                          in decoder layer l.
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

from utils.metrics import compute_metrics

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Extract attention maps from test set
# ─────────────────────────────────────────────────────────────────────────────


@torch.inference_mode()
def extract_attention_maps(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str = "cuda",
    aggregate_layers: str = "mean",  # "mean" | "last" | "all"
) -> dict[str, np.ndarray]:
    """
    Runs the full test/val loader and collects cross-attention maps.

    Returns
    -------
    dict with:
        attn_matrix   : (N_samples, G, T) — per-sample maps
        mean_attn     : (G, T) — averaged across samples (and layers if mean)
        preds         : (N_samples, G)
        targets       : (N_samples, G)
        sample_ids    : List[str]
    """
    model.eval()
    all_attn = []
    all_preds = []
    all_targets = []
    all_ids = []

    for batch in loader:
        ct = batch["ct_features"].to(device)
        rna = batch["rnaseq"]
        ids = batch["sample_id"]
        patch = batch.get("ct_patch")
        if patch is not None:
            patch = patch.to(device)

        out = model(ct, ct_patch=patch, return_attention=True)
        # attn: (B, G, T, n_layers)
        attn = out["cross_attention"].cpu().numpy()

        if aggregate_layers == "mean":
            attn = attn.mean(axis=-1)  # (B, G, T)
        elif aggregate_layers == "last":
            attn = attn[..., -1]  # (B, G, T)
        else:
            # keep all layers; downstream code handles it
            pass

        all_attn.append(attn)
        preds = out["predictions"].cpu()
        if "offset" in batch:  # clinical-residual model
            preds = preds + batch["offset"]
        all_preds.append(preds.numpy())
        all_targets.append(rna.numpy())
        all_ids.extend(ids)

    attn_matrix = np.vstack(all_attn)  # (N, G, T)
    mean_attn = attn_matrix.mean(axis=0)  # (G, T)

    return {
        "attn_matrix": attn_matrix,
        "mean_attn": mean_attn,
        "preds": np.vstack(all_preds),
        "targets": np.vstack(all_targets),
        "sample_ids": all_ids,
    }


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
    G, T = mean_attn.shape

    # Full matrix
    df_full = pd.DataFrame(mean_attn, index=gene_names, columns=token_names)

    # Top radiomic tokens per gene
    rows = []
    for g_idx, gene in enumerate(gene_names):
        attn_row = mean_attn[g_idx]
        top_t_idx = np.argsort(attn_row)[::-1][:top_k_radiomic]
        for rank, t_idx in enumerate(top_t_idx):
            rows.append(
                {
                    "gene": gene,
                    "rank": rank + 1,
                    "radiomic_token": token_names[t_idx],
                    "attention": float(attn_row[t_idx]),
                }
            )
    df_top_radiomic_per_gene = pd.DataFrame(rows)

    # Top genes per radiomic token
    rows = []
    for t_idx, token in enumerate(token_names):
        attn_col = mean_attn[:, t_idx]
        top_g_idx = np.argsort(attn_col)[::-1][:top_k_genes]
        for rank, g_idx in enumerate(top_g_idx):
            rows.append(
                {
                    "radiomic_token": token,
                    "rank": rank + 1,
                    "gene": gene_names[g_idx],
                    "attention": float(attn_col[g_idx]),
                }
            )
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
    top_n_genes: int = 100,
    figsize: tuple = (14, 18),
) -> None:
    """
    Heatmap of mean cross-attention (top-N genes by total attention × T tokens).
    """
    # Select top-N most attended genes
    gene_total_attn = mean_attn.sum(axis=1)
    top_gene_idx = np.argsort(gene_total_attn)[::-1][:top_n_genes]
    attn_subset = mean_attn[top_gene_idx]
    gene_subset = [gene_names[i] for i in top_gene_idx]

    fig, ax = plt.subplots(figsize=figsize)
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
    figsize: tuple = (9, 5),
) -> None:
    """Bar chart of overall radiomic token attention importance."""
    fig, ax = plt.subplots(figsize=figsize)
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
    figsize: tuple = (9, 5),
) -> None:
    """Histogram of per-gene Pearson r on the test set (genes with undefined r are skipped)."""
    per_gene_pearson = np.asarray(per_gene_pearson)
    per_gene_pearson = per_gene_pearson[~np.isnan(per_gene_pearson)]
    if per_gene_pearson.size == 0:
        logger.warning("All per-gene Pearson r are NaN — skipping histogram")
        return
    fig, ax = plt.subplots(figsize=figsize)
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
    output_dir: str = "outputs/attention_maps",
    device: str = "cuda",
    top_k_radiomic: int = 10,
    top_k_genes: int = 50,
) -> dict:
    """
    Full pipeline: extract → summarize → visualize → save CSV reports.
    Returns the extracted data dict.
    NOTE: metrics are NOT reprinted here — they are already printed by train.py
          using the main eval loop. Reprinting from this function would differ
          because return_attention=True changes which samples map to which batch
          boundaries in edge cases. Use data["preds"] / data["targets"] if you
          need metrics recomputed from attention-pass predictions.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("Extracting cross-attention maps from test set...")
    data = extract_attention_maps(model, test_loader, device=device)

    # Compute metrics quietly (used for histogram plot) — do NOT reprint
    metrics = compute_metrics(data["preds"], data["targets"], gene_names)

    # ── Attention summaries ───────────────────────────────────────────────────
    summary = build_attention_summary(
        data["mean_attn"],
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
        data["mean_attn"],
        gene_names,
        token_names,
        str(output_path / "attention_heatmap.png"),
    )
    plot_token_importance_bar(
        summary["df_token_importance"],
        str(output_path / "token_importance.png"),
    )
    plot_per_gene_pearson_histogram(
        metrics["per_gene_pearson"],
        str(output_path / "per_gene_pearson_hist.png"),
    )

    return {**data, **summary, "metrics": metrics}
