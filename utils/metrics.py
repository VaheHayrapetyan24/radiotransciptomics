"""
metrics.py
─────────────────────────────────────────────────────────────────────────────
Evaluation metrics for transcriptomic prediction.

Metrics computed:
  - MSE / MAE (overall)
  - Per-gene Pearson r  (correlation across samples for each gene)
  - Per-sample Pearson r (correlation across genes for each sample — profile shape)
  - Per-gene Spearman r
  - Per-gene R²
  - Median / mean of per-gene and per-sample Pearson r

All functions accept numpy arrays shaped (N_samples, N_genes).
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("metrics")


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² clipped to [-1, 1] and returning NaN for constant predictions.
    Unclipped R² can reach -trillions when predictions are nearly constant
    but targets vary — that number is meaningless and breaks nanmean."""
    if np.std(y_pred) < 1e-10:
        return float("nan")  # collapsed prediction
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-10:
        return float("nan")  # constant target
    r2 = 1.0 - ss_res / ss_tot
    return float(np.clip(r2, -1.0, 1.0))  # clip extreme negatives to -1


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Returns NaN when either array is constant — constant predictions
    are a model failure mode and should not be silently counted as 0 correlation.
    Checks std before calling scipy to avoid ConstantInputWarning."""
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(pearsonr(a, b)[0])


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-10 or np.std(b) < 1e-10:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(a, b).correlation)


def compute_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    gene_names: list[str] | None = None,
) -> dict:
    """
    Compute full suite of metrics.

    Parameters
    ----------
    preds   : (N, G)
    targets : (N, G)

    Returns
    -------
    dict with scalar summaries and per-gene / per-sample arrays
    """
    N, G = preds.shape
    assert targets.shape == (N, G)

    # ── Overall ───────────────────────────────────────────────────────────────
    mse = mean_squared_error(targets.ravel(), preds.ravel())
    mae = mean_absolute_error(targets.ravel(), preds.ravel())

    # ── Per-gene metrics (N samples per gene) ─────────────────────────────────
    per_gene_pearson = np.array(
        [_safe_pearson(targets[:, g], preds[:, g]) for g in range(G)]
    )
    per_gene_spearman = np.array(
        [_safe_spearman(targets[:, g], preds[:, g]) for g in range(G)]
    )
    per_gene_r2 = np.array([_safe_r2(targets[:, g], preds[:, g]) for g in range(G)])

    # ── Per-sample metrics (G genes per sample) ───────────────────────────────
    per_sample_pearson = np.array(
        [_safe_pearson(targets[i, :], preds[i, :]) for i in range(N)]
    )

    # Count how many genes had constant predictions (model collapse indicator)
    n_collapsed = int(np.isnan(per_gene_pearson).sum())
    if n_collapsed > 0 and n_collapsed == G:
        # All genes collapsed — fall back to 0.0 so training doesn't nan-out
        mean_pg_pearson = 0.0
        median_pg_pearson = 0.0
    else:
        mean_pg_pearson = float(np.nanmean(per_gene_pearson))
        median_pg_pearson = float(np.nanmedian(per_gene_pearson))

    # Same for spearman
    mean_pg_spearman = (
        float(np.nanmean(per_gene_spearman))
        if not np.all(np.isnan(per_gene_spearman))
        else 0.0
    )

    # Per-sample: if prediction is constant across genes, per-sample corr is also nan — use 0
    mean_ps_pearson = (
        float(np.nanmean(per_sample_pearson))
        if not np.all(np.isnan(per_sample_pearson))
        else 0.0
    )
    median_ps_pearson = (
        float(np.nanmedian(per_sample_pearson))
        if not np.all(np.isnan(per_sample_pearson))
        else 0.0
    )

    # For frac_genes stats, treat nan as 0 (collapsed gene = no signal)
    pg_pearson_for_frac = np.where(np.isnan(per_gene_pearson), 0.0, per_gene_pearson)

    results = {
        # Scalars
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mae),
        "mean_per_gene_pearson": mean_pg_pearson,
        "median_per_gene_pearson": median_pg_pearson,
        "mean_per_gene_spearman": mean_pg_spearman,
        "median_per_gene_spearman": float(np.nanmedian(per_gene_spearman))
        if not np.all(np.isnan(per_gene_spearman))
        else 0.0,
        "mean_per_gene_r2": float(np.nanmean(per_gene_r2)),
        "mean_per_sample_pearson": mean_ps_pearson,
        "median_per_sample_pearson": median_ps_pearson,
        "frac_genes_r_pos": float((pg_pearson_for_frac > 0).mean()),
        "frac_genes_r_gt_05": float((pg_pearson_for_frac > 0.5).mean()),
        "n_collapsed_genes": n_collapsed,
        # Arrays
        "per_gene_pearson": per_gene_pearson,
        "per_gene_spearman": per_gene_spearman,
        "per_gene_r2": per_gene_r2,
        "per_sample_pearson": per_sample_pearson,
    }

    if gene_names is not None:
        results["gene_names"] = gene_names

    return results


def get_metrics_summary(metrics: dict, split: str = "test") -> str:
    collapsed = metrics.get("n_collapsed_genes", 0)
    return f"""
{"─" * 50}
  Evaluation — {split.upper()} SET
{"─" * 50}
    MSE                       : {metrics["mse"]:.4f}
    RMSE                      : {metrics["rmse"]:.4f}
    MAE                       : {metrics["mae"]:.4f}
    Mean per-gene Pearson r   : {metrics["mean_per_gene_pearson"]:.4f}
    Median per-gene Pearson r : {metrics["median_per_gene_pearson"]:.4f}
    Mean per-sample Pearson r : {metrics["mean_per_sample_pearson"]:.4f}
    Median per-sample Pearson : {metrics["median_per_sample_pearson"]:.4f}
    Mean per-gene Spearman r  : {metrics["mean_per_gene_spearman"]:.4f}
    Mean per-gene R²          : {metrics["mean_per_gene_r2"]:.4f}
    Genes with r > 0          : {metrics["frac_genes_r_pos"] * 100:.1f}%
    Genes with r > 0.5        : {metrics["frac_genes_r_gt_05"] * 100:.1f}%
    {f"  [!] Collapsed genes (const pred): {collapsed} — model predicts flat output for these" if collapsed > 0 else ""}
{"─" * 50}
"""


def print_and_save_metrics_summary(
        metrics: dict, 
        output_dir: Path,
        split: str = "test"
):
    test_metrics_summary = get_metrics_summary(metrics, split=split)
    logger.info(test_metrics_summary)

    test_metrics_path = output_dir / "test_metrics.txt"
    with open(test_metrics_path, "w") as f:
        f.write(test_metrics_summary)
        f.close()
