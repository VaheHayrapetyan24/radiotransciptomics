"""
metrics.py
─────────────────────────────────────────────────────────────────────────────
Evaluation metrics for transcriptomic prediction. All functions take numpy
arrays shaped (N_samples, N_genes) and are vectorized over genes / samples.

  - MSE / RMSE / MAE (overall)
  - Per-gene Pearson / Spearman r and R²  (across samples, one value per gene)
  - Per-sample Pearson r                 (across genes, one value per sample)
  - Per-gene permutation p-values

Correlations are NaN when either side is constant (a collapsed prediction is
a failure mode, not "zero correlation").
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)

_EPS = 1e-10


def pearson_along(a: np.ndarray, b: np.ndarray, axis: int = 0) -> np.ndarray:
    """Pearson r between ``a`` and ``b`` along ``axis`` (NaN where either is constant).
    ``b`` may carry extra leading dims that broadcast against ``a``."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a_c = a - a.mean(axis=axis, keepdims=True)
    b_c = b - b.mean(axis=axis, keepdims=True)
    a_n = np.sqrt((a_c ** 2).sum(axis=axis))
    b_n = np.sqrt((b_c ** 2).sum(axis=axis))
    n = a.shape[axis]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (a_c * b_c).sum(axis=axis) / (a_n * b_n)
    const = (a_n / np.sqrt(n) < _EPS) | (b_n / np.sqrt(n) < _EPS)
    return np.where(const, np.nan, np.clip(r, -1.0, 1.0))


def spearman_along(a: np.ndarray, b: np.ndarray, axis: int = 0) -> np.ndarray:
    """Spearman ρ = Pearson r of the (average-tie) ranks."""
    return pearson_along(rankdata(a, axis=axis), rankdata(b, axis=axis), axis=axis)


def r2_per_gene(targets: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """Per-gene R², clipped to [-1, 1]; NaN for constant predictions or targets
    (unclipped R² of a near-constant prediction can reach -1e12 and breaks means)."""
    ss_res = ((targets - preds) ** 2).sum(axis=0)
    ss_tot = ((targets - targets.mean(axis=0)) ** 2).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.clip(1.0 - ss_res / ss_tot, -1.0, 1.0)
    bad = (preds.std(axis=0) < _EPS) | (ss_tot < _EPS)
    return np.where(bad, np.nan, r2)


def _nanstat(fn, x: np.ndarray) -> float:
    """nanmean / nanmedian that returns 0.0 (instead of NaN + a warning) when all are NaN."""
    return 0.0 if np.all(np.isnan(x)) else float(fn(x))


def compute_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    gene_names: list[str] | None = None,
) -> dict:
    """Full metric suite for (N, G) predictions/targets: scalars + per-gene/per-sample arrays."""
    preds = np.asarray(preds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    assert preds.shape == targets.shape, (preds.shape, targets.shape)

    mse = mean_squared_error(targets, preds)
    mae = mean_absolute_error(targets, preds)

    per_gene_pearson = pearson_along(targets, preds, axis=0)
    per_gene_spearman = spearman_along(targets, preds, axis=0)
    per_gene_r2 = r2_per_gene(targets, preds)
    per_sample_pearson = pearson_along(targets, preds, axis=1)

    pg_for_frac = np.nan_to_num(per_gene_pearson, nan=0.0)  # collapsed gene = no signal

    results = {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mae),
        "mean_per_gene_pearson": _nanstat(np.nanmean, per_gene_pearson),
        "median_per_gene_pearson": _nanstat(np.nanmedian, per_gene_pearson),
        "mean_per_gene_spearman": _nanstat(np.nanmean, per_gene_spearman),
        "median_per_gene_spearman": _nanstat(np.nanmedian, per_gene_spearman),
        "mean_per_gene_r2": _nanstat(np.nanmean, per_gene_r2),
        "mean_per_sample_pearson": _nanstat(np.nanmean, per_sample_pearson),
        "median_per_sample_pearson": _nanstat(np.nanmedian, per_sample_pearson),
        "frac_genes_r_pos": float((pg_for_frac > 0).mean()),
        "frac_genes_r_gt_05": float((pg_for_frac > 0.5).mean()),
        "n_collapsed_genes": int(np.isnan(per_gene_pearson).sum()),
        "per_gene_pearson": per_gene_pearson,
        "per_gene_spearman": per_gene_spearman,
        "per_gene_r2": per_gene_r2,
        "per_sample_pearson": per_sample_pearson,
    }
    if gene_names is not None:
        results["gene_names"] = gene_names
    return results


def _random_permutations(rng: np.random.Generator, k: int, groups: np.ndarray | None,
                         n: int) -> np.ndarray:
    """(k, n) row permutations; with ``groups``, rows are only shuffled within their group."""
    keys = rng.random((k, n))
    if groups is not None:
        # Sorting by (group, random key) shuffles inside each group. Rows must be
        # stored group-contiguously so that position i receives a row of its own group.
        keys = keys + groups[None].astype(np.float64)
    return np.argsort(keys, axis=1)


def permutation_pvalues(
    preds: np.ndarray,
    targets: np.ndarray,
    n_permutations: int = 1000,
    seed: int = 0,
    chunk: int = 100,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    One-sided per-gene permutation test of H0: per-gene Pearson r ≤ chance.

    The patient rows of ``targets`` are permuted jointly (the same permutation for
    every gene, preserving gene–gene correlation), and the observed per-gene r is
    compared with the r obtained under each permutation:

        p_g = (1 + #{perm: r_perm_g >= r_obs_g}) / (1 + n_permutations)

    ``groups`` (e.g. CV fold per row; rows must be contiguous per group) restricts
    the shuffling to within each group (stratified permutation).

    Returns (r_obs, p). Genes with an undefined r (constant prediction) get p = 1.
    The smallest attainable p is 1 / (1 + n_permutations).
    """
    rng = np.random.default_rng(seed)
    preds = np.asarray(preds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    n = targets.shape[0]
    if groups is not None:
        groups = np.asarray(groups)
        if np.any(np.diff(groups) < 0):
            raise ValueError("rows must be sorted (contiguous) by group")

    r_obs = pearson_along(targets, preds, axis=0)               # (G,)

    # Column means and norms do not change when rows are permuted, so each
    # permuted r is a dot product of the unit-normalised, centred columns.
    def unit(x):
        xc = x - x.mean(axis=0)
        nrm = np.linalg.norm(xc, axis=0)
        return np.divide(xc, nrm, out=np.zeros_like(xc), where=nrm > 0).astype(np.float32)

    t_u, p_u = unit(targets), unit(preds)
    exceed = np.zeros(r_obs.shape)
    thr = np.nan_to_num(r_obs, nan=np.inf).astype(np.float32) - 1e-6  # tolerance for float32 ties
    for start in range(0, n_permutations, chunk):
        k = min(chunk, n_permutations - start)
        perms = _random_permutations(rng, k, groups, n)          # (k, N)
        r_perm = np.einsum("kng,ng->kg", t_u[perms], p_u, optimize=True)
        exceed += (r_perm >= thr[None]).sum(axis=0)

    p = (1.0 + exceed) / (1.0 + n_permutations)
    p = np.where(np.isnan(r_obs), 1.0, p)
    return r_obs, p


def get_metrics_summary(metrics: dict, split: str = "test") -> str:
    collapsed = metrics.get("n_collapsed_genes", 0)
    collapsed_line = (
        f"\n    [!] Collapsed genes (constant prediction): {collapsed}" if collapsed else ""
    )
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
    Genes with r > 0.5        : {metrics["frac_genes_r_gt_05"] * 100:.1f}%{collapsed_line}
{"─" * 50}
"""


def print_and_save_metrics_summary(
    metrics: dict,
    output_dir: Path,
    split: str = "test",
    filename: str = "test_metrics.txt",
):
    summary = get_metrics_summary(metrics, split=split)
    logger.info(summary)
    (Path(output_dir) / filename).write_text(summary)
