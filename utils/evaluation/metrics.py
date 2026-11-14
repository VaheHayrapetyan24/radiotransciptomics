"""
Evaluation metrics for expression prediction. All functions take numpy arrays shaped
(N_samples, N_genes) and are vectorized over genes / samples.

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
import pandas as pd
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
    a_norm = np.sqrt((a_c ** 2).sum(axis=axis))
    b_norm = np.sqrt((b_c ** 2).sum(axis=axis))
    n_obs = a.shape[axis]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (a_c * b_c).sum(axis=axis) / (a_norm * b_norm)
    is_constant = (a_norm / np.sqrt(n_obs) < _EPS) | (b_norm / np.sqrt(n_obs) < _EPS)
    return np.where(is_constant, np.nan, np.clip(r, -1.0, 1.0))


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


def compute_metrics(preds: np.ndarray, targets: np.ndarray) -> dict:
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

    per_gene_pearson_nan_as_zero = np.nan_to_num(per_gene_pearson, nan=0.0)  # collapsed = no signal

    return {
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
        "frac_genes_r_pos": float((per_gene_pearson_nan_as_zero > 0).mean()),
        "frac_genes_r_gt_05": float((per_gene_pearson_nan_as_zero > 0.5).mean()),
        "n_collapsed_genes": int(np.isnan(per_gene_pearson).sum()),
        "per_gene_pearson": per_gene_pearson,
        "per_gene_spearman": per_gene_spearman,
        "per_gene_r2": per_gene_r2,
        "per_sample_pearson": per_sample_pearson,
    }


def save_per_gene_and_sample_metrics(output_dir: Path, preds: np.ndarray, targets: np.ndarray,
                                     sample_ids: list[str], gene_names: list[str]
                                     ) -> tuple[pd.DataFrame, dict]:
    """
    Compute the metrics and write per_gene_metrics.csv and per_sample_metrics.csv (each
    sorted by Pearson r, best first). Returns (per-gene table, metrics).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(preds, targets)

    per_gene_df = pd.DataFrame({
        "gene": gene_names,
        "pearson_r": metrics["per_gene_pearson"],
        "spearman_r": metrics["per_gene_spearman"],
        "r2": metrics["per_gene_r2"],
    }).sort_values("pearson_r", ascending=False).reset_index(drop=True)
    per_gene_csv = output_dir / "per_gene_metrics.csv"
    per_gene_df.to_csv(per_gene_csv, index=False, float_format="%.6f")
    logger.info(f"Per-gene metrics saved → {per_gene_csv}  ({len(per_gene_df)} genes)")

    per_sample_df = pd.DataFrame({
        "sample_id": sample_ids,
        "pearson_r": metrics["per_sample_pearson"],
    }).sort_values("pearson_r", ascending=False).reset_index(drop=True)
    per_sample_csv = output_dir / "per_sample_metrics.csv"
    per_sample_df.to_csv(per_sample_csv, index=False, float_format="%.6f")
    logger.info(f"Per-sample metrics saved → {per_sample_csv}  ({len(per_sample_df)} samples)")

    return per_gene_df, metrics


def _resolve_device(device: str, bytes_per_perm: int) -> str:
    """'auto' → CUDA if available with room for at least 64 permutations per chunk."""
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if 0.5 * free >= 64 * bytes_per_perm:
            return "cuda"
    return "cpu"


def _chunk_size(device: str, bytes_per_perm: int, cpu_budget: int = 512 * 2**20) -> int:
    """Permutations per chunk. Each chunk materialises the gathered (k, N, G) float32
    tensor AND einsum's contiguous working copy of it, so the budget is a quarter of
    the free memory (two copies + headroom for other processes / fragmentation)."""
    import torch
    budget = 0.25 * torch.cuda.mem_get_info()[0] if device.startswith("cuda") else cpu_budget
    return int(max(1, min(4096, budget // max(bytes_per_perm, 1))))


def permutation_pvalues(
    preds: np.ndarray,
    targets: np.ndarray,
    n_permutations: int = 1000,
    seed: int = 0,
    groups: np.ndarray | None = None,
    device: str = "auto",
    stop_exceed: int | None = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """
    One-sided per-gene permutation test of H0: per-gene Pearson r ≤ chance.

    The patient rows of ``targets`` are permuted jointly (the same permutation for
    every gene, preserving gene–gene correlation) and the observed per-gene r is
    compared with the r under each permutation.

    ``groups`` (e.g. CV fold per row; rows must be contiguous per group) restricts
    the shuffling to within each group (stratified permutation).

    ``device``: 'auto' (CUDA when enough GPU memory is free, else CPU), 'cuda' or 'cpu'.
    Chunk sizes adapt to the free memory.

    Adaptive stopping (Besag & Clifford 1991, sequential Monte Carlo p-values):
    a gene stops being permuted once ``stop_exceed`` permuted r have reached its
    observed r; its p-value is then exceed / n_done, which is ≥ stop_exceed / n_done
    and therefore far from any significance threshold. Genes that never reach
    ``stop_exceed`` run all ``n_permutations`` and get the usual
        p = (1 + exceed) / (1 + n_permutations),
    so the smallest attainable p is still 1 / (1 + n_permutations).
    ``stop_exceed=None`` disables stopping (plain fixed-n test).

    Returns (r_obs, p). Genes with an undefined r (constant prediction) get p = 1.
    """
    import torch

    preds = np.asarray(preds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    n_samples, n_genes = targets.shape
    if groups is not None:
        groups = np.asarray(groups)
        if np.any(np.diff(groups) < 0):
            raise ValueError("rows must be sorted (contiguous) by group")

    r_obs = pearson_along(targets, preds, axis=0)               # (G,)

    # Column means and norms do not change when rows are permuted, so each
    # permuted r is a dot product of the unit-normalised, centred columns.
    def center_and_normalize(columns):
        centered = columns - columns.mean(axis=0)
        norms = np.linalg.norm(centered, axis=0)
        return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)

    device = _resolve_device(device, 4 * n_samples * n_genes)
    targets_unit = torch.as_tensor(center_and_normalize(targets), dtype=torch.float32, device=device)
    preds_unit = torch.as_tensor(center_and_normalize(preds), dtype=torch.float32, device=device)
    # float32 tie tolerance
    r_threshold = torch.as_tensor(r_obs - 1e-6, dtype=torch.float32, device=device)
    group_sort_key = (torch.as_tensor(groups, dtype=torch.float32, device=device)[None]
                      if groups is not None else None)
    rng = torch.Generator(device=device).manual_seed(int(seed))

    exceed = np.zeros(n_genes, dtype=np.int64)
    n_done = np.zeros(n_genes, dtype=np.int64)
    stopped = np.zeros(n_genes, dtype=bool)
    active = np.flatnonzero(~np.isnan(r_obs))
    done = 0
    max_chunk = 4096  # lowered after an out-of-memory retry

    while active.size and done < n_permutations:
        active_idx = torch.as_tensor(active, device=device)
        targets_active = targets_unit[:, active_idx]
        preds_active = preds_unit[:, active_idx]
        threshold_active = r_threshold[active_idx]
        chunk = min(_chunk_size(device, 4 * n_samples * active.size), max_chunk,
                    n_permutations - done)
        if stop_exceed:
            # re-check stopping at least every ~1% of the run
            chunk = min(chunk, max(1, n_permutations // 100))
        sort_keys = torch.rand((chunk, n_samples), generator=rng, device=device)
        if group_sort_key is not None:
            sort_keys = sort_keys + group_sort_key   # sorting by (group, random key) shuffles within groups
        perms = torch.argsort(sort_keys, dim=1)                       # (chunk, N)
        del sort_keys
        try:
            r_perm = torch.einsum("kng,ng->kg", targets_active[perms], preds_active)  # (chunk, G_active)
        except torch.OutOfMemoryError:
            # Free memory changed under us (another process, fragmentation): drop
            # this chunk and retry with a smaller one. The RNG has advanced, which
            # is fine — permutations are i.i.d.
            del perms
            torch.cuda.empty_cache()
            max_chunk = max(1, chunk // 2)
            logger.warning(f"Permutation chunk of {chunk} ran out of GPU memory; "
                           f"retrying with {max_chunk}")
            continue
        exceed[active] += (r_perm >= threshold_active).sum(dim=0).cpu().numpy()
        del perms, r_perm
        done += chunk
        n_done[active] = done
        if stop_exceed:
            reached_stop = exceed[active] >= stop_exceed
            stopped[active[reached_stop]] = True
            active = active[~reached_stop]

    del targets_unit, preds_unit, r_threshold, group_sort_key
    targets_active = preds_active = threshold_active = active_idx = None  # loop-held column copies
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()  # hand the cached blocks back for training / other processes

    p_values = np.where(stopped, exceed / np.maximum(n_done, 1), (1.0 + exceed) / (1.0 + n_done))
    p_values = np.where(np.isnan(r_obs), 1.0, np.minimum(p_values, 1.0))
    logger.debug(f"permutation test on {device}: {int(n_done.sum()):,} gene-permutations "
                 f"({n_done.sum() / max(n_genes * n_permutations, 1):.1%} of a fixed-n run)")
    return r_obs, p_values


def format_metrics_summary(metrics: dict, split: str = "test") -> str:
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
    summary = format_metrics_summary(metrics, split=split)
    logger.info(summary)
    (Path(output_dir) / filename).write_text(summary)
