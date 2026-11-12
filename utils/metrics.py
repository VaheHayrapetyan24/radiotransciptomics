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
    n, n_genes = targets.shape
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
        return np.divide(xc, nrm, out=np.zeros_like(xc), where=nrm > 0)

    dev = _resolve_device(device, 4 * n * n_genes)
    t_u = torch.as_tensor(unit(targets), dtype=torch.float32, device=dev)
    p_u = torch.as_tensor(unit(preds), dtype=torch.float32, device=dev)
    thr = torch.as_tensor(r_obs - 1e-6, dtype=torch.float32, device=dev)  # float32 tie tolerance
    g_key = (torch.as_tensor(groups, dtype=torch.float32, device=dev)[None]
             if groups is not None else None)
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    exceed = np.zeros(n_genes, dtype=np.int64)
    n_done = np.zeros(n_genes, dtype=np.int64)
    stopped = np.zeros(n_genes, dtype=bool)
    active = np.flatnonzero(~np.isnan(r_obs))
    done = 0
    max_k = 4096  # lowered after an out-of-memory retry

    while active.size and done < n_permutations:
        idx = torch.as_tensor(active, device=dev)
        t_a, p_a, thr_a = t_u[:, idx], p_u[:, idx], thr[idx]
        k = min(_chunk_size(dev, 4 * n * active.size), max_k, n_permutations - done)
        if stop_exceed:
            # re-check stopping at least every ~1% of the run
            k = min(k, max(1, n_permutations // 100))
        keys = torch.rand((k, n), generator=gen, device=dev)
        if g_key is not None:
            keys = keys + g_key     # sorting by (group, random key) shuffles within groups
        perms = torch.argsort(keys, dim=1)                       # (k, N)
        del keys
        try:
            r_perm = torch.einsum("kng,ng->kg", t_a[perms], p_a)    # (k, G_active)
        except torch.OutOfMemoryError:
            # Free memory changed under us (another process, fragmentation): drop
            # this chunk and retry with a smaller one. The RNG has advanced, which
            # is fine — permutations are i.i.d.
            del perms
            torch.cuda.empty_cache()
            max_k = max(1, k // 2)
            logger.warning(f"Permutation chunk of {k} ran out of GPU memory; retrying with {max_k}")
            continue
        exceed[active] += (r_perm >= thr_a).sum(dim=0).cpu().numpy()
        del perms, r_perm
        done += k
        n_done[active] = done
        if stop_exceed:
            hit = exceed[active] >= stop_exceed
            stopped[active[hit]] = True
            active = active[~hit]

    del t_u, p_u, thr, g_key
    t_a = p_a = thr_a = idx = None  # loop-held column copies
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()  # hand the cached blocks back for training / other processes

    p = np.where(stopped, exceed / np.maximum(n_done, 1), (1.0 + exceed) / (1.0 + n_done))
    p = np.where(np.isnan(r_obs), 1.0, np.minimum(p, 1.0))
    logger.debug(f"permutation test on {dev}: {int(n_done.sum()):,} gene-permutations "
                 f"({n_done.sum() / max(n_genes * n_permutations, 1):.1%} of a fixed-n run)")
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
