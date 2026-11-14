"""
Cross-validation summaries and the significance test on POOLED out-of-fold predictions.

In K-fold CV every patient is in exactly one test fold, so each patient has a
prediction from a model that never saw them. Testing each fold separately
(~N/K patients) is badly underpowered; here all folds are combined and every
gene is tested once on all N patients.

Pooled test (``pooled_evaluation``)
  1. Keep the genes that were selected in every fold.
  2. Undo each fold's target scaling (back to log-expression), because each fold
     standardises with its own training mean/std.
  3. Centre predictions and targets within each fold. Each fold's model has its
     own offset, and a model that mostly predicts the training mean is pushed
     away from the test fold's mean (the training and test folds of the same
     data are complementary), which would add a spurious negative between-fold
     component to the pooled correlation. Centring keeps only within-fold,
     patient-to-patient association.
  4. Per-gene permutation test with the shuffling restricted to within folds
     (matches step 3), then FDR correction across genes.

``aggregate_folds`` adds the per-fold averages (cv_summary.csv, cv_metrics.txt,
cv_per_gene.csv) to the pooled test.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from utils.evaluation.metrics import (compute_metrics, permutation_pvalues,
                                      print_and_save_metrics_summary)

logger = logging.getLogger(__name__)

# Test metrics averaged over folds in cv_summary.csv / cv_metrics.txt
SCALAR_METRICS = [
    "mse", "rmse", "mae",
    "mean_per_gene_pearson", "median_per_gene_pearson",
    "mean_per_gene_spearman", "median_per_gene_spearman",
    "mean_per_gene_r2",
    "mean_per_sample_pearson", "median_per_sample_pearson",
    "frac_genes_r_pos", "frac_genes_r_gt_05", "n_collapsed_genes",
]


@dataclass
class FoldPredictions:
    """Test-set predictions of one fold on the original (log-expression) scale."""
    sample_ids: list[str]
    gene_names: list[str]
    preds: np.ndarray     # (n_test, G)
    targets: np.ndarray   # (n_test, G)


@dataclass
class PooledFolds:
    """Folds stacked fold-contiguously on the genes selected in every fold."""
    gene_names: list[str]
    sample_ids: list[str]
    fold_of: np.ndarray          # (N,) fold index of each row
    preds: np.ndarray            # (N, G)
    targets: np.ndarray          # (N, G)
    extra_preds: list[np.ndarray]  # one (N, G) array per ``extra`` input of pool_folds


def to_expression_scale(preds_scaled: np.ndarray, targets_scaled: np.ndarray, expression_scaler,
                        sample_ids: list[str], gene_names: list[str]) -> FoldPredictions:
    """Undo the fold's fitted target scaler."""
    return FoldPredictions(
        sample_ids=list(sample_ids),
        gene_names=list(gene_names),
        preds=expression_scaler.inverse_transform(preds_scaled),
        targets=expression_scaler.inverse_transform(targets_scaled),
    )


def common_genes(folds: list[FoldPredictions]) -> list[str]:
    """Genes selected in every fold, in the order of the first fold."""
    shared = set(folds[0].gene_names).intersection(*(fold.gene_names for fold in folds[1:]))
    return [gene for gene in folds[0].gene_names if gene in shared]


def pool_folds(folds: list[FoldPredictions],
               extra: list[list[FoldPredictions]] | None = None,
               center: bool = False) -> PooledFolds:
    """
    Stack the folds on their common genes. ``extra`` holds further per-fold predictions
    with the same rows and genes (e.g. the residual offsets); their ``preds`` are
    stacked the same way into ``PooledFolds.extra_preds``. ``center`` subtracts each
    fold's column means from its preds and targets.
    """
    extra = extra or []
    genes = common_genes(folds)
    preds, targets, sample_ids, fold_of = [], [], [], []
    extra_preds = [[] for _ in extra]

    def maybe_center(block: np.ndarray) -> np.ndarray:
        # centred on the gene-column slice itself (not after stacking): the float32
        # summation order, and so the pooled test, stay exactly as before the refactor
        return block - block.mean(axis=0) if center else block

    for fold_idx, fold in enumerate(folds):
        gene_cols = [fold.gene_names.index(gene) for gene in genes]
        preds.append(maybe_center(fold.preds[:, gene_cols]))
        targets.append(maybe_center(fold.targets[:, gene_cols]))
        for stacked, extra_folds in zip(extra_preds, extra):
            stacked.append(extra_folds[fold_idx].preds[:, gene_cols])
        sample_ids += fold.sample_ids
        fold_of += [fold_idx] * len(fold.sample_ids)
    return PooledFolds(genes, sample_ids, np.asarray(fold_of), np.vstack(preds), np.vstack(targets),
                       [np.vstack(stacked) for stacked in extra_preds])


def center_within_folds(values: np.ndarray, fold_of: np.ndarray) -> np.ndarray:
    """Subtract each fold's column means from its rows."""
    centered = values.copy()
    for fold_idx in np.unique(fold_of):
        in_fold = fold_of == fold_idx
        centered[in_fold] -= centered[in_fold].mean(0)
    return centered


def pooled_gene_r(preds: np.ndarray, targets: np.ndarray, fold_of: np.ndarray) -> np.ndarray:
    """Per-gene Pearson r on rows centred within their fold."""
    preds_c = center_within_folds(preds, fold_of)
    targets_c = center_within_folds(targets, fold_of)
    return (preds_c * targets_c).sum(0) / np.sqrt(
        (preds_c * preds_c).sum(0) * (targets_c * targets_c).sum(0) + 1e-12)


def within_fold_bootstrap(fold_of: np.ndarray, n_boot: int, rng: np.random.Generator):
    """Yield ``n_boot`` row-index arrays, patients resampled with replacement within each fold."""
    rows_by_fold = [np.flatnonzero(fold_of == fold) for fold in np.unique(fold_of)]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(fold_rows, size=len(fold_rows)) for fold_rows in rows_by_fold])


def pooled_evaluation(folds: list[FoldPredictions], cfg: dict, seed: int,
                      output_dir: Path) -> dict:
    """Pool the folds, test every gene once, write results to ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = cfg.get("evaluation", {}) or {}
    n_permutations = int(eval_cfg.get("n_permutations_pooled", 100_000))
    alpha = float(eval_cfg.get("alpha", 0.05))
    fdr_method = eval_cfg.get("fdr_method", "fdr_bh")

    # 1. genes selected in every fold, 2-3. original scale, centred within fold
    pooled = pool_folds(folds, center=True)
    genes, fold_of, preds, targets = pooled.gene_names, pooled.fold_of, pooled.preds, pooled.targets
    logger.info(f"Pooled test: {len(genes)} genes selected in all {len(folds)} folds "
                f"(of {len(folds[0].gene_names)} per fold)")

    # 4. per-gene permutation test (within folds) + FDR
    metrics = compute_metrics(preds, targets)
    _, p_values = permutation_pvalues(
        preds, targets, n_permutations=n_permutations, seed=seed, groups=fold_of,
        device=eval_cfg.get("permutation_device", "auto"),
        stop_exceed=eval_cfg.get("permutation_stop_exceed", 20),
    )
    reject, p_corrected, _, _ = multipletests(p_values, alpha=alpha, method=fdr_method)

    per_gene = pd.DataFrame({
        "gene": genes,
        "pearson_r": metrics["per_gene_pearson"],
        "spearman_r": metrics["per_gene_spearman"],
        "r2": metrics["per_gene_r2"],
        "p_value": p_values,
        "p_corrected": p_corrected,
        "significant": reject,
    }).sort_values(["significant", "p_value", "pearson_r"], ascending=[False, True, False])
    per_gene.to_csv(output_dir / "pooled_per_gene.csv", index=False, float_format="%.6g")

    n_rows = len(pooled.sample_ids)
    pd.concat(
        [pd.DataFrame({"sample_id": pooled.sample_ids, "fold": fold_of}),
         pd.DataFrame(preds, columns=[f"Pred {gene}" for gene in genes]),
         pd.DataFrame(targets, columns=[f"Target {gene}" for gene in genes])],
        axis=1,
    ).to_csv(output_dir / "pooled_test_predictions.csv", index=False, float_format="%.6f")

    print_and_save_metrics_summary(
        metrics, output_dir,
        split=f"pooled out-of-fold, n={n_rows}, within-fold centred",
        filename="pooled_metrics.txt",
    )

    n_significant = int(reject.sum())
    logger.info(
        f"Pooled test (n={n_rows}, {n_permutations} within-fold permutations, min attainable "
        f"p={1 / (1 + n_permutations):.1e}): raw p<0.05: {(p_values < 0.05).sum()} / "
        f"{len(genes)} | significant after {fdr_method}: {n_significant}"
    )

    if n_significant:
        is_significant = per_gene["significant"].to_numpy()
        significant_cols = [genes.index(gene) for gene in per_gene["gene"][is_significant]]
        descriptive_metrics = compute_metrics(preds[:, significant_cols], targets[:, significant_cols])
        descriptive_dir = output_dir / "pooled_significant_descriptive"
        descriptive_dir.mkdir(exist_ok=True)
        (descriptive_dir / "README.txt").write_text(
            "Selection-biased: metrics on the genes found significant in this same pooled "
            "test. Descriptive only — not an estimate of generalisation.\n")
        print_and_save_metrics_summary(descriptive_metrics, descriptive_dir,
                                       split=f"{n_significant} significant genes (descriptive)",
                                       filename="metrics.txt")
    return {"metrics": metrics, "per_gene_df": per_gene, "n_significant": n_significant}


def mean_std_table(rows: list[dict]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Per-fold rows with a mean and a std row appended."""
    per_fold = pd.DataFrame(rows).set_index("fold")
    mean = per_fold.mean(numeric_only=True)
    std = per_fold.std(numeric_only=True, ddof=1)
    table = pd.concat([per_fold, mean.to_frame("mean").T, std.to_frame("std").T])
    table.index.name = "fold"
    return table, mean, std


def aggregate_folds(fold_results: list[dict], output_dir: Path, cfg: dict, seed: int) -> dict:
    """
    Per-fold averages (cv_summary.csv, cv_metrics.txt, cv_per_gene.csv) plus the pooled
    out-of-fold significance test (output_dir/pooled/). Each fold result needs
    ``test_metrics``, ``per_gene_df`` and ``fold_predictions``; ``best_val_score`` and
    ``epochs_trained`` are reported when present.
    """
    pooled = pooled_evaluation([result["fold_predictions"] for result in fold_results], cfg, seed,
                               output_dir / "pooled")

    rows = []
    for fold_idx, fold_result in enumerate(fold_results):
        row = {"fold": fold_idx, **{metric: fold_result["test_metrics"][metric]
                                    for metric in SCALAR_METRICS}}
        row["best_val_score"] = fold_result.get("best_val_score", float("nan"))
        row["epochs_trained"] = fold_result.get("epochs_trained", -1)
        rows.append(row)
    summary, mean, std = mean_std_table(rows)
    summary.to_csv(output_dir / "cv_summary.csv", float_format="%.6f")

    pooled_metrics = pooled["metrics"]
    lines = ["─" * 60,
             f"  {len(fold_results)}-fold cross-validation — TEST SET (mean ± std over folds)",
             "─" * 60]
    lines += [f"    {metric:30s}: {mean[metric]:.4f} ± {std[metric]:.4f}" for metric in mean.index]
    lines += ["─" * 60,
              f"  Pooled out-of-fold (n={len(pooled_metrics['per_sample_pearson'])}, "
              f"within-fold centred)",
              "─" * 60,
              f"    {'mean_per_gene_pearson':30s}: {pooled_metrics['mean_per_gene_pearson']:.4f}",
              f"    {'median_per_gene_pearson':30s}: {pooled_metrics['median_per_gene_pearson']:.4f}",
              f"    {'frac_genes_r_gt_05':30s}: {pooled_metrics['frac_genes_r_gt_05']:.4f}",
              f"    {'n_significant_genes':30s}: {pooled['n_significant']} / "
              f"{len(pooled['per_gene_df'])}",
              "─" * 60]
    text = "\n".join(lines)
    logger.info("\n" + text)
    (output_dir / "cv_metrics.txt").write_text(text + "\n")

    per_gene = pd.concat([
        fold_result["per_gene_df"][["gene", "pearson_r", "spearman_r", "r2"]].assign(fold=fold_idx)
        for fold_idx, fold_result in enumerate(fold_results)
    ])
    per_gene_cv = per_gene.groupby("gene").agg(
        n_folds=("fold", "nunique"),
        pearson_r_mean=("pearson_r", "mean"),
        pearson_r_std=("pearson_r", "std"),
        spearman_r_mean=("spearman_r", "mean"),
        r2_mean=("r2", "mean"),
    )
    pooled_columns = pooled["per_gene_df"].set_index("gene")[
        ["pearson_r", "p_value", "p_corrected", "significant"]].add_prefix("pooled_")
    per_gene_cv = per_gene_cv.join(pooled_columns).sort_values(
        ["pooled_p_value", "pearson_r_mean"], ascending=[True, False], na_position="last")
    per_gene_cv.to_csv(output_dir / "cv_per_gene.csv", float_format="%.6g")

    logger.info(f"CV results saved → {output_dir}/cv_summary.csv, cv_metrics.txt, "
                f"cv_per_gene.csv, pooled/")
    return pooled
