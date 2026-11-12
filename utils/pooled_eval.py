"""
pooled_eval.py
─────────────────────────────────────────────────────────────────────────────
Significance testing on POOLED out-of-fold predictions.

In K-fold CV every patient is in exactly one test fold, so each patient has a
prediction from a model that never saw them. Testing each fold separately
(~N/K patients) is badly underpowered; here all folds are combined and every
gene is tested once on all N patients.

Steps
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
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from utils.metrics import compute_metrics, permutation_pvalues, print_and_save_metrics_summary

logger = logging.getLogger(__name__)


@dataclass
class FoldPredictions:
    """Test-set predictions of one fold on the original (log-expression) scale."""
    sample_ids: list[str]
    gene_names: list[str]
    preds: np.ndarray     # (n_test, G)
    targets: np.ndarray   # (n_test, G)


def to_expression_scale(preds_scaled: np.ndarray, targets_scaled: np.ndarray, rnaseq_scaler,
                        sample_ids: list[str], gene_names: list[str]) -> FoldPredictions:
    """Undo the fold's fitted target scaler."""
    return FoldPredictions(
        sample_ids=list(sample_ids),
        gene_names=list(gene_names),
        preds=rnaseq_scaler.inverse_transform(preds_scaled),
        targets=rnaseq_scaler.inverse_transform(targets_scaled),
    )


def pooled_evaluation(folds: list[FoldPredictions], cfg: dict, seed: int,
                      output_dir: Path) -> dict:
    """Pool the folds, test every gene once, write results to ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ecfg = cfg.get("evaluation", {}) or {}
    n_perm = int(ecfg.get("n_permutations_pooled", 100_000))
    alpha = float(ecfg.get("alpha", 0.05))
    method = ecfg.get("fdr_method", "fdr_bh")

    # ── 1. Genes selected in every fold (order of the first fold) ────────────
    common = set(folds[0].gene_names).intersection(*(f.gene_names for f in folds[1:]))
    genes = [g for g in folds[0].gene_names if g in common]
    logger.info(f"Pooled test: {len(genes)} genes selected in all {len(folds)} folds "
                f"(of {len(folds[0].gene_names)} per fold)")

    # ── 2–3. Original scale, centred within fold, stacked fold-contiguously ──
    preds, targets, ids, fold_of = [], [], [], []
    for k, f in enumerate(folds):
        col = [f.gene_names.index(g) for g in genes]
        p, t = f.preds[:, col], f.targets[:, col]
        preds.append(p - p.mean(axis=0))
        targets.append(t - t.mean(axis=0))
        ids += f.sample_ids
        fold_of += [k] * len(f.sample_ids)
    preds, targets = np.vstack(preds), np.vstack(targets)
    fold_of = np.asarray(fold_of)

    # ── 4. Per-gene permutation test (within folds) + FDR ────────────────────
    metrics = compute_metrics(preds, targets, genes)
    _, p = permutation_pvalues(
        preds, targets, n_permutations=n_perm, seed=seed, groups=fold_of,
        device=ecfg.get("permutation_device", "auto"),
        stop_exceed=ecfg.get("permutation_stop_exceed", 20),
    )
    reject, p_corr, _, _ = multipletests(p, alpha=alpha, method=method)

    per_gene = pd.DataFrame({
        "gene": genes,
        "pearson_r": metrics["per_gene_pearson"],
        "spearman_r": metrics["per_gene_spearman"],
        "r2": metrics["per_gene_r2"],
        "p_value": p,
        "p_corrected": p_corr,
        "significant": reject,
    }).sort_values(["significant", "p_value", "pearson_r"], ascending=[False, True, False])
    per_gene.to_csv(output_dir / "pooled_per_gene.csv", index=False, float_format="%.6g")

    pd.concat(
        [pd.DataFrame({"sample_id": ids, "fold": fold_of}),
         pd.DataFrame(preds, columns=[f"Pred {g}" for g in genes]),
         pd.DataFrame(targets, columns=[f"Target {g}" for g in genes])],
        axis=1,
    ).to_csv(output_dir / "pooled_test_predictions.csv", index=False, float_format="%.6f")

    print_and_save_metrics_summary(
        metrics, output_dir,
        split=f"pooled out-of-fold, n={len(ids)}, within-fold centred",
        filename="pooled_metrics.txt",
    )

    n_sig = int(reject.sum())
    logger.info(
        f"Pooled test (n={len(ids)}, {n_perm} within-fold permutations, min attainable "
        f"p={1 / (1 + n_perm):.1e}): raw p<0.05: {(p < 0.05).sum()} / {len(genes)} | "
        f"significant after {method}: {n_sig}"
    )

    result = {"metrics": metrics, "per_gene_df": per_gene, "n_significant": n_sig,
              "descriptive_sig_metrics": None}
    if n_sig:
        sig = per_gene["significant"].to_numpy()
        order = [genes.index(g) for g in per_gene["gene"][sig]]
        desc = compute_metrics(preds[:, order], targets[:, order])
        desc_dir = output_dir / "pooled_significant_descriptive"
        desc_dir.mkdir(exist_ok=True)
        (desc_dir / "README.txt").write_text(
            "Selection-biased: metrics on the genes found significant in this same pooled "
            "test. Descriptive only — not an estimate of generalisation.\n")
        print_and_save_metrics_summary(desc, desc_dir, split=f"{n_sig} significant genes (descriptive)",
                                       filename="metrics.txt")
        result["descriptive_sig_metrics"] = desc
    return result
