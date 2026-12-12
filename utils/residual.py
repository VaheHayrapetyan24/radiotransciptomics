"""
Low-rank linear expression models and the clinical-residual model
(see FEATURES.md, "Clinical-residual model").

  LowRankRidge     : Y ≈ ridge(X) @ W with fixed orthonormal gene axes W (k × G)
  feature_idx      : column indices of a feature set (tokenizer / clinical / imaging / all)
  clinical_offsets : cross-fitted low-rank predictions used as the residual model's offset
  make_fold_axes_fn: per-fold TCGA gene axes, offsets and score scale (for build_split_datasets)
  residual_gain    : does the network add anything to its offset? (pooled over folds)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from models.tokenizer import assign_feature_groups
from utils.data.tcga import TCGAAxes, pca_axes
from utils.evaluation.cross_validation import pool_folds, pooled_gene_r, within_fold_bootstrap

logger = logging.getLogger(__name__)

RIDGE_ALPHAS = np.logspace(-2, 5, 15)
FEATURE_SETS = ["tokenizer", "clinical", "imaging", "all"]


class LowRankRidge:
    """
    Y ≈ ridge(X) @ W, with W (k × G) fixed orthonormal gene axes.
    Training scores are Y_train @ W.T; predictions are projected back with W.
    """

    def __init__(self, axes: np.ndarray):
        self.gene_axes = axes
        self.ridge = RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True)

    def fit(self, X: np.ndarray, Y: np.ndarray):
        self.ridge.fit(X, Y @ self.gene_axes.T)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.ridge.predict(X) @ self.gene_axes


def feature_idx(cfg: dict, feature_names: list[str], feature_set: str,
                exclude_groups: list[str] | None = None,
                include_groups: list[str] | None = None) -> np.ndarray:
    """Columns of ``feature_names`` in a feature set, using the enabled tokenizer groups.
    "clinical" = the groups named clinical_*, "imaging" = all other groups.
    ``exclude_groups`` drops the named tokenizer groups; ``include_groups`` keeps only the
    named ones (neither is allowed with "all")."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got '{feature_set}'")
    exclude_groups = list(exclude_groups or [])
    if feature_set == "all":
        if exclude_groups or include_groups:
            raise ValueError("exclude_groups / include_groups cannot be used with feature_set 'all'")
        return np.arange(len(feature_names))
    group_indices, group_names = assign_feature_groups(feature_names, cfg["tokenizer"]["feature_groups"])
    groups = list(zip(group_names, group_indices))
    if feature_set == "clinical":
        groups = [(name, idx) for name, idx in groups if name.startswith("clinical_")]
    elif feature_set == "imaging":
        groups = [(name, idx) for name, idx in groups if not name.startswith("clinical_")]
    unknown = (set(exclude_groups) | set(include_groups or [])) - {name for name, _ in groups}
    if unknown:
        raise ValueError(f"exclude_groups {sorted(unknown)} are not enabled groups of "
                         f"feature set '{feature_set}'")
    groups = [(name, idx) for name, idx in groups if name not in exclude_groups]
    if include_groups is not None:
        groups = [(name, idx) for name, idx in groups if name in include_groups]
    if not groups:
        raise ValueError(f"No enabled tokenizer groups for feature set '{feature_set}'")
    logger.info(f"Feature set '{feature_set}': groups {[name for name, _ in groups]}")
    return np.array(sorted(col for _, idx in groups for col in idx), dtype=int)


def clinical_offsets(X_train: np.ndarray, Y_train: np.ndarray, X_eval: list[np.ndarray | None],
                     axes: np.ndarray, inner_folds: int = 5, seed: int = 0):
    """
    Low-rank ridge predictions used as a fixed offset by the residual model.

    Train rows get CROSS-FITTED predictions (each from a model that did not see
    that patient, ``inner_folds``-fold), so the residual the network learns on
    train has the same size as on unseen patients. An in-sample fit would leave
    train residuals that are too small and the network would learn to undo the
    offset's overfit. Eval sets (val/test) get predictions from a model fitted
    on all train rows — identical to the ``tcga_pca`` baseline.
    """
    train_offsets = np.zeros_like(Y_train)
    inner_kfold = KFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    for fit_idx, heldout_idx in inner_kfold.split(X_train):
        train_offsets[heldout_idx] = (LowRankRidge(axes).fit(X_train[fit_idx], Y_train[fit_idx])
                                      .predict(X_train[heldout_idx]))
    full_model = LowRankRidge(axes).fit(X_train, Y_train)
    eval_offsets = [None if X is None else full_model.predict(X).astype(np.float32) for X in X_eval]
    return train_offsets.astype(np.float32), eval_offsets


def make_fold_axes_fn(cfg: dict, data: dict, tcga: TCGAAxes, seed: int):
    """
    Function computing the per-fold quantities that need the fold's gene list (called by
    build_split_datasets with the preprocessed split):
      - the fixed TCGA gene axes, always
      - with residual.enabled, the clinical offsets (``clinical_offsets``)
      - the train std of the target's scores on the axes (target − offset in residual
        mode), which scales the low-rank head's output
    """
    residual_cfg = cfg.get("residual") or {}
    residual_enabled = residual_cfg.get("enabled", False)
    offset_groups = residual_cfg.get("offset_groups")
    # offset_groups (a list of tokenizer groups) overrides feature_set
    offset_feature_set = "tokenizer" if offset_groups else residual_cfg.get("feature_set", "clinical")
    offset_feature_cols = (feature_idx(cfg, data["feature_names"], offset_feature_set,
                                       include_groups=offset_groups)
                           if residual_enabled else None)
    if offset_groups:
        offset_feature_set = "+".join(offset_groups)
    n_axes = int(residual_cfg.get("pca_components", 20))
    # tcga: the fold genes' top PCA axes in TCGA (z-scored within TCGA), as the tcga_pca baseline
    # gse : the top PCA axes of the fold's own TRAIN expression, as the gse_pca baseline
    axes_source = residual_cfg.get("axes", "tcga")

    def select_offset_features(features):
        return None if features is None else features[:, offset_feature_cols]

    def compute_fold_axes(split: dict) -> dict:
        if axes_source == "gse":
            W = pca_axes(split["expression_train"], n_axes)
        else:
            W, _ = tcga.axes(split["gene_names"], n_axes)
        fold_axes = {"axes": W}
        target = split["expression_train"]
        if residual_enabled:
            offset_train, (offset_val, offset_test) = clinical_offsets(
                select_offset_features(split["features_train"]), split["expression_train"],
                [select_offset_features(split["features_val"]),
                 select_offset_features(split["features_test"])],
                W, inner_folds=int(residual_cfg.get("inner_folds", 5)), seed=seed)
            train_offset_r = pooled_gene_r(offset_train, split["expression_train"],
                                           np.zeros(len(offset_train), dtype=int)).mean()
            logger.info(f"Residual offset: {len(offset_feature_cols)} '{offset_feature_set}' "
                        f"features, {len(W)} {axes_source} axes | cross-fitted train mean gene r "
                        f"{train_offset_r:.3f}")
            fold_axes.update(train=offset_train, val=offset_val, test=offset_test)
            target = target - offset_train
        fold_axes["score_scale"] = (target @ W.T).std(axis=0, ddof=1)
        return fold_axes

    return compute_fold_axes


def residual_gain(fold_results: list[dict], output_dir: Path, cfg: dict, seed: int) -> dict:
    """
    Clinical-residual model: does the network add anything to its linear offset?
    Pooled out-of-fold mean per-gene r of (offset + network) vs the offset alone, on the
    genes selected in every fold, with a paired patient bootstrap (resampled within
    folds). Writes residual_gain.txt and residual_gain_per_gene.csv.
    """
    pooled = pool_folds([result["fold_predictions"] for result in fold_results],
                        extra=[[result["offset_predictions"] for result in fold_results]])
    genes, fold_of = pooled.gene_names, pooled.fold_of
    preds, targets, (offsets,) = pooled.preds, pooled.targets, pooled.extra_preds

    r_full = pooled_gene_r(preds, targets, fold_of)
    r_offset = pooled_gene_r(offsets, targets, fold_of)
    # does the network's own contribution track what the offset misses?
    r_residual = pooled_gene_r(preds - offsets, targets - offsets, fold_of)

    n_boot = int((cfg.get("residual") or {}).get("n_bootstrap", 2000))
    rng = np.random.default_rng(seed)
    gain_boot, residual_r_boot = np.empty(n_boot), np.empty(n_boot)
    for b, idx in enumerate(within_fold_bootstrap(fold_of, n_boot, rng)):
        gain_boot[b] = (pooled_gene_r(preds[idx], targets[idx], fold_of[idx]).mean()
                        - pooled_gene_r(offsets[idx], targets[idx], fold_of[idx]).mean())
        residual_r_boot[b] = pooled_gene_r(preds[idx] - offsets[idx], targets[idx] - offsets[idx],
                                           fold_of[idx]).mean()
    gain_ci_low, gain_ci_high = np.percentile(gain_boot, [2.5, 97.5])
    residual_ci_low, residual_ci_high = np.percentile(residual_r_boot, [2.5, 97.5])

    summary = {"n_genes": len(genes), "r_offset": float(r_offset.mean()),
               "r_full": float(r_full.mean()), "gain": float(r_full.mean() - r_offset.mean()),
               "ci_low": float(gain_ci_low), "ci_high": float(gain_ci_high),
               "frac_genes_improved": float((r_full > r_offset).mean()),
               "r_residual": float(r_residual.mean()),
               "r_residual_ci": [float(residual_ci_low), float(residual_ci_high)],
               "frac_genes_residual_pos": float((r_residual > 0).mean())}
    text = "\n".join([
        "─" * 60,
        f"  Clinical-residual model: offset + network vs offset alone",
        f"  pooled out-of-fold, {len(genes)} genes, within-fold centred",
        "─" * 60,
        f"    mean per-gene r, offset alone      : {summary['r_offset']:.4f}",
        f"    mean per-gene r, offset + network  : {summary['r_full']:.4f}",
        f"    gain                               : {summary['gain']:+.4f} "
        f"(95% CI {gain_ci_low:+.4f} to {gain_ci_high:+.4f}, {n_boot} paired patient bootstraps)",
        f"    genes improved                     : {summary['frac_genes_improved']:.1%}",
        f"    r(network output, target − offset) : {summary['r_residual']:+.4f} "
        f"(95% CI {residual_ci_low:+.4f} to {residual_ci_high:+.4f}; > 0 for "
        f"{summary['frac_genes_residual_pos']:.1%} of genes)",
        "    compare with an imaging.shuffle_control run: its value is the null, not 0",
        "─" * 60])
    logger.info("\n" + text)
    (output_dir / "residual_gain.txt").write_text(text + "\n")
    pd.DataFrame({"gene": genes, "r_offset": r_offset, "r_full": r_full,
                  "gain": r_full - r_offset, "r_residual": r_residual}
                 ).sort_values("gain", ascending=False).to_csv(
        output_dir / "residual_gain_per_gene.csv", index=False, float_format="%.6f")
    return summary
