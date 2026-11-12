"""
lowrank.py
─────────────────────────────────────────────────────────────────────────────
Low-rank linear expression models shared by baseline.py and the clinical-residual
transformer in train.py (see FEATURES.md, "Clinical-residual model").

  LowRankRidge : Y ≈ ridge(X) @ W with fixed orthonormal gene axes W (k × G)
  pca_axes     : top-k principal axes of a matrix
  TCGAAxes     : PCA axes of TCGA lung expression over a given gene list
  feature_idx  : column indices of a feature set (tokenizer / clinical / imaging / all)
  clinical_offsets : cross-fitted low-rank predictions used as the residual model's offset
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from utils.tcga import load_tcga_log
from utils.tokenizer import RadiomicTokenizer

logger = logging.getLogger(__name__)

RIDGE_ALPHAS = np.logspace(-2, 5, 15)
FEATURE_SETS = ["tokenizer", "clinical", "imaging", "all"]


class LowRankRidge:
    """
    Y ≈ ridge(X) @ W, with W (k × G) fixed orthonormal gene axes.
    Training scores are Y_train @ W.T; predictions are projected back with W.
    """

    def __init__(self, axes: np.ndarray):
        self.W = axes
        self.ridge = RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True)

    def fit(self, X: np.ndarray, Y: np.ndarray):
        self.ridge.fit(X, Y @ self.W.T)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.ridge.predict(X) @ self.W


def pca_axes(Y: np.ndarray, k: int) -> np.ndarray:
    """Top-k principal axes (k × G) of column-centred Y."""
    Yc = Y - Y.mean(axis=0)
    _, _, vt = np.linalg.svd(Yc, full_matrices=False)
    return vt[:min(k, vt.shape[0])]


class TCGAAxes:
    """TCGA lung expression, harmonised like GSE (utils/tcga.py); PCA axes per gene list."""

    def __init__(self, path: str, log_base: float):
        expr, _, genes, project, _ = load_tcga_log(path, log_base)
        self.expr, self.genes = expr, genes
        self.col = {g: i for i, g in enumerate(genes)}
        logger.info(f"TCGA axes: {expr.shape[0]} patients "
                    f"({pd.Series(project).value_counts().to_dict()}) × {len(genes)} genes")

    def axes(self, gene_names: list[str], k: int) -> tuple[np.ndarray, float]:
        """Axes over ``gene_names`` (z-scored within TCGA) and their explained variance."""
        x = self.expr[:, [self.col[g] for g in gene_names]]
        x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0, ddof=1), 1e-6)
        W = pca_axes(x, k)
        explained = float(((x @ W.T) ** 2).sum() / (x ** 2).sum())
        return W, explained


def feature_idx(cfg: dict, feature_names: list[str], feature_set: str) -> np.ndarray:
    """Columns of ``feature_names`` in a feature set, using the enabled tokenizer groups."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got '{feature_set}'")
    if feature_set == "all":
        return np.arange(len(feature_names))
    tok = RadiomicTokenizer(feature_names, cfg["tokenizer"]["feature_groups"], d_model=8)
    groups = list(zip(tok.group_names, tok.group_indices))
    if feature_set == "clinical":
        groups = [(n, idx) for n, idx in groups if n.startswith("clinical_")]
    elif feature_set == "imaging":
        groups = [(n, idx) for n, idx in groups if not n.startswith("clinical_")]
    if not groups:
        raise ValueError(f"No enabled tokenizer groups for feature set '{feature_set}'")
    logger.info(f"Feature set '{feature_set}': groups {[n for n, _ in groups]}")
    return np.array(sorted(i for _, idx in groups for i in idx), dtype=int)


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
    off_train = np.zeros_like(Y_train)
    kf = KFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    for tr, te in kf.split(X_train):
        off_train[te] = LowRankRidge(axes).fit(X_train[tr], Y_train[tr]).predict(X_train[te])
    full = LowRankRidge(axes).fit(X_train, Y_train)
    off_eval = [None if X is None else full.predict(X) for X in X_eval]
    return off_train.astype(np.float32), [None if o is None else o.astype(np.float32) for o in off_eval]
