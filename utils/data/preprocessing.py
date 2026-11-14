"""
Per-fold preprocessing, fitted on the fold's train patients only: gene filtering and
selection, feature imputation and scaling of features and expression.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)

SCALERS = {
    "robust": RobustScaler,
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
}


def make_scaler(name: str, impute: bool = True) -> Pipeline:
    """Median imputation (optional) followed by the named scaler."""
    if name not in SCALERS:
        raise ValueError(f"Unknown scaler '{name}'. Choose from: {list(SCALERS)}")
    steps = [SimpleImputer(strategy="median")] if impute else []
    return make_pipeline(*steps, SCALERS[name]())


def select_hvg_idx(expression_train: np.ndarray, n_hvg: int) -> np.ndarray:
    """Column indices of the ``n_hvg`` most variable genes on the train rows; -1 = all genes."""
    n_hvg = expression_train.shape[1] if n_hvg < 0 else min(n_hvg, expression_train.shape[1])
    variance = expression_train.var(axis=0, ddof=1)
    # stable sort so ties are broken deterministically by column order
    return np.sort(np.argsort(-variance, kind="stable")[:n_hvg])


def select_cancer_gene_idx(gene_names: list[str], cancer_gene_list_path: str) -> np.ndarray:
    """Column indices of the genes in the OncoKB cancer gene list
    (https://www.oncokb.org/cancer-genes)."""
    cancer_gene_symbols = set(pd.read_csv(cancer_gene_list_path, sep="\t")["Hugo Symbol"])
    idx = np.array([i for i, gene in enumerate(gene_names) if gene in cancer_gene_symbols], dtype=int)
    logger.info(f"Selected {len(idx)} cancer genes from {len(gene_names)} total genes")
    return idx


def preprocess_split(
    data: dict,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    radiomic_scaler: str = "robust",
    rnaseq_scaler: str = "standard",
    n_hvg: int = 2000,
    cancer_gene_list_path: str | None = None,
    min_detected_frac: float = 0.0,
    candidate_genes: set | None = None,
) -> dict:
    """
    Gene selection and scaling fitted on the train indices only.

    1. Keep genes detected (non-NA in the raw data) in at least ``min_detected_frac``
       of the TRAIN patients.
    2. Optionally keep only ``candidate_genes`` (e.g. the pretrained gene vocabulary).
    3. Of those, the ``n_hvg`` most variable genes on train, or the OncoKB cancer genes
       when ``n_hvg == 0``.

    Returns a dict with ``gene_names``, the fitted ``expression_scaler`` and, for each
    split in train/val/test, ``features_<split>`` and ``expression_<split>`` (None when
    that split is empty).
    """
    features, expression = data["features"], data["expression"]

    detected = data.get("detected")
    if detected is not None and min_detected_frac > 0:
        kept_gene_idx = np.flatnonzero(detected[idx_train].mean(axis=0) >= min_detected_frac)
        logger.info(f"Detection filter (≥{min_detected_frac:.0%} of train patients): "
                    f"{len(kept_gene_idx)} / {expression.shape[1]} genes")
    else:
        kept_gene_idx = np.arange(expression.shape[1])

    if candidate_genes is not None:
        n_before = len(kept_gene_idx)
        kept_gene_idx = np.array([i for i in kept_gene_idx if data["gene_names"][i] in candidate_genes],
                                 dtype=int)
        logger.info(f"Restricted to the pretrained gene vocabulary: {len(kept_gene_idx)} / "
                    f"{n_before} genes")

    if n_hvg == 0:
        if not cancer_gene_list_path:
            raise ValueError("n_hvg == 0 requires data.cancer_gene_list")
        selected_within_kept = select_cancer_gene_idx(
            [data["gene_names"][i] for i in kept_gene_idx], cancer_gene_list_path)
    else:
        selected_within_kept = select_hvg_idx(expression[np.ix_(idx_train, kept_gene_idx)], n_hvg)
        logger.info(f"Selected {len(selected_within_kept)} HVGs (on train) from "
                    f"{len(kept_gene_idx)} genes")
    gene_idx = kept_gene_idx[selected_within_kept]
    expression = expression[:, gene_idx]

    feature_scaler = make_scaler(radiomic_scaler, impute=True).fit(features[idx_train])
    expression_scaler = make_scaler(rnaseq_scaler, impute=False).fit(expression[idx_train])

    result = {"gene_names": [data["gene_names"][i] for i in gene_idx],
              "expression_scaler": expression_scaler}
    for split, idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
        empty = len(idx) == 0
        result[f"features_{split}"] = None if empty else feature_scaler.transform(features[idx])
        result[f"expression_{split}"] = None if empty else expression_scaler.transform(expression[idx])
    return result
