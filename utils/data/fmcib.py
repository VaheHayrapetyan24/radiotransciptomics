"""
Frozen FMCIB features as the CT input (imaging.encoder: fmcib, see FEATURES.md).
CT-FM features (imaging.encoder: ctfm, 512-d, scripts/preprocessing/precompute_ctfm.py)
take exactly the same path; only the CSV differs.

FMCIB (Pai et al., Nat. Mach. Intell. 2024) gives one 4096-d vector per tumour,
precomputed by scripts/preprocessing/precompute_fmcib.py. With ~100 training patients the
vector is reduced per fold: z-score and PCA are fitted on the fold's TRAIN patients
only, and the components are appended to the feature matrix as the columns
``fmcib_pc1..k``. They form one tokenizer group ("ct_fmcib") and go through the same
per-fold feature scaler as every other column.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

FMCIB_GROUP = "ct_fmcib"   # tokenizer group name


def fmcib_names(n_columns: int, raw: bool = False) -> list[str]:
    """Column names of the CT token group: ``fmcib_pc1..k`` (PCA) or ``fmcib_f0..D-1`` (raw)."""
    return [f"fmcib_f{i}" for i in range(n_columns)] if raw else [
        f"fmcib_pc{i + 1}" for i in range(n_columns)]


def load_fmcib_features(path: str, sample_ids: list[str]) -> np.ndarray:
    """(N, D) FMCIB (4096) or CT-FM (512) features in the order of ``sample_ids``.
    The CSV has the patient ID in its first column."""
    features_df = pd.read_csv(path, index_col=0)
    missing = [sid for sid in sample_ids if sid not in features_df.index]
    if missing:
        raise ValueError(f"No FMCIB features for {len(missing)} patients: {missing}. "
                         "Re-run scripts/preprocessing/precompute_fmcib.py (or precompute_ctfm.py).")
    return features_df.loc[sample_ids].to_numpy(dtype=np.float32)


def add_fmcib_components(data: dict, idx_train: np.ndarray, n_components: int) -> dict:
    """
    Copy of ``data`` with ``n_components`` FMCIB principal components appended to
    ``features`` / ``feature_names``. Z-scoring and PCA are fitted on ``idx_train``.
    ``n_components = 0``: no PCA, all z-scored features are appended (``fmcib_f0..D-1``),
    so the tokenizer's linear projection sees the full foundation-model vector.
    """
    fmcib = data["fmcib"]
    train_mean = fmcib[idx_train].mean(axis=0)
    train_std = fmcib[idx_train].std(axis=0, ddof=1)
    train_std[train_std < 1e-6] = 1.0   # constant (dead) units stay at 0
    fmcib_z = (fmcib - train_mean) / train_std
    if n_components == 0:
        logger.info(f"CT foundation features: all {fmcib.shape[1]} z-scored, no PCA")
        return {**data,
                "features": np.hstack([data["features"], fmcib_z.astype(np.float32)]),
                "feature_names": list(data["feature_names"]) + fmcib_names(fmcib.shape[1], raw=True)}
    n_components = min(n_components, len(idx_train) - 1)
    pca = PCA(n_components=n_components, svd_solver="full").fit(fmcib_z[idx_train])
    fmcib_pcs = pca.transform(fmcib_z).astype(np.float32)
    logger.info(f"FMCIB: {n_components} components explain "
                f"{pca.explained_variance_ratio_.sum():.0%} of the train variance")
    return {**data,
            "features": np.hstack([data["features"], fmcib_pcs]),
            "feature_names": list(data["feature_names"]) + fmcib_names(n_components)}
