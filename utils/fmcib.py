"""
fmcib.py
─────────────────────────────────────────────────────────────────────────────
Frozen FMCIB features as the CT input (imaging.encoder: fmcib, see FEATURES.md).

FMCIB (Pai et al., Nat. Mach. Intell. 2024) gives one 4096-d vector per tumour,
precomputed by preprocessing/precompute_fmcib.py. With ~100 training patients the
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


def fmcib_names(n_components: int) -> list[str]:
    return [f"fmcib_pc{i + 1}" for i in range(n_components)]


def load_fmcib_features(path: str, sample_ids: list[str]) -> np.ndarray:
    """(N, 4096) FMCIB features in the order of ``sample_ids``.
    The CSV has the patient ID in its first column."""
    df = pd.read_csv(path, index_col=0)
    missing = [s for s in sample_ids if s not in df.index]
    if missing:
        raise ValueError(f"No FMCIB features for {len(missing)} patients: {missing}. "
                         "Re-run preprocessing/precompute_fmcib.py.")
    return df.loc[sample_ids].to_numpy(dtype=np.float32)


def add_fmcib_components(data: dict, idx_train: np.ndarray, n_components: int) -> dict:
    """
    Copy of ``data`` with ``n_components`` FMCIB principal components appended to
    ``ct_arr`` / ``radiomic_names``. Z-scoring and PCA are fitted on ``idx_train``.
    """
    feats = data["fmcib"]
    n_components = min(n_components, len(idx_train) - 1)
    mu = feats[idx_train].mean(axis=0)
    sd = feats[idx_train].std(axis=0, ddof=1)
    sd[sd < 1e-6] = 1.0   # constant (dead) units stay at 0
    z = (feats - mu) / sd
    pca = PCA(n_components=n_components, svd_solver="full").fit(z[idx_train])
    pcs = pca.transform(z).astype(np.float32)
    logger.info(f"FMCIB: {n_components} components explain "
                f"{pca.explained_variance_ratio_.sum():.0%} of the train variance")
    return {**data,
            "ct_arr": np.hstack([data["ct_arr"], pcs]),
            "radiomic_names": list(data["radiomic_names"]) + fmcib_names(n_components)}
