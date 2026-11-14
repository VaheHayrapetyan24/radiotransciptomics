"""K-fold patient splits."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.model_selection import KFold, train_test_split

logger = logging.getLogger(__name__)

Split = tuple[np.ndarray, np.ndarray, np.ndarray]   # (train, val, test) row indices


def split_train_val(idx_trainval: np.ndarray, val_share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if val_share <= 0:
        return idx_trainval, np.array([], dtype=int)
    return train_test_split(idx_trainval, test_size=val_share, random_state=seed)


def make_kfold_splits(n_samples: int, n_folds: int, train_frac: float, val_frac: float,
                      seed: int = 42) -> list[Split]:
    """
    ``n_folds`` disjoint test folds. The rest of each fold is split into train/val with
    share val_frac / (train_frac + val_frac); with ``val_frac == 0`` val is empty.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    val_share = val_frac / (train_frac + val_frac)
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = []
    for fold, (idx_trainval, idx_test) in enumerate(kfold.split(np.arange(n_samples))):
        idx_train, idx_val = split_train_val(idx_trainval, val_share, seed + fold)
        splits.append((idx_train, idx_val, idx_test))
        logger.info(f"Fold {fold}: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")
    return splits
