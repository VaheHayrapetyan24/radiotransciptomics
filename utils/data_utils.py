"""
data_utils.py
─────────────────────────────────────────────────────────────────────────────
Data loading, preprocessing, and splitting utilities for the radiogenomics
cross-modal translation pipeline.

  ct_features_path  : per-patient semantic / clinical feature CSV
  radiomic_features : per-patient PyRadiomics feature CSV
  rnaseq_path       : RNA-Seq, either the raw GEO file (genes × patients,
                      log(x+1) applied) or a pre-processed CSV (patients × genes).
                      In the GEO file an NA means the gene was below the detection
                      cutoff (no zeros are ever reported), so NA is treated as
                      "not detected": filled with 0 and tracked in a detection mask.

Pipeline
  1. ``load_aligned_data``   — load + align on patient ID (no fitting of anything)
  2. ``make_single_split`` / ``make_kfold_splits`` — index splits
  3. ``build_split_datasets`` — detection filter, gene selection, imputation and
                               scaling fitted on the TRAIN indices only, then
                               Dataset objects
  4. ``build_dataloaders``
"""

from __future__ import annotations

import logging
import random
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

_SCALERS = {
    "robust": RobustScaler,
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
}


# ─────────────────────────────────────────────────────────────────────────────
# Scaler factory
# ─────────────────────────────────────────────────────────────────────────────

def get_scaler(name: str, impute: bool = True) -> Pipeline:
    """Median imputation (optional) followed by the named scaler."""
    if name not in _SCALERS:
        raise ValueError(f"Unknown scaler '{name}'. Choose from: {list(_SCALERS)}")
    steps = [SimpleImputer(strategy="median")] if impute else []
    return make_pipeline(*steps, _SCALERS[name]())


# ─────────────────────────────────────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────────────────────────────────────

class RadiogenomicsDataset(Dataset):
    """
    Paired (CT features [+ CT patch], RNA-Seq expression) dataset.

    Parameters
    ----------
    ct_features    : (N, F_ct)
    rnaseq         : (N, G)
    sample_ids     : length N
    gene_names     : length G
    radiomic_names : length F_ct
    patch_map      : {patient_id -> .npy path}; if given, every sample must have a patch
    transform      : optional callable applied to the patch tensor (train-time augmentation)
    latent_targets : optional (N, K, d) RNA-encoder latents (alignment loss, train split only)
    offsets        : optional (N, G) fixed per-patient predictions the model's output is added
                     to (clinical-residual model, utils/lowrank.clinical_offsets)
    """

    def __init__(
        self,
        ct_features:    np.ndarray,
        rnaseq:         np.ndarray,
        sample_ids:     List[str],
        gene_names:     List[str],
        radiomic_names: List[str],
        patch_map:      Optional[Dict[str, str]] = None,
        transform:      Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        latent_targets: Optional[np.ndarray] = None,
        offsets:        Optional[np.ndarray] = None,
    ):
        self.offsets = None if offsets is None else torch.as_tensor(offsets, dtype=torch.float32)
        self.latent_targets = (None if latent_targets is None
                               else torch.as_tensor(latent_targets, dtype=torch.float32))
        self.ct_features    = torch.as_tensor(ct_features, dtype=torch.float32)
        self.rnaseq         = torch.as_tensor(rnaseq, dtype=torch.float32)
        self.sample_ids     = list(sample_ids)
        self.gene_names     = gene_names
        self.radiomic_names = radiomic_names
        self.patch_map      = patch_map or {}
        self.transform      = transform

        self.patch_shape = None
        if self.patch_map:
            missing = [s for s in self.sample_ids if s not in self.patch_map]
            if missing:
                raise ValueError(f"No CT patch for {len(missing)} patients: {missing}")
            self.patch_shape = np.load(self.patch_map[self.sample_ids[0]], mmap_mode="r").shape

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        pid = self.sample_ids[idx]
        item = {
            "ct_features": self.ct_features[idx],   # (F_ct,)
            "rnaseq":      self.rnaseq[idx],        # (G,)
            "sample_id":   pid,
        }
        if self.latent_targets is not None:
            item["rna_latent"] = self.latent_targets[idx]   # (K, d)
        if self.offsets is not None:
            item["offset"] = self.offsets[idx]              # (G,)
        if self.patch_map:
            patch = torch.from_numpy(np.load(self.patch_map[pid]).astype(np.float32))
            if patch.shape != self.patch_shape:
                raise ValueError(
                    f"Patch for {pid} has shape {tuple(patch.shape)}, expected "
                    f"{self.patch_shape}. Re-run precompute_patches.py with a clean cache."
                )
            if self.transform is not None:
                patch = self.transform(patch)
            item["ct_patch"] = patch                # (C, P, P, P)
        return item


def random_flip_rot90(patch: torch.Tensor) -> torch.Tensor:
    """Random flips along each spatial axis + a random 90° rotation in a random plane.
    patch: (C, P, P, P)."""
    flip_dims = [d for d in (1, 2, 3) if torch.rand(1).item() < 0.5]
    if flip_dims:
        patch = torch.flip(patch, dims=flip_dims)
    k = int(torch.randint(0, 4, (1,)))
    plane = [(1, 2), (1, 3), (2, 3)][int(torch.randint(0, 3, (1,)))]
    return torch.rot90(patch, k=k, dims=plane).contiguous()


# ─────────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_rnaseq(
    rnaseq_path: str,
    log_base: float | None = 2,
    fill_nan_value: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load RNA-Seq as a (patients × genes) DataFrame indexed by patient ID.

    Format A — raw GEO file (genes as rows, patients as columns): transposed,
               log_base(x+1) applied (``log_base=None`` skips the log).
    Format B — pre-processed CSV (patients as rows): loaded as is.

    Returns (expression, detected): NaNs in ``expression`` are filled with
    ``fill_nan_value``; ``detected`` is the boolean mask of non-NaN entries
    before filling (used for the detection-rate gene filter).
    """
    logger.info(f"Loading RNA-Seq from {rnaseq_path}")
    path = str(rnaseq_path)
    sep = "\t" if path.endswith((".txt", ".txt.gz")) else ","

    rna = pd.read_csv(path, sep=sep, index_col=0)
    index_looks_like_patients = (
        rna.index.name in ("Case ID", "sample_id", "PatientID", "Subject ID")
        or any(str(v).startswith(("R01-", "AMC-")) for v in rna.index[:3])
    )

    if index_looks_like_patients:
        logger.info("  Detected pre-processed CSV format (patients × genes)")
    else:
        logger.info("  Detected raw GEO format (genes × patients) → transposing")
        rna = rna.T
        if log_base:
            logger.info(f"  Applying log{log_base:g}(x + 1)")
            rna = np.log1p(rna) / np.log(log_base)

    rna.index.name = "Case ID"
    detected = rna.notna()
    n_nan = int((~detected).values.sum())
    if n_nan:
        logger.info(f"  {n_nan:,} NA values ({n_nan / rna.size:.0%}) treated as not detected "
                    f"→ filled with {fill_nan_value}")
        rna = rna.fillna(fill_nan_value)
    logger.info(f"  Shape (patients × genes): {rna.shape}")
    return rna, detected


def load_ct_features(
    ct_features_path: str,
    patient_id_col: str = "Case ID",
) -> pd.DataFrame:
    """
    Load the per-patient semantic/clinical feature CSV and return all numeric
    (and boolean) columns indexed by patient ID. Which of them reach the model
    is decided by the tokenizer feature groups in the config.
    """
    logger.info(f"Loading CT semantic/clinical features from {ct_features_path}")
    df = pd.read_csv(ct_features_path)
    df = df.set_index(_find_patient_id_col(df, patient_id_col))
    cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])
    ]
    dropped = sorted(set(df.columns) - set(cols))
    if dropped:
        logger.info(f"  Ignoring non-numeric columns: {dropped}")
    logger.info(f"  Patients: {len(df)} | numeric features: {len(cols)}")
    return df[cols].astype(np.float32)


def load_radiomic_features(
    radiomic_features_path: str,
    patient_id_col: str = "Case ID",
) -> pd.DataFrame:
    logger.info(f"Loading radiomic features from {radiomic_features_path}")
    return pd.read_csv(radiomic_features_path).set_index(patient_id_col)


def _find_patient_id_col(df: pd.DataFrame, preferred: str) -> str:
    """Find the patient ID column, trying common names."""
    candidates = [preferred, "Case ID", "PatientID", "Patient ID",
                  "Subject ID", "subject_id", "patient_id", "ID", "id"]
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        sample = str(df[c].dropna().iloc[0])
        if sample.startswith(("R01", "AMC")):
            return c
    raise ValueError(
        f"Could not find patient ID column. Available columns: {list(df.columns)}\n"
        f"Please set data.sample_id_col to the correct column name."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Gene selection (fitted on the training split only)
# ─────────────────────────────────────────────────────────────────────────────

def select_hvg_idx(rna_train: np.ndarray, n_hvg: int) -> np.ndarray:
    """Column indices of the top-``n_hvg`` most variable genes (computed on train rows); -1 = all."""
    n_hvg = rna_train.shape[1] if n_hvg < 0 else min(n_hvg, rna_train.shape[1])
    var = rna_train.var(axis=0, ddof=1)
    # stable sort so ties are broken deterministically by column order
    return np.sort(np.argsort(-var, kind="stable")[:n_hvg])


def select_cancer_gene_idx(gene_names: List[str], cancer_gene_list_path: str) -> np.ndarray:
    """Column indices of genes present in the OncoKB cancer gene list
    (https://www.oncokb.org/cancer-genes)."""
    pool = set(pd.read_csv(cancer_gene_list_path, sep="\t")["Hugo Symbol"])
    idx = np.array([i for i, g in enumerate(gene_names) if g in pool], dtype=int)
    logger.info(f"Selected {len(idx)} cancer genes from {len(gene_names)} total genes")
    return idx


# ─────────────────────────────────────────────────────────────────────────────
# Alignment
# ─────────────────────────────────────────────────────────────────────────────

def load_aligned_data(
    ct_features_path:       str,
    radiomic_features_path: str,
    rnaseq_path:            str,
    patient_id_col:         str   = "Case ID",
    log_base:               float | None = 2,
    fill_nan_value:         float = 0.0,
) -> Dict:
    """
    Load CT/radiomic features and RNA-Seq and align them on patient ID.
    Nothing is fitted here (no gene selection, imputation or scaling), so the
    result can be reused to build several splits (e.g. k-fold CV).

    Returns dict with keys: ct_arr, rna_arr, rna_detected, sample_ids, gene_names,
    radiomic_names.
    """
    rna_df, detected_df = load_rnaseq(rnaseq_path, log_base=log_base,
                                      fill_nan_value=fill_nan_value)
    ct_df = load_ct_features(ct_features_path, patient_id_col)
    radiomics_df = load_radiomic_features(radiomic_features_path, patient_id_col)

    common_ids = sorted(set(ct_df.index) & set(radiomics_df.index) & set(rna_df.index))
    logger.info(f"Aligned patients: {len(common_ids)} "
                f"(CT {len(ct_df)}, radiomics {len(radiomics_df)}, RNA-Seq {len(rna_df)})")
    if not common_ids:
        raise ValueError(
            "No overlapping patient IDs between CT features, radiomics and RNA-Seq.\n"
            f"CT: {list(ct_df.index[:5])}\nRadiomics: {list(radiomics_df.index[:5])}\n"
            f"RNA-Seq: {list(rna_df.index[:5])}"
        )

    feat_df = ct_df.loc[common_ids].join(radiomics_df.loc[common_ids])
    rna_df = rna_df.loc[common_ids]
    detected_df = detected_df.loc[common_ids]

    n_nan = int(feat_df.isna().sum().sum())
    if n_nan:
        logger.info(f"{n_nan} missing feature values — imputed per split (median of train)")

    return {
        "ct_arr":         feat_df.to_numpy(dtype=np.float32),
        "rna_arr":        rna_df.to_numpy(dtype=np.float32),
        "rna_detected":   detected_df.to_numpy(dtype=bool),
        "sample_ids":     list(common_ids),
        "gene_names":     list(rna_df.columns),
        "radiomic_names": list(feat_df.columns),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Splits
# ─────────────────────────────────────────────────────────────────────────────

def _split_train_val(idx_trainval: np.ndarray, val_share: float, seed: int):
    if val_share <= 0:
        return idx_trainval, np.array([], dtype=int)
    return train_test_split(idx_trainval, test_size=val_share, random_state=seed)


def make_single_split(
    n_samples:  int,
    train_frac: float,
    val_frac:   float,
    test_frac:  float,
    seed:       int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single random train/val/test split. ``val_frac == 0`` gives an empty val split."""
    idx_trainval, idx_test = train_test_split(
        np.arange(n_samples), test_size=test_frac, random_state=seed)
    idx_train, idx_val = _split_train_val(
        idx_trainval, val_frac / (train_frac + val_frac), seed)
    return idx_train, idx_val, idx_test


def make_kfold_splits(
    n_samples:  int,
    n_folds:    int,
    train_frac: float,
    val_frac:   float,
    seed:       int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    K-fold CV: ``n_folds`` disjoint test folds. The rest of each fold is split
    into train/val with share val_frac / (train_frac + val_frac); with
    ``val_frac == 0`` the val split is empty.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    val_share = val_frac / (train_frac + val_frac)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    splits = []
    for fold, (idx_trainval, idx_test) in enumerate(kf.split(np.arange(n_samples))):
        idx_train, idx_val = _split_train_val(idx_trainval, val_share, seed + fold)
        splits.append((idx_train, idx_val, idx_test))
        logger.info(f"Fold {fold}: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")
    return splits


# ─────────────────────────────────────────────────────────────────────────────
# Per-split preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_split(
    data:            Dict,
    idx_train:       np.ndarray,
    idx_val:         np.ndarray,
    idx_test:        np.ndarray,
    radiomic_scaler: str = "robust",
    rnaseq_scaler:   str = "standard",
    n_hvg:           int = 2000,
    cancer_gene_list_path: Optional[str] = None,
    min_detected_frac: float = 0.0,
    candidate_genes: Optional[set] = None,
) -> Dict:
    """
    Gene filtering/selection, imputation and scaling fitted on the train indices only.

    1. Keep genes detected (non-NA in the raw data) in at least
       ``min_detected_frac`` of the TRAIN patients.
    2. Optionally restrict to ``candidate_genes`` (e.g. the vocabulary of a
       pretrained gene decoder).
    3. Among those, ``n_hvg`` most variable genes on train, or the OncoKB cancer
       genes when ``n_hvg == 0``.
    Returns a dict of numpy arrays per split (val entries are None when idx_val
    is empty) plus the fitted objects and selected names.
    """
    ct_arr, rna_arr = data["ct_arr"], data["rna_arr"]

    detected = data.get("rna_detected")
    if detected is not None and min_detected_frac > 0:
        keep = np.flatnonzero(detected[idx_train].mean(axis=0) >= min_detected_frac)
        logger.info(f"Detection filter (≥{min_detected_frac:.0%} of train patients): "
                    f"{len(keep)} / {rna_arr.shape[1]} genes")
    else:
        keep = np.arange(rna_arr.shape[1])

    if candidate_genes is not None:
        n_before = len(keep)
        keep = np.array([i for i in keep if data["gene_names"][i] in candidate_genes], dtype=int)
        logger.info(f"Restricted to the pretrained gene vocabulary: {len(keep)} / {n_before} genes")

    if n_hvg == 0:
        if not cancer_gene_list_path:
            raise ValueError("n_hvg == 0 requires data.cancer_gene_list")
        sub = select_cancer_gene_idx([data["gene_names"][i] for i in keep], cancer_gene_list_path)
    else:
        sub = select_hvg_idx(rna_arr[np.ix_(idx_train, keep)], n_hvg)
        logger.info(f"Selected {len(sub)} HVGs (on train) from {len(keep)} genes")
    gene_idx = keep[sub]
    gene_names = [data["gene_names"][i] for i in gene_idx]
    rna_arr = rna_arr[:, gene_idx]

    ct_sc = get_scaler(radiomic_scaler, impute=True)
    rna_sc = get_scaler(rnaseq_scaler, impute=False)
    ct_sc.fit(ct_arr[idx_train])
    rna_sc.fit(rna_arr[idx_train])

    def tf(idx):
        if len(idx) == 0:
            return None, None
        return ct_sc.transform(ct_arr[idx]), rna_sc.transform(rna_arr[idx])

    out = {"gene_names": gene_names, "radiomic_scaler": ct_sc, "rnaseq_scaler": rna_sc}
    for name, idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
        out[f"ct_{name}"], out[f"rna_{name}"] = tf(idx)
    return out


def build_split_datasets(
    data:            Dict,
    idx_train:       np.ndarray,
    idx_val:         np.ndarray,
    idx_test:        np.ndarray,
    radiomic_scaler: str = "robust",
    rnaseq_scaler:   str = "standard",
    n_hvg:           int = 2000,
    cancer_gene_list_path: Optional[str] = None,
    min_detected_frac: float = 0.0,
    patch_map:       Optional[Dict[str, str]] = None,
    train_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    candidate_genes: Optional[set] = None,
    train_latents:   Optional[np.ndarray] = None,
    offset_fn:       Optional[Callable[[Dict], Dict[str, Optional[np.ndarray]]]] = None,
) -> Tuple[RadiogenomicsDataset, Optional[RadiogenomicsDataset], RadiogenomicsDataset, Dict]:
    """
    Fit preprocessing on the train indices and build (train_ds, val_ds, test_ds, meta).
    ``val_ds`` is None when ``idx_val`` is empty. ``train_latents`` (rows in
    ``idx_train`` order) are attached to the train dataset only. ``offset_fn(p)``
    receives the preprocessed split dict and returns a dict with any of:
      "train" | "val" | "test" : (N, G) offsets or None (clinical-residual model)
      "axes", "score_scale"    : (k, G) gene axes and (k,) score std for the low-rank
                                 head; passed on as meta["lowrank_axes"] and
                                 meta["lowrank_score_scale"]
    """
    logger.info(f"Split: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")
    p = preprocess_split(data, idx_train, idx_val, idx_test, radiomic_scaler,
                         rnaseq_scaler, n_hvg, cancer_gene_list_path, min_detected_frac,
                         candidate_genes)
    sample_ids = data["sample_ids"]
    offsets = offset_fn(p) if offset_fn is not None else {}

    def make_ds(split, idx, transform=None, latents=None):
        if p[f"ct_{split}"] is None:
            return None
        return RadiogenomicsDataset(
            p[f"ct_{split}"], p[f"rna_{split}"], [sample_ids[i] for i in idx],
            p["gene_names"], data["radiomic_names"],
            patch_map=patch_map, transform=transform, latent_targets=latents,
            offsets=offsets.get(split),
        )

    meta = {
        "gene_names":      p["gene_names"],
        "radiomic_names":  data["radiomic_names"],
        "radiomic_scaler": p["radiomic_scaler"],
        "rnaseq_scaler":   p["rnaseq_scaler"],
        "n_samples":       len(sample_ids),
        "n_radiomic":      len(data["radiomic_names"]),
        "n_genes":         len(p["gene_names"]),
        "sample_ids":      sample_ids,
        "lowrank_axes":        offsets.get("axes"),
        "lowrank_score_scale": offsets.get("score_scale"),
    }
    return (make_ds("train", idx_train, train_transform, train_latents), make_ds("val", idx_val),
            make_ds("test", idx_test), meta)


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(
    train_ds:    RadiogenomicsDataset,
    val_ds:      Optional[RadiogenomicsDataset],
    test_ds:     RadiogenomicsDataset,
    batch_size:  int = 16,
    num_workers: int = 0,
    seed:        int = 42,
    drop_last:   bool = True,
) -> Tuple[DataLoader, Optional[DataLoader], DataLoader]:
    """Train loader shuffles. ``drop_last=True`` drops its last incomplete batch (the
    per-gene Pearson loss is computed across the batch). ``drop_last=False`` keeps
    that batch when it holds at least half a batch, so fewer patients are left out
    of each epoch; a smaller remainder is still dropped.
    ``val_loader`` is None if ``val_ds`` is."""

    def make(ds, train: bool, offset: int):
        if ds is None:
            return None
        drop = train and (drop_last or 0 < len(ds) % batch_size < max(2, batch_size // 2))
        return DataLoader(
            ds, batch_size=batch_size, shuffle=train, drop_last=drop,
            num_workers=num_workers, pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed + offset),
        )

    return make(train_ds, True, 0), make(val_ds, False, 1), make(test_ds, False, 2)
