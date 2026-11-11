"""
data_utils.py
─────────────────────────────────────────────────────────────────────────────
Data loading, preprocessing, and splitting utilities for the radiogenomics
cross-modal translation pipeline.

Handles the actual GSE103584 / TCIA NSCLC Radiogenomics file formats:

  ct_features_path  : TCIA clinical/semantic CSV
                      rows = patients, cols include 'Case ID' + 87 semantic features
                      (the "Clinical Data (csv, 46 kB)" from TCIA, NOT metadata.csv)

  rnaseq_path       : GSE103584_R01_NSCLC_RNAseq.txt
                      genes as ROWS, patients (R01-xxx) as COLUMNS
                      values are raw FPKM/RPKM counts → log2(x+1) normalization applied

The loader:
  1. Loads and transposes the RNA-Seq matrix (patients × genes)
  2. Applies log2(x+1) normalization to RNA-Seq counts
  3. Fills NaN gene values with 0 (unexpressed / below detection)
  4. Aligns both matrices on patient ID
  5. Keeps only R01 patients with RNA-Seq data (automatically drops AMC)
  6. Selects top-N highly variable genes
  7. Scales features and splits into train/val/test
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Scaler factory
# ─────────────────────────────────────────────────────────────────────────────

def get_scaler(name: str):
    scalers = {
        "robust":   RobustScaler(),
        "standard": StandardScaler(),
        "minmax":   MinMaxScaler(),
    }
    if name not in scalers:
        raise ValueError(f"Unknown scaler '{name}'. Choose from: {list(scalers)}")
    return scalers[name]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────────────────────────────────────

class RadiogenomicsDataset(Dataset):
    """
    Paired (CT semantic features, RNA-Seq expression) dataset.

    Parameters
    ----------
    ct_features    : np.ndarray, shape (N, F_ct)
    rnaseq         : np.ndarray, shape (N, G)
    sample_ids     : list of str, length N
    gene_names     : list of str, length G
    radiomic_names : list of str, length F_ct
    """

    def __init__(
        self,
        ct_features:    np.ndarray,
        rnaseq:         np.ndarray,
        sample_ids:     List[str],
        gene_names:     List[str],
        radiomic_names: List[str],
        patch_map:      Optional[Dict[str, str]] = None,
    ):
        self.ct_features    = torch.tensor(ct_features, dtype=torch.float32)
        self.rnaseq         = torch.tensor(rnaseq,      dtype=torch.float32)
        self.sample_ids     = sample_ids
        self.gene_names     = gene_names
        self.radiomic_names = radiomic_names
        # patch_map: { patient_id -> path_to_npy_file } or None
        self.patch_map      = patch_map or {}

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            "ct_features": self.ct_features[idx],   # (F_ct,)
            "rnaseq":      self.rnaseq[idx],         # (G,)
            "sample_id":   self.sample_ids[idx],
        }
        pid = self.sample_ids[idx]
        if pid in self.patch_map:
            patch = np.load(self.patch_map[pid])       # (1, D, H, W)
            item["ct_patch"] = torch.tensor(patch, dtype=torch.float32)
        return item


# ─────────────────────────────────────────────────────────────────────────────
# RNA-Seq loader  (handles the actual GEO format)
# ─────────────────────────────────────────────────────────────────────────────

def load_rnaseq(
    rnaseq_path: str,
    log2_normalize: bool = True,
    fill_nan_value: float = 0.0,
) -> pd.DataFrame:
    """
    Load RNA-Seq data. Handles two formats automatically:

    Format A — Raw GEO file (genes as rows, patients as columns, tab-separated):
        GSE103584_R01_NSCLC_RNAseq.txt
        → transposes, applies log2(x+1), fills NaN

    Format B — Pre-processed CSV (patients as rows, genes as columns):
        rnaseq_normalized.csv  (as saved by the data preparation script)
        → loads directly, no transformation needed

    Detection: if the first column/index looks like patient IDs (R01-xxx),
    it's Format B. Otherwise it's Format A.

    Returns DataFrame with shape (N_patients, N_genes),
    index = patient IDs (e.g. 'R01-023'), columns = gene names.
    """
    logger.info(f"Loading RNA-Seq from {rnaseq_path}")
    path = str(rnaseq_path)

    # Detect format by peeking at the first line
    sep = '\t' if path.endswith('.txt') or path.endswith('.txt.gz') else ','
    rna_peek = pd.read_csv(path, sep=sep, index_col=0, nrows=3)

    # Format B: index already contains patient IDs (R01-xxx / AMC-xxx)
    index_looks_like_patients = (
        rna_peek.index.name in ("Case ID", "sample_id", "PatientID", "Subject ID")
        or any(str(v).startswith(("R01-", "AMC-")) for v in rna_peek.index[:3])
    )

    if index_looks_like_patients:
        logger.info("  Detected pre-processed CSV format (patients × genes)")
        rna = pd.read_csv(path, sep=sep, index_col=0)
        rna.index.name = "Case ID"
        logger.info(f"  Shape: {rna.shape}")
        nan_count = rna.isna().sum().sum()
        if nan_count > 0:
            rna = rna.fillna(fill_nan_value)
        return rna

    # Format A: raw GEO file — genes as rows, patients as columns
    logger.info("  Detected raw GEO format (genes × patients)")
    rna = pd.read_csv(path, sep=sep, index_col=0)
    logger.info(f"  Raw shape (genes × patients): {rna.shape}")

    rna = rna.T  # → patients × genes
    rna.index.name = "Case ID"
    logger.info(f"  Transposed shape (patients × genes): {rna.shape}")

    if log2_normalize:
        logger.info("  Applying log2(x + 1) normalization...")
        rna = np.log2(rna + 1)

    nan_before = rna.isna().sum().sum()
    if nan_before > 0:
        logger.info(f"  Filling {nan_before:,} NaN values with {fill_nan_value}")
        rna = rna.fillna(fill_nan_value)

    return rna


# ─────────────────────────────────────────────────────────────────────────────
# CT semantic features loader
# ─────────────────────────────────────────────────────────────────────────────

def load_ct_features(
    ct_features_path: str,
    patient_id_col: str = "Case ID",
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Load the TCIA clinical/semantic CSV (the 46 kB "Clinical Data" file,
    NOT metadata.csv which is the DICOM manifest).

    The clinical CSV has one row per patient and columns for:
      - Patient ID ('Case ID' or similar)
      - 87 semantic CT features (spiculation, lobulation, etc.)
      - Clinical variables (age, gender, histology, stage, survival, etc.)

    Returns:
        ct_df          : DataFrame indexed by patient ID, semantic feature columns only
        semantic_cols  : list of semantic feature column names
    """
    logger.info(f"Loading CT semantic features from {ct_features_path}")
    df = pd.read_csv(ct_features_path)
    logger.info(f"  Shape: {df.shape}")
    logger.info(f"  Columns: {list(df.columns)}")

    # Detect patient ID column (flexible — handles 'Case ID', 'PatientID', etc.)
    id_col = _find_patient_id_col(df, patient_id_col)
    df = df.set_index(id_col)
    logger.info(f"  Patient ID column: '{id_col}'")
    logger.info(f"  Patients: {len(df)}")

    # Separate semantic/radiomic features from clinical metadata columns
    # Clinical columns to exclude (not radiomic features)
    clinical_keywords = [
        'age', 'gender', 'sex', 'histology', 'grade', 'stage', 'survival',
        'recurrence', 'ethnicity', 'smoking', 'treatment', 'date', 'time',
        'weight', 'egfr', 'kras', 'alk', 'mutation', 'status', 'days',
        'tnm', 'pathol', 'clinical', 'collection', 'subject',
    ]

    all_cols = list(df.columns)
    semantic_cols = [
        c for c in all_cols
        if not any(kw in c.lower() for kw in clinical_keywords)
        and df[c].dtype in [np.float64, np.int64, float, int]
        or _is_binary_semantic(df[c])
    ]

    # If auto-detection fails, use all numeric columns
    if len(semantic_cols) < 10:
        logger.warning("Auto-detection of semantic columns found < 10 features. "
                       "Using all numeric columns instead.")
        semantic_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(df[c])]

    logger.info(f"  Semantic feature columns detected: {len(semantic_cols)}")
    logger.info(f"  First few: {semantic_cols[:5]}")

    return df[semantic_cols], semantic_cols

def load_radiomic_features(
    radiomic_features_path: str,
    patient_id_col: str = "Case ID",
) -> pd.DataFrame:
    logger.info(f"Loading radiomic features from {radiomic_features_path}")
    df = pd.read_csv(radiomic_features_path)
    df = df.set_index(patient_id_col)

    return df


def _find_patient_id_col(df: pd.DataFrame, preferred: str) -> str:
    """Find the patient ID column, trying common names."""
    candidates = [preferred, 'Case ID', 'PatientID', 'Patient ID',
                  'Subject ID', 'subject_id', 'patient_id', 'ID', 'id']
    for c in candidates:
        if c in df.columns:
            return c
    # Fallback: first column that looks like patient IDs
    for c in df.columns:
        sample = str(df[c].dropna().iloc[0])
        if sample.startswith('R01') or sample.startswith('AMC'):
            return c
    raise ValueError(
        f"Could not find patient ID column. Available columns: {list(df.columns)}\n"
        f"Please set patient_id_col to the correct column name."
    )


def _is_binary_semantic(series: pd.Series) -> bool:
    """Returns True if a column looks like a binary semantic feature (0/1 or yes/no)."""
    vals = series.dropna().unique()
    return set(vals).issubset({0, 1, 0.0, 1.0, 'yes', 'no', 'Yes', 'No',
                                True, False, 'true', 'false'})


# ─────────────────────────────────────────────────────────────────────────────
# Highly Variable Gene selection
# ─────────────────────────────────────────────────────────────────────────────

def select_hvg(
    rna_df: pd.DataFrame,
    n_hvg: int,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Select the top-N most variable genes by variance across patients.
    Input: patients × genes DataFrame.
    Returns: filtered DataFrame and list of selected gene names.
    """
    variances  = rna_df.var(axis=0)
    top_genes  = variances.nlargest(n_hvg).index.tolist()
    logger.info(f"Selected {len(top_genes)} HVGs from {len(rna_df.columns)} total genes")
    return rna_df[top_genes], top_genes


# ─────────────────────────────────────────────────────────────────────────────

def select_cancer_genes(rna_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Select the intersection of genes from the dataset and the cancer gene list
    from OncoKB https://www.oncokb.org/cancer-genes
    """

    gene_pool = pd.read_csv('/home/vahe/Downloads/cancerGeneList.csv', sep='\t')
    gene_names_c = gene_pool['Hugo Symbol'].array

    genes = np.intersect1d(rna_df.columns, gene_names_c.tolist(), assume_unique=True).tolist()

    logger.info(f"Selected {len(genes)} cancer genes from {len(rna_df.columns)} total genes")

    return rna_df[genes], genes


# ─────────────────────────────────────────────────────────────────────────────
# Main preprocessing pipeline
# ─────────────────────────────────────────────────────────────────────────────

def load_and_preprocess(
    ct_features_path:  str,
    radiomic_features_path: str,
    rnaseq_path:       str,
    # accept both spellings used in train.py / config
    patient_id_col:    str   = "Case ID",
    sample_id_col:     str   = None,        # alias for patient_id_col
    radiomic_scaler:   str   = "robust",
    rnaseq_scaler:     str   = "standard",
    n_hvg:             int   = 2000,
    log2_normalize:    bool  = True,
    fill_nan_value:    float = 0.0,
    use_pca_output:    bool  = False,       # kept for API compatibility; handled in train.py
    pca_components:    int   = 128,         # kept for API compatibility; handled in train.py
    train_frac:        float = 0.70,
    val_frac:          float = 0.15,
    test_frac:         float = 0.15,
    seed:              int   = 42,
    patch_map:         Optional[Dict[str, str]] = None,
) -> Tuple[RadiogenomicsDataset, RadiogenomicsDataset, RadiogenomicsDataset, Dict]:
    """
    Full preprocessing pipeline (single train/val/test split).
    Returns (train_ds, val_ds, test_ds, meta).

    meta dict contains:
        gene_names      : List[str]
        radiomic_names  : List[str]
        radiomic_scaler : fitted scaler
        rnaseq_scaler   : fitted scaler
        n_samples       : int
        n_radiomic      : int
        n_genes         : int
        sample_ids      : List[str]  (all aligned IDs, in order)
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, \
        "train/val/test fractions must sum to 1.0"

    data = load_aligned_data(
        ct_features_path=ct_features_path,
        radiomic_features_path=radiomic_features_path,
        rnaseq_path=rnaseq_path,
        patient_id_col=sample_id_col or patient_id_col,
        n_hvg=n_hvg,
        log2_normalize=log2_normalize,
        fill_nan_value=fill_nan_value,
    )

    idx_train, idx_val, idx_test = make_single_split(
        len(data["sample_ids"]), train_frac, val_frac, test_frac, seed)

    return build_split_datasets(
        data, idx_train, idx_val, idx_test,
        radiomic_scaler=radiomic_scaler,
        rnaseq_scaler=rnaseq_scaler,
        patch_map=patch_map,
    )


def load_aligned_data(
    ct_features_path:       str,
    radiomic_features_path: str,
    rnaseq_path:            str,
    patient_id_col:         str   = "Case ID",
    n_hvg:                  int   = 2000,
    log2_normalize:         bool  = True,
    fill_nan_value:         float = 0.0,
) -> Dict:
    """
    Load CT/radiomic features and RNA-Seq, align on patient ID, select genes and
    drop rows with NaN features. No splitting or scaling happens here, so the
    result can be reused to build several splits (e.g. k-fold CV).

    Returns dict with keys: ct_arr, rna_arr, sample_ids, gene_names, radiomic_names.
    """
    # ── Load RNA-Seq ──────────────────────────────────────────────────────────
    rna_df = load_rnaseq(rnaseq_path,
                         log2_normalize=log2_normalize,
                         fill_nan_value=fill_nan_value)

    # ── Load CT semantic features ─────────────────────────────────────────────
    ct_df, semantic_cols = load_ct_features(ct_features_path, patient_id_col)
    radiomics_df = load_radiomic_features(radiomic_features_path, patient_id_col)

    merged_df = ct_df.join(radiomics_df, how='inner')

    if len(merged_df) != len(ct_df):
        logger.warning(f"Some patients in CT features are missing in radiomic features. "
                       f"CT: {len(ct_df)}, Radiomics: {len(radiomics_df)}, Merged: {len(merged_df)}")

    # ── Align on patient ID ───────────────────────────────────────────────────
    common_ids = sorted(set(ct_df.index) & set(rna_df.index) & set(radiomics_df.index))
    logger.info(f"Aligned patients: {len(common_ids)} "
                f"(CT had {len(ct_df)}, RNA-Seq had {len(rna_df)}, Radiomics had {len(radiomics_df)})")

    if len(common_ids) == 0:
        raise ValueError(
            "No overlapping patient IDs found between CT features and RNA-Seq.\n"
            f"CT index sample: {list(ct_df.index[:5])}\n"
            f"RNA-Seq index sample: {list(rna_df.index[:5])}\n"
            f"Radiomics index sample: {list(radiomics_df.index[:5])}"
        )

    merged_df = merged_df.loc[common_ids]
    rna_df = rna_df.loc[common_ids]

    # ── Gene selection ─────────────────────────────────────────────────────────
    if n_hvg == 0:
        rna_df, gene_names = select_cancer_genes(rna_df)
    else:
        n_hvg_actual = min(n_hvg, len(rna_df.columns))
        rna_df, gene_names = select_hvg(rna_df, n_hvg_actual)

    radiomic_names = list(merged_df.columns)
    sample_ids     = list(common_ids)

    # ── Convert to numpy ──────────────────────────────────────────────────────
    merged_arr  = merged_df.values.astype(np.float32)
    rna_arr = rna_df.values.astype(np.float32)

    # ── Drop rows with NaN in CT features ────────────────────────────────────
    nan_mask = ~np.isnan(merged_arr).any(axis=1)
    if nan_mask.sum() < len(sample_ids):
        n_dropped = len(sample_ids) - nan_mask.sum()
        dropped = [s for s, m in zip(sample_ids, nan_mask) if not m]
        logger.warning(f"Dropping {n_dropped} samples with NaN CT features: {dropped}")
        merged_arr     = merged_arr[nan_mask]
        rna_arr    = rna_arr[nan_mask]
        sample_ids = [s for s, m in zip(sample_ids, nan_mask) if m]

    logger.info(f"Final dataset: {len(sample_ids)} samples | "
                f"{merged_arr.shape[1]} CT features | "
                f"{rna_arr.shape[1]} genes")

    return {
        "ct_arr":         merged_arr,
        "rna_arr":        rna_arr,
        "sample_ids":     sample_ids,
        "gene_names":     gene_names,
        "radiomic_names": radiomic_names,
    }


def make_single_split(
    n_samples:  int,
    train_frac: float,
    val_frac:   float,
    test_frac:  float,
    seed:       int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single random train/val/test split by the configured fractions."""
    idx_trainval, idx_test = train_test_split(
        np.arange(n_samples), test_size=test_frac, random_state=seed)
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=val_frac / (train_frac + val_frac),
        random_state=seed,
    )
    return idx_train, idx_val, idx_test


def make_kfold_splits(
    n_samples:  int,
    n_folds:    int,
    train_frac: float,
    val_frac:   float,
    seed:       int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    K-fold CV splits. The data is partitioned into ``n_folds`` disjoint test
    folds (each patient is tested exactly once). For each fold, the remaining
    patients are split into train/val with the same train:val ratio as in the
    config (val share = val_frac / (train_frac + val_frac)).

    Returns a list of (idx_train, idx_val, idx_test) per fold.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    val_share = val_frac / (train_frac + val_frac)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    splits = []
    for fold, (idx_trainval, idx_test) in enumerate(kf.split(np.arange(n_samples))):
        idx_train, idx_val = train_test_split(
            idx_trainval, test_size=val_share, random_state=seed + fold)
        splits.append((idx_train, idx_val, idx_test))
        logger.info(f"Fold {fold}: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")
    return splits


def build_split_datasets(
    data:            Dict,
    idx_train:       np.ndarray,
    idx_val:         np.ndarray,
    idx_test:        np.ndarray,
    radiomic_scaler: str = "robust",
    rnaseq_scaler:   str = "standard",
    patch_map:       Optional[Dict[str, str]] = None,
) -> Tuple[RadiogenomicsDataset, RadiogenomicsDataset, RadiogenomicsDataset, Dict]:
    """
    Fit scalers on the train indices only and build (train_ds, val_ds, test_ds, meta).
    """
    merged_arr     = data["ct_arr"]
    rna_arr        = data["rna_arr"]
    sample_ids     = data["sample_ids"]
    gene_names     = data["gene_names"]
    radiomic_names = data["radiomic_names"]

    logger.info(f"Split: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")

    # ── Fit scalers on TRAIN only ─────────────────────────────────────────────
    ct_sc  = get_scaler(radiomic_scaler)
    rna_sc = get_scaler(rnaseq_scaler)

    ct_train  = ct_sc.fit_transform(merged_arr[idx_train])
    rna_train = rna_sc.fit_transform(rna_arr[idx_train])

    ct_val    = ct_sc.transform(merged_arr[idx_val])
    rna_val   = rna_sc.transform(rna_arr[idx_val])

    ct_test   = ct_sc.transform(merged_arr[idx_test])
    rna_test  = rna_sc.transform(rna_arr[idx_test])

    # ── Build Dataset objects ─────────────────────────────────────────────────
    def make_ds(ct, rna, idx):
        ids = [sample_ids[i] for i in idx]
        return RadiogenomicsDataset(ct, rna, ids, gene_names, radiomic_names,
                                   patch_map=patch_map)

    train_ds = make_ds(ct_train, rna_train, idx_train)
    val_ds   = make_ds(ct_val,   rna_val,   idx_val)
    test_ds  = make_ds(ct_test,  rna_test,  idx_test)

    meta = {
        "gene_names":      gene_names,
        "radiomic_names":  radiomic_names,
        "radiomic_scaler": ct_sc,
        "rnaseq_scaler":   rna_sc,
        "n_samples":       len(sample_ids),
        "n_radiomic":      merged_arr.shape[1],
        "n_genes":         rna_arr.shape[1],
        "sample_ids":      sample_ids,
    }

    return train_ds, val_ds, test_ds, meta


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def collate_with_patches(batch):
    """
    Custom collate that handles batches where:
      - some samples have 'ct_patch' and some don't (missing DICOM)
      - patches may have mismatched sizes (e.g. stale 32^3 files mixed with
        new 48^3 or 64^3 files left over from a previous precompute run)

    Strategy:
      - The reference shape is taken from the LARGEST patch in the batch
        (majority / most recently extracted size wins).
      - Patches smaller than the reference are resized via trilinear
        interpolation — this is a graceful fallback, not normal operation.
        Run `rm data/ct_patches/*.npy && python precompute_patches.py` to
        rebuild a clean, same-size cache whenever you change patch_size.
      - Missing patches (None) are filled with zeros at the reference size.
    """
    import torch.nn.functional as _F

    ct_features = torch.stack([b["ct_features"] for b in batch])
    rnaseq      = torch.stack([b["rnaseq"]      for b in batch])
    sample_ids  = [b["sample_id"] for b in batch]

    patches = [b.get("ct_patch") for b in batch]
    if any(p is not None for p in patches):
        # Reference shape = shape of the largest patch present
        ref_shape = max(
            (p.shape for p in patches if p is not None),
            key=lambda s: s[1] * s[2] * s[3],   # volume
        )

        def _conform(p):
            if p is None:
                return torch.zeros(ref_shape)
            if p.shape == ref_shape:
                return p
            # Stale patch at wrong size — resize gracefully
            return _F.interpolate(
                p.unsqueeze(0),                          # (1, C, D, H, W)
                size=ref_shape[1:],
                mode="trilinear",
                align_corners=False,
            ).squeeze(0)                                 # (C, D, H, W)

        patches_stacked = torch.stack([_conform(p) for p in patches])
        return {"ct_features": ct_features, "rnaseq": rnaseq,
                "sample_id": sample_ids, "ct_patch": patches_stacked}
    else:
        return {"ct_features": ct_features, "rnaseq": rnaseq,
                "sample_id": sample_ids}


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def build_dataloaders(
    train_ds:    RadiogenomicsDataset,
    val_ds:      RadiogenomicsDataset,
    test_ds:     RadiogenomicsDataset,
    batch_size:  int = 16,
    num_workers: int = 0,
    seed:        int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    g = torch.Generator()
    g.manual_seed(seed)
    
    # pin_memory speeds up CPU→GPU transfers but only works when CUDA is available.
    # Setting it True on a CPU-only machine causes a harmless but noisy warning.
    pin = torch.cuda.is_available()
    # Use custom collate so batches with mixed patch availability don't crash
    has_patches = any(len(ds.patch_map) > 0 for ds in (train_ds, val_ds, test_ds))
    collate_fn  = collate_with_patches if has_patches else None
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin, drop_last=False,
        collate_fn=collate_fn, worker_init_fn=seed_worker, generator=g)
    val_loader   = DataLoader(
        val_ds,   batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
        collate_fn=collate_fn, worker_init_fn=seed_worker, generator=g)
    test_loader  = DataLoader(
        test_ds,  batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
        collate_fn=collate_fn, worker_init_fn=seed_worker, generator=g)
    return train_loader, val_loader, test_loader
