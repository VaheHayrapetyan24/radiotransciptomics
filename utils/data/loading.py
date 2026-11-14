"""
Loading the tabular inputs and aligning them on patient ID.

  ct_features_path       : per-patient CT semantic + clinical feature CSV
  radiomic_features_path : per-patient PyRadiomics feature CSV
  rnaseq_path            : RNA-seq, either the raw GEO file (genes × patients, log(x+1)
                           applied) or a pre-processed CSV (patients × genes). In the GEO
                           file an NA means the gene was below the detection cutoff (no
                           zeros are ever reported), so NA is treated as "not detected":
                           filled with 0 and tracked in a detection mask.

Nothing is fitted here, so the result can be reused for every fold.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PATIENT_ID_COLUMNS = ["Case ID", "PatientID", "Patient ID", "Subject ID", "subject_id",
                      "patient_id", "ID", "id"]


def load_rnaseq(rnaseq_path: str, log_base: float | None = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load RNA-seq as a (patients × genes) DataFrame indexed by patient ID.

    Raw GEO file (genes as rows): transposed, then log_base(x + 1) (``log_base=None``
    skips the log). Pre-processed CSV (patients as rows): loaded as is.

    Returns (expression, detected): NaNs in ``expression`` are filled with 0;
    ``detected`` is the boolean mask of the non-NaN entries before filling.
    """
    logger.info(f"Loading RNA-Seq from {rnaseq_path}")
    path = str(rnaseq_path)
    separator = "\t" if path.endswith((".txt", ".txt.gz")) else ","

    expression = pd.read_csv(path, sep=separator, index_col=0)
    rows_are_patients = (
        expression.index.name in ("Case ID", "sample_id", "PatientID", "Subject ID")
        or any(str(row).startswith(("R01-", "AMC-")) for row in expression.index[:3])
    )
    if rows_are_patients:
        logger.info("  Detected pre-processed CSV format (patients × genes)")
    else:
        logger.info("  Detected raw GEO format (genes × patients) → transposing")
        expression = expression.T
        if log_base:
            logger.info(f"  Applying log{log_base:g}(x + 1)")
            expression = np.log1p(expression) / np.log(log_base)

    expression.index.name = "Case ID"
    detected = expression.notna()
    n_missing = int((~detected).values.sum())
    if n_missing:
        logger.info(f"  {n_missing:,} NA values ({n_missing / expression.size:.0%}) treated as "
                    f"not detected → filled with 0.0")
        expression = expression.fillna(0.0)
    logger.info(f"  Shape (patients × genes): {expression.shape}")
    return expression, detected


def find_patient_id_column(df: pd.DataFrame, preferred: str) -> str:
    """The patient ID column: ``preferred``, a common name, or the first column whose
    values look like R01/AMC patient IDs."""
    for column in [preferred, *PATIENT_ID_COLUMNS]:
        if column in df.columns:
            return column
    for column in df.columns:
        if str(df[column].dropna().iloc[0]).startswith(("R01", "AMC")):
            return column
    raise ValueError(f"Could not find patient ID column. Available columns: {list(df.columns)}\n"
                     f"Please set data.sample_id_col to the correct column name.")


def load_ct_features(ct_features_path: str, patient_id_col: str = "Case ID") -> pd.DataFrame:
    """
    The numeric (and boolean) columns of the CT semantic/clinical feature CSV, indexed by
    patient ID. Which of them reach the model is decided by the tokenizer feature groups.
    """
    logger.info(f"Loading CT semantic/clinical features from {ct_features_path}")
    features_df = pd.read_csv(ct_features_path)
    features_df = features_df.set_index(find_patient_id_column(features_df, patient_id_col))
    numeric_columns = [
        column for column in features_df.columns
        if pd.api.types.is_numeric_dtype(features_df[column])
        or pd.api.types.is_bool_dtype(features_df[column])
    ]
    dropped = sorted(set(features_df.columns) - set(numeric_columns))
    if dropped:
        logger.info(f"  Ignoring non-numeric columns: {dropped}")
    logger.info(f"  Patients: {len(features_df)} | numeric features: {len(numeric_columns)}")
    return features_df[numeric_columns].astype(np.float32)


def load_radiomic_features(radiomic_features_path: str, patient_id_col: str = "Case ID") -> pd.DataFrame:
    """The PyRadiomics feature CSV, indexed by patient ID."""
    logger.info(f"Loading radiomic features from {radiomic_features_path}")
    return pd.read_csv(radiomic_features_path).set_index(patient_id_col)


def load_aligned_data(
    ct_features_path: str,
    radiomic_features_path: str,
    rnaseq_path: str,
    patient_id_col: str = "Case ID",
    log_base: float | None = 2,
) -> dict:
    """
    Load the CT/clinical features, the radiomic features and RNA-seq, keeping the
    patients present in all three (sorted by ID).

    Returns a dict with:
      features      : (N, F) float32, CT semantic + clinical + radiomic columns
      feature_names : the F column names
      expression    : (N, G) float32, log expression (0 where not detected)
      detected      : (N, G) bool, False where the raw value was NA
      gene_names    : the G gene symbols
      sample_ids    : the N patient IDs
    """
    expression_df, detected_df = load_rnaseq(rnaseq_path, log_base=log_base)
    ct_df = load_ct_features(ct_features_path, patient_id_col)
    radiomics_df = load_radiomic_features(radiomic_features_path, patient_id_col)

    common_ids = sorted(set(ct_df.index) & set(radiomics_df.index) & set(expression_df.index))
    logger.info(f"Aligned patients: {len(common_ids)} "
                f"(CT {len(ct_df)}, radiomics {len(radiomics_df)}, RNA-Seq {len(expression_df)})")
    if not common_ids:
        raise ValueError(
            "No overlapping patient IDs between CT features, radiomics and RNA-Seq.\n"
            f"CT: {list(ct_df.index[:5])}\nRadiomics: {list(radiomics_df.index[:5])}\n"
            f"RNA-Seq: {list(expression_df.index[:5])}")

    features_df = ct_df.loc[common_ids].join(radiomics_df.loc[common_ids])
    expression_df = expression_df.loc[common_ids]
    detected_df = detected_df.loc[common_ids]

    n_missing = int(features_df.isna().sum().sum())
    if n_missing:
        logger.info(f"{n_missing} missing feature values — imputed per split (median of train)")

    return {
        "features": features_df.to_numpy(dtype=np.float32),
        "feature_names": list(features_df.columns),
        "expression": expression_df.to_numpy(dtype=np.float32),
        "detected": detected_df.to_numpy(dtype=bool),
        "gene_names": list(expression_df.columns),
        "sample_ids": list(common_ids),
    }
