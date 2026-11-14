"""
PyRadiomics features of every tumour (the imaging.radiomics_csv input of train.py), and
their log / arcsinh normalisation.

    # extract: whole CT volume + aligned mask per patient → imaging.radiomics_csv
    uv run python -m scripts.preprocessing.radiomics_extraction extract [--output PATH] [--overwrite]
    # normalise an extracted CSV → data/radiomics_features_normalized.csv
    uv run python -m scripts.preprocessing.radiomics_extraction normalize [--input PATH] [--output PATH]
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics.firstorder import RadiomicsFirstOrder
from radiomics.glcm import RadiomicsGLCM
from radiomics.glrlm import RadiomicsGLRLM
from radiomics.glszm import RadiomicsGLSZM
from radiomics.ngtdm import RadiomicsNGTDM
from radiomics.shape import RadiomicsShape
from tqdm import tqdm

from utils.config import DEFAULT_CONFIG, REPO_ROOT, load_config
from utils.imaging.dicom_io import Spacing
from utils.imaging.patches import get_volume_and_mask_full_aligned
from utils.imaging.tcia_paths import build_aim_coord_map

FEATURE_CLASSES = [RadiomicsFirstOrder, RadiomicsGLCM, RadiomicsGLRLM, RadiomicsGLSZM,
                   RadiomicsNGTDM, RadiomicsShape]
FIRST_ORDER_VOXEL_SHIFT = 2000   # keeps first-order energy features positive for HU < 0

# The R01 patients with a CT patch (the patients the features were extracted for)
PATIENT_IDS = [
    "R01-003", "R01-004", "R01-005", "R01-006", "R01-007", "R01-012", "R01-013", "R01-014",
    "R01-015", "R01-016", "R01-017", "R01-018", "R01-021", "R01-022", "R01-023", "R01-024",
    "R01-026", "R01-027", "R01-028", "R01-029", "R01-031", "R01-032", "R01-033", "R01-034",
    "R01-035", "R01-037", "R01-038", "R01-039", "R01-040", "R01-041", "R01-042", "R01-043",
    "R01-046", "R01-048", "R01-049", "R01-051", "R01-052", "R01-054", "R01-055", "R01-056",
    "R01-057", "R01-059", "R01-060", "R01-061", "R01-062", "R01-063", "R01-064", "R01-065",
    "R01-066", "R01-067", "R01-068", "R01-069", "R01-071", "R01-072", "R01-073", "R01-076",
    "R01-077", "R01-078", "R01-079", "R01-080", "R01-081", "R01-083", "R01-084", "R01-089",
    "R01-091", "R01-093", "R01-094", "R01-096", "R01-097", "R01-098", "R01-099", "R01-100",
    "R01-101", "R01-102", "R01-103", "R01-104", "R01-105", "R01-106", "R01-107", "R01-108",
    "R01-109", "R01-110", "R01-111", "R01-112", "R01-113", "R01-114", "R01-115", "R01-116",
    "R01-117", "R01-118", "R01-119", "R01-120", "R01-121", "R01-122", "R01-123", "R01-124",
    "R01-125", "R01-126", "R01-127", "R01-128", "R01-129", "R01-130", "R01-131", "R01-132",
    "R01-133", "R01-134", "R01-135", "R01-136", "R01-137", "R01-138", "R01-139", "R01-140",
    "R01-141", "R01-142", "R01-144", "R01-145", "R01-146",
]


def numpy_to_sitk(volume: np.ndarray, spacing: Spacing = Spacing(1.0, 1.0, 1.0)) -> sitk.Image:
    """(D, H, W) array → SimpleITK image with (x, y, z) spacing in mm."""
    image = sitk.GetImageFromArray(volume.astype(np.float32))
    image.SetSpacing((spacing.x, spacing.y, spacing.z))
    image.SetOrigin((0.0, 0.0, 0.0))
    return image


def extract_all_features(volume_hu: np.ndarray, mask: np.ndarray, spacing: Spacing) -> pd.DataFrame:
    """One row with every feature of every PyRadiomics class, named <Class>_<feature>."""
    volume_image = numpy_to_sitk(volume_hu, spacing)
    mask_image = numpy_to_sitk(mask, spacing)

    class_features = []
    for feature_class in FEATURE_CLASSES:
        if feature_class == RadiomicsFirstOrder:
            extractor = feature_class(volume_image, mask_image, voxelArrayShift=FIRST_ORDER_VOXEL_SHIFT)
        else:
            extractor = feature_class(volume_image, mask_image)
        extractor.enableAllFeatures()
        names, values = zip(*extractor.execute().items())
        values = np.array(values, dtype=float).flatten()
        class_features.append(pd.DataFrame([values], columns=[f"{feature_class.__name__}_{name}"
                                                              for name in names]))
    return pd.concat(class_features, axis=1)


def extract_single_patient_features(patient_id: str, coords_csv: str, dicom_root: str
                                    ) -> tuple[str, pd.DataFrame]:
    coord_map = build_aim_coord_map(coords_csv)
    volume_hu, mask, spacing = get_volume_and_mask_full_aligned(patient_id, dicom_root, coord_map)
    feature_df = extract_all_features(volume_hu, mask, spacing)
    feature_df.insert(0, "Case ID", patient_id)
    return patient_id, feature_df


def extract_radiomics_features_for_patients(patient_ids: list[str], coords_csv: str, dicom_root: str,
                                            max_workers: int | None = None
                                            ) -> tuple[pd.DataFrame, list[str]]:
    """Features of all patients (in parallel) and the IDs that failed."""
    if max_workers is None:
        max_workers = max(1, min(8, (os.cpu_count() or 8)))

    patient_rows = []
    failed_patient_ids: list[str] = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(extract_single_patient_features, patient_id, coords_csv, dicom_root):
                   patient_id for patient_id in patient_ids}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing patients"):
            patient_id = futures[future]
            try:
                _, feature_df = future.result()
                patient_rows.append(feature_df)
            except Exception as exc:
                failed_patient_ids.append(patient_id)
                print(f"Failed to process {patient_id}: {exc}")

    if not patient_rows:
        return pd.DataFrame(), failed_patient_ids
    # keep the union of all columns, so rows with missing feature values do not drop columns
    features_df = pd.concat(patient_rows, axis=0, ignore_index=True, sort=False)
    features_df = features_df.loc[:, ~features_df.columns.duplicated()].copy()
    return features_df.fillna(np.nan), failed_patient_ids


def normalize_radiomics_dataframe(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per feature column: log1p if the column is non-negative for every case, else arcsinh
    (smooth through zero, defined for negatives); then z-score. Constant columns become 0.
    The "Case ID" column is kept first.
    """
    case_ids = features_df["Case ID"]
    feature_columns = [column for column in features_df.columns if column != "Case ID"]
    values_df = features_df[feature_columns].astype(float)

    transformed = pd.DataFrame(index=values_df.index)
    for column in feature_columns:
        values = values_df[column]
        transformed[column] = np.log1p(values) if (values >= 0).all() else np.arcsinh(values)

    std = transformed.std()
    constant_columns = std[std == 0].index.tolist()
    if constant_columns:
        transformed[constant_columns] = 0.0
        std = std.replace(0, 1)
    normalized_df = (transformed - transformed.mean()) / std
    normalized_df.insert(0, "Case ID", case_ids.to_numpy())
    return normalized_df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["extract", "normalize"])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--input", default=None, help="normalize: CSV to normalise (default: imaging.radiomics_csv)")
    parser.add_argument("--output", default=None,
                        help="extract: default imaging.radiomics_csv; "
                             "normalize: default data/radiomics_features_normalized.csv")
    parser.add_argument("--overwrite", action="store_true", help="extract: replace an existing output CSV")
    args = parser.parse_args()

    cfg = load_config(Path(args.config).resolve())
    os.chdir(REPO_ROOT)
    imaging_cfg = cfg.get("imaging", {})

    if args.command == "extract":
        output = Path(args.output or imaging_cfg["radiomics_csv"])
        if output.exists() and not args.overwrite:
            raise SystemExit(f"{output} exists (it may be the training input); pass --overwrite "
                             "or a different --output")
        features_df, failed_patient_ids = extract_radiomics_features_for_patients(
            PATIENT_IDS, imaging_cfg.get("coords_csv", "data/aim_nodule_coords.csv"),
            imaging_cfg.get("dicom_root", ""))
        if failed_patient_ids:
            print("Failed patient IDs:\n" + "\n".join(failed_patient_ids))
        features_df.to_csv(output, index=False)
        print(f"Saved radiomics features to {output}")
    else:
        source = Path(args.input or imaging_cfg["radiomics_csv"])
        output = Path(args.output or "data/radiomics_features_normalized.csv")
        normalize_radiomics_dataframe(pd.read_csv(source)).to_csv(output, index=False)
        print(f"Saved normalized radiomics features to {output}")


if __name__ == "__main__":
    main()
