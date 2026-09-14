import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor
from tqdm import tqdm
from radiomics.firstorder import RadiomicsFirstOrder
from radiomics.glcm import RadiomicsGLCM
from radiomics.glrlm import RadiomicsGLRLM
from radiomics.glszm import RadiomicsGLSZM
from radiomics.ngtdm import RadiomicsNGTDM
from radiomics.shape import RadiomicsShape
from typing_extensions import OrderedDict

from train import load_config
from utils.dicom_utils import (
    Spacing,
    build_aim_coord_map,
    get_volume_and_mask_full_aligned,
)


def numpy_to_sitk(arr, spacing=Spacing(1.0, 1.0, 1.0)):
    # arr shape: (D, H, W) — SimpleITK expects z,y,x order to match numpy by default
    img = sitk.GetImageFromArray(arr.astype(np.float32))
    img.SetSpacing((spacing.x, spacing.y, spacing.z))   # (x, y, z) spacing in mm — get this from your original DICOM/NIfTI
    img.SetOrigin((0.0, 0.0, 0.0))
    return img





def extract_radiomics_features_for_patch(patch_path: Path):
    patch_np = np.load(patch_path)  # shape: (2, D, H, W)
    ct_np = patch_np[0]  # channel 0 = CT
    mask_np = patch_np[1]  # channel 1 = mask

    ct_sitk = numpy_to_sitk(ct_np)
    mask_sitk = numpy_to_sitk(mask_np)

    extractor = featureextractor.RadiomicsFeatureExtractor()
    result = extractor.execute(ct_sitk, mask_sitk)

    for key, val in result.items():
        if not key.startswith('diagnostics_'):
            print(key, val)

def extract_radiomics_features(
        volume_hu: np.ndarray,
        mask: np.ndarray,
        spacing: Spacing,
) -> OrderedDict:
    """
    Extract radiomics features from a 2-channel CT+mask tumor patch.

    Parameters
    ----------
    volume_hu : np.ndarray
        3D CT volume in Hounsfield units (shape: D, H, W)
    mask : np.ndarray
        3D binary mask (shape: D, H, W)
    spacing : Spacing
        Voxel spacing in mm (x, y, z)

    Returns
    -------
    OrderedDict
        Radiomics features extracted from the patch.
    """
    ct_sitk = numpy_to_sitk(volume_hu, spacing)
    mask_sitk = numpy_to_sitk(mask, spacing)

    extractor = featureextractor.RadiomicsFeatureExtractor()
    # extractor.settings["voxelArrayShift"] = 2000
    result = extractor.execute(ct_sitk, mask_sitk)

    return result


def extract_all_features(volume_hu: np.ndarray, mask: np.ndarray, spacing: Spacing) -> pd.DataFrame:
    volume_sitk = numpy_to_sitk(volume_hu, spacing)
    mask_sitk = numpy_to_sitk(mask, spacing)

    feature_dfs = []
    for feature_class in [RadiomicsFirstOrder, RadiomicsGLCM, RadiomicsGLRLM, RadiomicsGLSZM, RadiomicsNGTDM, RadiomicsShape]:
        
        if feature_class == RadiomicsFirstOrder:
            feature_extractor = feature_class(volume_sitk, mask_sitk, voxelArrayShift=2000)
        else:
            feature_extractor = feature_class(volume_sitk, mask_sitk)
        feature_extractor.enableAllFeatures()

        # print(feature_extractor.voxelArrayShift)
        names, values = zip(*feature_extractor.execute().items())

        names = np.array(names)
        values = np.array(values, dtype=float).flatten()

        df = pd.DataFrame([values], columns=[f"{feature_class.__name__}_{n}" for n in names])

        feature_dfs.append(df)

    return pd.concat(feature_dfs, axis=1)

def _extract_single_patient_features(patient_id: str, coords_csv: str, dicom_root: str) -> tuple[str, pd.DataFrame]:
    coord_map = build_aim_coord_map(coords_csv)
    volume_hu, mask, spacing = get_volume_and_mask_full_aligned(patient_id, dicom_root, coord_map)
    feature_df = extract_all_features(volume_hu, mask, spacing)
    feature_df.insert(0, "Case ID", patient_id)
    return patient_id, feature_df


def extract_radiomics_features_for_patients(
        patient_ids: list[str], 
        coords_csv: str,
        dicom_root: str,
        max_workers: int | None = None,
    ) -> tuple[pd.DataFrame, list[str]]:
    if max_workers is None:
        max_workers = max(1, min(8, (os.cpu_count() or 8)))

    all_rows = []
    failed_patient_ids: list[str] = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_extract_single_patient_features, patient_id, coords_csv, dicom_root): patient_id
            for patient_id in patient_ids
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing patients"):
            patient_id = futures[future]
            try:
                _, feature_df = future.result()
                all_rows.append(feature_df)
            except Exception as exc:
                failed_patient_ids.append(patient_id)
                print(f"Failed to process {patient_id}: {exc}")

    if all_rows:
        # Keep the union of all columns across patients so rows with missing
        # feature values do not drop columns from the final dataframe.
        final_df = pd.concat(all_rows, axis=0, ignore_index=True, sort=False)
        final_df = final_df.loc[:, ~final_df.columns.duplicated()].copy()
        final_df = final_df.fillna(np.nan)
    else:
        final_df = pd.DataFrame()

    return final_df, failed_patient_ids


def create_radiomics_features_csv():
    cfg = load_config("configs/config.yaml")

    icfg = cfg.get("imaging", {})


    coords_csv = icfg.get("coords_csv", "data/aim_nodule_coords.csv")
    dicom_root = icfg.get("dicom_root", "")
    csv_path = icfg.get("radiomics_csv", "data/radiomics_features.csv")

    df, failed_patient_ids = extract_radiomics_features_for_patients(
        patient_ids=patient_ids,
        coords_csv=coords_csv,
        dicom_root=dicom_root,
    )

    if failed_patient_ids:
        print("Failed patient IDs:")
        for patient_id in failed_patient_ids:
            print(patient_id)

    if csv_path:
        df.to_csv(csv_path, index=False)
        print(f"Saved radiomics dataframe to {csv_path}")
    else:
        print("No CSV path provided. DataFrame created in memory only.")

def normalize_radiomics_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize radiomics features for input to a transformer model.

    Strategy per feature column:
      - Non-negative columns (e.g. Energy, RMS, most Shape features):
        log1p transform (log(1+x)) to tame heavy right-skew/large dynamic
        range, then z-score.
      - Columns containing negative values (e.g. Skewness, GLCM_Correlation,
        ClusterShade): arcsinh transform, which behaves like log for large
        |x| but is smooth through zero and defined for negatives, then
        z-score.

    The positive/negative decision is made once per column across the whole
    dataset (not per row/case) — a feature is only "non-negative" if every
    case has a non-negative value for it.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing radiomics features (+ "Case ID" column).

    Returns
    -------
    pd.DataFrame
        Normalized DataFrame with the "Case ID" column restored as the first
        column.
    """
    case_ids = df["Case ID"]
    feature_columns = [col for col in df.columns if col != "Case ID"]
    feature_df = df[feature_columns].astype(float)

    transformed = pd.DataFrame(index=feature_df.index)

    for col in feature_columns:
        values = feature_df[col]

        if (values >= 0).all():
            # log1p: safe at 0, compresses large positive skew/dynamic range
            transformed[col] = np.log1p(values)
        else:
            # arcsinh: signed analogue of log, smooth through zero,
            # no arbitrary shift needed
            transformed[col] = np.arcsinh(values)

    # z-score after the variance-stabilizing transform
    std = transformed.std()
    zero_var_cols = std[std == 0].index.tolist()
    if zero_var_cols:
        # constant columns (e.g. a Shape feature identical across cases)
        # would divide by zero — leave them at 0 rather than NaN
        transformed[zero_var_cols] = 0.0
        std = std.replace(0, 1)

    normalized_df = (transformed - transformed.mean()) / std

    normalized_df.insert(0, "Case ID", case_ids.to_numpy())

    return normalized_df


patient_ids = [
    "R01-003",
    "R01-004",
    "R01-005",
    "R01-006",
    "R01-007",
    "R01-012",
    "R01-013",
    "R01-014",
    "R01-015",
    "R01-016",
    "R01-017",
    "R01-018",
    "R01-021",
    "R01-022",
    "R01-023",
    "R01-024",
    "R01-026",
    "R01-027",
    "R01-028",
    "R01-029",
    "R01-031",
    "R01-032",
    "R01-033",
    "R01-034",
    "R01-035",
    "R01-037",
    "R01-038",
    "R01-039",
    "R01-040",
    "R01-041",
    "R01-042",
    "R01-043",
    "R01-046",
    "R01-048",
    "R01-049",
    "R01-051",
    "R01-052",
    "R01-054",
    "R01-055",
    "R01-056",
    "R01-057",
    "R01-059",
    "R01-060",
    "R01-061",
    "R01-062",
    "R01-063",
    "R01-064",
    "R01-065",
    "R01-066",
    "R01-067",
    "R01-068",
    "R01-069",
    "R01-071",
    "R01-072",
    "R01-073",
    "R01-076",
    "R01-077",
    "R01-078",
    "R01-079",
    "R01-080",
    "R01-081",
    "R01-083",
    "R01-084",
    "R01-089",
    "R01-091",
    "R01-093",
    "R01-094",
    "R01-096",
    "R01-097",
    "R01-098",
    "R01-099",
    "R01-100",
    "R01-101",
    "R01-102",
    "R01-103",
    "R01-104",
    "R01-105",
    "R01-106",
    "R01-107",
    "R01-108",
    "R01-109",
    "R01-110",
    "R01-111",
    "R01-112",
    "R01-113",
    "R01-114",
    "R01-115",
    "R01-116",
    "R01-117",
    "R01-118",
    "R01-119",
    "R01-120",
    "R01-121",
    "R01-122",
    "R01-123",
    "R01-124",
    "R01-125",
    "R01-126",
    "R01-127",
    "R01-128",
    "R01-129",
    "R01-130",
    "R01-131",
    "R01-132",
    "R01-133",
    "R01-134",
    "R01-135",
    "R01-136",
    "R01-137",
    "R01-138",
    "R01-139",
    "R01-140",
    "R01-141",
    "R01-142",
    "R01-144",
    "R01-145",
    "R01-146"
]
# failed ones
# patient_ids = [
# "R01-027",
# "R01-028",
# "R01-046",
# "R01-057",
# "R01-062",
# "R01-071",
# "R01-116",
# ]



if __name__ == "__main__":
    # create_radiomics_features_csv()
    cfg = load_config("configs/config.yaml")

    icfg = cfg.get("imaging", {})
    csv_path = icfg.get("radiomics_csv", "data/radiomics_features_new.csv")

    raw_csv = pd.read_csv(csv_path)
    normalized_df = normalize_radiomics_dataframe(raw_csv)
    normalized_csv_path = icfg.get("normalized_radiomics_csv", "data/radiomics_features_normalized.csv")

    normalized_df.to_csv(normalized_csv_path, index=False)

    
