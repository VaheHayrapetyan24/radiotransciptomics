from collections.abc import Iterator
from pathlib import Path
import pandas as pd

import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor
from radiomics.firstorder import RadiomicsFirstOrder
from radiomics.glcm import RadiomicsGLCM
from radiomics.glrlm import RadiomicsGLRLM
from radiomics.glszm import RadiomicsGLSZM
from radiomics.ngtdm import RadiomicsNGTDM
from radiomics.shape import RadiomicsShape
from typing_extensions import OrderedDict

from utils.dicom_utils import Spacing, build_aim_coord_map, get_volume_and_mask_full_aligned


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
    result = extractor.execute(ct_sitk, mask_sitk)

    return result


def extract_all_features(volume_hu: np.ndarray, mask: np.ndarray, spacing: Spacing) -> pd.DataFrame:
    volume_sitk = numpy_to_sitk(volume_hu, spacing)
    mask_sitk = numpy_to_sitk(mask, spacing)


    feature_dfs = []
    for feature_class in [RadiomicsFirstOrder, RadiomicsGLCM, RadiomicsGLRLM, RadiomicsGLSZM, RadiomicsNGTDM, RadiomicsShape]:
        feature_extractor = feature_class(volume_sitk, mask_sitk)
        feature_extractor.enableAllFeatures()
        names, values = zip(*feature_extractor.execute().items())

        names = np.array(names)
        values =  np.array(values, dtype=float).flatten()

        df = pd.DataFrame([values], columns=names)

        feature_dfs.append(df)

    return pd.concat(feature_dfs, axis=1)

def extract_radiomics_features_for_patients(
        patient_ids: list[str], 
        coords_csv: str,
        dicom_root: str
    ) -> pd.DataFrame:
    coord_map = build_aim_coord_map(coords_csv)

    volumes_and_masks = [get_volume_and_mask_full_aligned(patient_id, dicom_root, coord_map) for patient_id in patient_ids]

    all_rows = []
    
    for patient_id, (volume_hu, mask, spacing) in zip(patient_ids, volumes_and_masks):
        feature_dfs = []
        for feature_class, feat_df in extract_all_features(volume_hu, mask, spacing):
            feature_dfs.append(feat_df)

        # combine all feature-class dfs (each 1 row) into one wide row
        patient_row = pd.concat(feature_dfs, axis=1)
        patient_row.insert(0, "Case ID", patient_id)
        all_rows.append(patient_row)

    # stack all patients into one final dataframe
    final_df = pd.concat(all_rows, axis=0, ignore_index=True)

    return final_df


if __name__ == "__main__":
    patch_path = Path("data/ct_patches/R01-003.npy")
    extract_radiomics_features_for_patch(patch_path)
