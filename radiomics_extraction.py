from pathlib import Path
from typing_extensions import OrderedDict

import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor

from utils.dicom_utils import Spacing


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


if __name__ == "__main__":
    patch_path = Path("data/ct_patches/R01-003.npy")
    extract_radiomics_features_for_patch(patch_path)
