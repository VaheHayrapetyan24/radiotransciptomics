from pathlib import Path

import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor


def numpy_to_sitk(arr, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    # arr shape: (D, H, W) — SimpleITK expects z,y,x order to match numpy by default
    img = sitk.GetImageFromArray(arr.astype(np.float32))
    img.SetSpacing(spacing)   # (x, y, z) spacing in mm — get this from your original DICOM/NIfTI
    img.SetOrigin(origin)
    return img





def extract_radiomics_features(patch_path: Path):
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


if __name__ == "__main__":
    patch_path = Path("data/ct_patches/R01-003.npy")
    extract_radiomics_features(patch_path)
