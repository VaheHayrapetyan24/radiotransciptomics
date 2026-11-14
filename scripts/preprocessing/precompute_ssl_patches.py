"""
128³ CT + mask patches of the NSCLC-Radiomics (LUNG1) collection for self-supervised
encoder pretraining.

    uv run python -m scripts.preprocessing.precompute_ssl_patches
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tqdm import tqdm

from scripts.preprocessing.get_nslc_radiomics_patients import get_patient_data, get_segment
from utils.imaging.dicom_io import load_dicom_series, load_mask_volume
from utils.imaging.patches import resize_volumes_into_patch

CACHE_DIR = Path("data/ssl_ct_patches_128")
PATCH_SIZE = 128


def compute_and_save_patches():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for patient in tqdm(get_patient_data(), desc="Patient [patch extraction]", leave=False,
                        dynamic_ncols=True):
        if (CACHE_DIR / f"{patient.name}.npy").exists():
            continue
        print(f"patient {patient!r}")

        volume_hu, ct_slices, _ = load_dicom_series(Path(patient.series))
        mask_file = Path(f"{patient.segmentation}/1-1.dcm")
        mask_volume, _ = load_mask_volume(get_segment, mask_file, ct_slices, patient.series)
        if mask_volume is None:
            print(f"patient missing mask volume {patient!r}")
            continue

        patch = resize_volumes_into_patch(volume_hu=volume_hu, mask_volume=mask_volume,
                                          patch_size=PATCH_SIZE)
        np.save(CACHE_DIR / patient.name, patch)


if __name__ == "__main__":
    compute_and_save_patches()
