import glob
from pathlib import Path, PurePath

import highdicom as hd
import numpy as np
import pydicom
from tqdm import tqdm

from preprocessing.get_nslc_radiomics_patients import get_patient_data, get_segment
from utils.dicom_utils import (
    load_dicom_series,
    load_mask_volume,
    resize_volumes_into_patch,
)




cache_dir = "data/ssl_ct_patches_128"



def compute_and_save_patches():
    patients = get_patient_data()

    progress_bar = tqdm(
        patients,
        desc="Patient [patch extraction]",
        leave=False,
        dynamic_ncols=True,
    )

    for p in progress_bar:

        # print(Path(f"{cache_dir}/{p.name}"))
        if Path(f"{cache_dir}/{p.name}.npy").exists():
            continue

        print(f"patient {p!r}")

        volume_hu, ct_slices, spacing = load_dicom_series(Path(p.series))

        mask_file = Path(f"{p.segmentation}/1-1.dcm")
        mask_volume, _ = load_mask_volume(get_segment, mask_file, ct_slices, p.series)

        if mask_volume is None:
            print(f"patient missing mask volume {p!r}")
            continue


        patch = resize_volumes_into_patch(
            volume_hu=volume_hu,
            mask_volume=mask_volume,
            patch_size=128
        )

        np.save(f"{cache_dir}/{p.name}", patch)

        # break



if __name__ == "__main__":
    compute_and_save_patches()