import os
import sys
from pathlib import Path, PurePath

import highdicom as hd

# project_path = os.path.abspath(os.path.join('..'))
# if project_path not in sys.path:
#     sys.path.append(project_path)
import numpy as np
import pydicom
from pydicom.sr import codes
from tqdm import tqdm

from utils.dicom_utils import (
    load_dicom_series,
    load_mask_volume,
    resize_volumes_into_patch,
)

from collections import Counter
import glob, pydicom

path = "/media/vahe/Samsung SSD980/LUNG_Dataset/manifest-1603198545583/NSCLC-Radiomics"


studies = Path(path).glob( "*/*")
# patients = Path(path).iterdir()


class Patient:
    def __init__(self, name: str, series: str, segmentation: str):
        self.name = name
        self.series = series
        self.segmentation = segmentation

    def __repr__(self):
        return f"Patient(name='{self.name}' series='{self.series}', segmentation={self.segmentation})"
    # load series


def get_patient_data() -> list[Patient]:
    patients = []

    for p in studies:
        parent = PurePath(p.resolve().parent).name # LUNG-xxx folder

        if parent == "LUNG1-128": # no segmentation, mismatching mask with pixels
            continue

        patient = Patient(parent, "", "")

        # print([i for i in sorted(p.iterdir())])
        for f in sorted(p.iterdir()): # dicom directories
            dirname = PurePath(f).name

            if patient.series == "":
                for prefix in ["0.0", "1.0", "2.0", "303.000000-NA-14682"]:
                    if dirname.startswith(prefix):
                        patient.series = f
                        break

            if "Segmentation" in dirname:
                patient.segmentation = f


        patients.append(patient)

    return patients







def get_segment(mask_file, ct_folder):
    seg = hd.seg.segread(mask_file)
    seg_numbers = seg.get_segment_numbers(segment_label = 'Neoplasm, Primary')


    source_uids = seg.get_source_image_uids()          # list of (StudyUID, SeriesUID, SOPInstanceUID)
    source_sop_uids = [uid[2] for uid in source_uids]


    pixels = seg.get_pixels_by_source_instance(
        source_sop_instance_uids=source_sop_uids,
        segment_numbers=seg_numbers,
        combine_segments=True,
        ignore_spatial_locations=True
    )
    if pixels.ndim == 4:            # (n_slices, H, W, n_segments)
        mask = pixels.any(axis=-1)
    else:                           # (n_slices, H, W), segment axis already dropped
        mask = pixels.astype(bool)

    assert mask.ndim == 3, mask.shape

    sop_to_z = {}
    for f in glob.glob(f"{ct_folder}/*.dcm"):
        d = pydicom.dcmread(f, stop_before_pixels=True)
        sop_to_z[d.SOPInstanceUID] = float(d.ImagePositionPatient[2])
    z = np.array([sop_to_z[s] for s in source_sop_uids])

    order = np.argsort(z)   
    
    print(mask[order].shape, z[order].shape)            # sort by z so mask matches your sorted CT volume
    return seg, mask[order], z[order] 

    # pfgs = seg.PerFrameFunctionalGroupsSequence
    # mask_z = []
    # frame_segment = []

    # for frame_item in pfgs:
    #     try:
    #         z = float(frame_item.PlanePositionSequence[0].ImagePositionPatient[2])
    #     except Exception:
    #         z = None
    #     mask_z.append(z)

    #     seg_num = frame_item.SegmentIdentificationSequence[0].ReferencedSegmentNumber
    #     frame_segment.append(seg_num)

    # # Indices of frames belonging to the segment(s) you want
    # keep_idx = [i for i, s in enumerate(frame_segment) if s in seg_numbers]

    # # Filter both the z positions and the raw pixel frames to just those
    # raw = seg.pixel_array          # (n_total_frames, H, W)
    # target_frames = raw[keep_idx]  # (n_frames_for_this_segment, H, W)
    # target_z = [mask_z[i] for i in keep_idx]

    # return seg, pixels, target_z

cache_dir = "data/ssl_ct_patches"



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
            mask_volume=mask_volume
        )

        np.save(f"{cache_dir}/{p.name}", patch)

        # break



if __name__ == "__main__":
    compute_and_save_patches()