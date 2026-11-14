"""
Patients and tumour segmentations of the NSCLC-Radiomics (LUNG1) collection
(https://www.cancerimagingarchive.net/collection/nsclc-radiomics/), used for
self-supervised encoder pretraining (scripts/preprocessing/precompute_ssl_patches.py).
"""

from __future__ import annotations

import glob
from pathlib import Path, PurePath

import highdicom as hd
import numpy as np
import pydicom

from scripts.preprocessing.patient import Patient

LUNG1_DIR = "/media/vahe/Samsung SSD980/LUNG_Dataset/manifest-1603198545583/NSCLC-Radiomics"
EXCLUDED_PATIENTS = {"LUNG1-128"}   # no segmentation; mask does not match the pixels
CT_SERIES_PREFIXES = ["0.0", "1.0", "2.0", "303.000000-NA-14682"]


def get_patient_data() -> list[Patient]:
    """One Patient per study folder: the first CT series folder and the segmentation folder."""
    patients = []
    for study_dir in Path(LUNG1_DIR).glob("*/*"):
        patient_name = PurePath(study_dir.resolve().parent).name   # LUNG1-xxx folder
        if patient_name in EXCLUDED_PATIENTS:
            continue

        patient = Patient(patient_name, "", "")
        for series_dir in sorted(study_dir.iterdir()):
            folder_name = PurePath(series_dir).name
            if patient.series == "" and folder_name.startswith(tuple(CT_SERIES_PREFIXES)):
                patient.series = series_dir
            if "Segmentation" in folder_name:
                patient.segmentation = series_dir
        patients.append(patient)
    return patients


def get_segment(mask_file, ct_folder):
    """
    Mask reader for utils.imaging.dicom_io.load_mask_volume: the 'Neoplasm, Primary'
    segment of a DICOM-SEG file, as (dataset, frames sorted by z, z-positions).
    """
    segmentation = hd.seg.segread(mask_file)
    segment_numbers = segmentation.get_segment_numbers(segment_label="Neoplasm, Primary")

    # list of (StudyUID, SeriesUID, SOPInstanceUID)
    source_sop_uids = [uids[2] for uids in segmentation.get_source_image_uids()]
    pixels = segmentation.get_pixels_by_source_instance(
        source_sop_instance_uids=source_sop_uids,
        segment_numbers=segment_numbers,
        combine_segments=True,
        ignore_spatial_locations=True,
    )
    if pixels.ndim == 4:            # (n_slices, H, W, n_segments)
        mask = pixels.any(axis=-1)
    else:                           # (n_slices, H, W), segment axis already dropped
        mask = pixels.astype(bool)
    assert mask.ndim == 3, mask.shape

    sop_to_z = {}
    for dcm_file in glob.glob(f"{ct_folder}/*.dcm"):
        header = pydicom.dcmread(dcm_file, stop_before_pixels=True)
        sop_to_z[header.SOPInstanceUID] = float(header.ImagePositionPatient[2])
    frame_z = np.array([sop_to_z[sop_uid] for sop_uid in source_sop_uids])

    z_order = np.argsort(frame_z)   # sort by z so the mask matches the sorted CT volume
    print(mask[z_order].shape, frame_z[z_order].shape)
    return segmentation, mask[z_order], frame_z[z_order]
