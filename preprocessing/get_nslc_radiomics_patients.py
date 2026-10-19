

# Extraction of patches from https://www.cancerimagingarchive.net/collection/nsclc-radiomics/


import glob
from pathlib import Path, PurePath

import highdicom as hd
import numpy as np
import pydicom

from preprocessing.models import Patient

path = "/media/vahe/Samsung SSD980/LUNG_Dataset/manifest-1603198545583/NSCLC-Radiomics"


studies = Path(path).glob( "*/*")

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