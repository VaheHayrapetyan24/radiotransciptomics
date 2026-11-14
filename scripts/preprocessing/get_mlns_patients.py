"""
Patients of the Mediastinal Lymph Node Segmentation collection
(https://www.cancerimagingarchive.net/collection/mediastinal-lymph-node-seg/).

    uv run python -m scripts.preprocessing.get_mlns_patients   # lists them
"""

from __future__ import annotations

from pathlib import Path, PurePath

from scripts.preprocessing.patient import Patient

MLNS_DIR = "/media/vahe/Samsung SSD980/imaging_project/unlabeled_cts/manifest-1724359862867"


def get_mlns_patients() -> list[Patient]:
    """One Patient per study: the first "-NA-" folder is the CT series, the last other
    folder the segmentation."""
    patients = []
    for study_dir in Path(MLNS_DIR).glob("*/*/*"):
        print(study_dir)
        study_name = PurePath(study_dir.resolve().parent).name   # mm-dd-yyyy-NA-NA-xxxx folder
        patient = Patient(study_name, "", "")
        for series_dir in sorted(study_dir.iterdir()):
            if patient.series == "" and "-NA-" in PurePath(series_dir).name:
                patient.series = series_dir
            else:
                patient.segmentation = series_dir
        patients.append(patient)
    return patients


if __name__ == "__main__":
    print("\n".join(f"{patient}" for patient in get_mlns_patients()))
