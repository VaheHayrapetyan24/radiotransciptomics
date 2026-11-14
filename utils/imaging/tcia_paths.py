"""
Locating a patient's CT series and segmentation mask in the TCIA NSCLC Radiogenomics
download, and the AIM nodule coordinates.

DICOM folder layout (TCIA standard):
  <dicom_root>/
    NSCLC Radiogenomics/
      R01-001/
        <date-study-folder>/
          <series-uid-folder>/
            *.dcm                       ← main CT series
          3D Slicer Segmentation Result/
            1-1.dcm                     ← full-volume binary mask
          ePAD Generated DSO/
            1-1.dcm                     ← partial-volume binary mask

Patients whose CT series cannot be found by UID are listed in
utils/imaging/missing_ct_map.py.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from utils.imaging.missing_ct_map import MISSING_CT_MAP  # noqa: F401  (re-exported)

logger = logging.getLogger(__name__)

# Mask folder name patterns (case-insensitive), with the mask type each one holds
MASK_FOLDER_PATTERNS = [
    (re.compile(r"3d\s*slicer\s*segmentation\s*result", re.IGNORECASE), "3d_slicer"),
    (re.compile(r"epad\s*generated\s*dso", re.IGNORECASE), "epad_dso"),
    (re.compile(r"scout", re.IGNORECASE), "scout"),
]


def is_mask_folder(folder_name: str) -> bool:
    return any(pattern.search(folder_name) for pattern, _ in MASK_FOLDER_PATTERNS)


def build_aim_coord_map(coords_csv: str) -> dict[str, dict]:
    """
    Nodule coordinates from data/aim_nodule_coords.csv:
    {patient_id: {series_uid, sop_uid, centroid_col, centroid_row}}
    """
    coords_df = pd.read_csv(coords_csv)
    coord_map = {}
    for _, row in coords_df.iterrows():
        coord_map[row["patient_id"]] = {
            "series_uid": row["series_uid"],
            "sop_uid": row["sop_uid"],
            "centroid_col": float(row["centroid_col"]),
            "centroid_row": float(row["centroid_row"]),
        }
    logger.info(f"Loaded AIM coords for {len(coord_map)} patients from {coords_csv}")
    return coord_map


def iter_series_dirs(patient_dir: Path):
    """Every <study>/<series> folder of a patient, mask folders excluded."""
    for study_dir in sorted(patient_dir.iterdir()):
        if not study_dir.is_dir():
            continue
        for series_dir in sorted(study_dir.iterdir()):
            if series_dir.is_dir() and not is_mask_folder(series_dir.name):
                yield series_dir


def find_series_dir_for_patient(patient_dir: Path, series_uid: str) -> Path | None:
    """
    The series folder of the CT series ``series_uid``: by folder name first, then by
    reading the SeriesInstanceUID tag of one file per folder. Mask folders are skipped
    so the mask is never loaded as CT.
    """
    uid_prefix = series_uid[:30]
    for series_dir in iter_series_dirs(patient_dir):
        if series_uid in series_dir.name or series_dir.name.startswith(uid_prefix):
            return series_dir

    try:
        import pydicom
    except ImportError:
        return None
    for series_dir in iter_series_dirs(patient_dir):
        dcm_files = list(series_dir.glob("*.dcm"))
        if not dcm_files:
            continue
        try:
            header = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True)
            if str(getattr(header, "SeriesInstanceUID", "")) == series_uid:
                return series_dir
        except Exception:
            continue
    return None


def find_mask_file(patient_dir: Path, series_dir: Path) -> tuple[Path | None, str | None]:
    """
    The segmentation mask (path to 1-1.dcm, mask type) in the CT series' own study, else in
    any study of the patient; (None, None) if there is none.

    mask type: "3d_slicer" (same number of slices as the CT), "epad_dso" (covers only the
    tumour z-range) or "scout".
    """

    def mask_in_study(study_dir: Path) -> tuple[Path | None, str | None]:
        if not study_dir.is_dir():
            return None, None
        for folder in sorted(study_dir.iterdir()):
            if not folder.is_dir():
                continue
            for pattern, mask_type in MASK_FOLDER_PATTERNS:
                if pattern.search(folder.name):
                    candidate = folder / "1-1.dcm"
                    if candidate.exists():
                        return candidate, mask_type
                    break   # the folder matched a pattern; don't try the others
        return None, None

    mask_file, mask_type = mask_in_study(Path(series_dir / ".."))
    if mask_file is not None:
        return mask_file, mask_type
    for study_dir in sorted(patient_dir.iterdir()):
        mask_file, mask_type = mask_in_study(study_dir)
        if mask_file is not None:
            return mask_file, mask_type
    return None, None


def find_slice_index(slices: list, sop_uid: str) -> int | None:
    """Position of the slice with SOPInstanceUID ``sop_uid`` in ``slices``."""
    for position, dataset in enumerate(slices):
        if str(getattr(dataset, "SOPInstanceUID", "")) == sop_uid:
            return position
    return None
