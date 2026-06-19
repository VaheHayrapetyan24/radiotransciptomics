"""
dicom_utils.py
─────────────────────────────────────────────────────────────────────────────
DICOM CT loading and nodule patch extraction for the TCIA NSCLC Radiogenomics
dataset (R01 cohort).

Coordinates are read from data/aim_nodule_coords.csv (pre-exported from the
AIM XML files), so no AIM XMLs need to be present at runtime.

DICOM folder layout (TCIA standard):
  <dicom_root>/
    NSCLC Radiogenomics/
      R01-001/
        <date-study-folder>/
          <series-uid-folder>/
            *.dcm

Pipeline per patient:
  1. Look up Series UID + centroid (col, row) from aim_nodule_coords.csv
  2. Walk R01-xxx/ sub-folders to find the matching series folder by UID
  3. Load + sort all DICOM slices → 3D HU volume
  4. Find the annotated slice index via SOP Instance UID
  5. Crop a 32³ patch around the nodule centroid
  6. Apply lung-window HU normalisation → [0, 1]
  7. Return float32 ndarray (1, 32, 32, 32)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Lung window defaults
HU_WINDOW_CENTRE = -600
HU_WINDOW_WIDTH  = 1500


# ─────────────────────────────────────────────────────────────────────────────
# HU windowing
# ─────────────────────────────────────────────────────────────────────────────

def apply_hu_window(
    volume:  np.ndarray,
    centre:  int = HU_WINDOW_CENTRE,
    width:   int = HU_WINDOW_WIDTH,
) -> np.ndarray:
    lo = centre - width // 2
    hi = centre + width // 2
    volume = np.clip(volume, lo, hi).astype(np.float32)
    return (volume - lo) / (hi - lo)   # → [0, 1]


# ─────────────────────────────────────────────────────────────────────────────
# Coordinate map — load from pre-exported CSV
# ─────────────────────────────────────────────────────────────────────────────

def build_aim_coord_map(coords_csv: str) -> Dict[str, Dict]:
    """
    Load nodule coordinates from data/aim_nodule_coords.csv.
    Returns { patient_id: {series_uid, sop_uid, centroid_col, centroid_row} }
    """
    df = pd.read_csv(coords_csv)
    coord_map = {}
    for _, row in df.iterrows():
        coord_map[row["patient_id"]] = {
            "series_uid":   row["series_uid"],
            "sop_uid":      row["sop_uid"],
            "centroid_col": float(row["centroid_col"]),
            "centroid_row": float(row["centroid_row"]),
        }
    logger.info(f"Loaded AIM coords for {len(coord_map)} patients from {coords_csv}")
    return coord_map


# ─────────────────────────────────────────────────────────────────────────────
# DICOM series finder
# ─────────────────────────────────────────────────────────────────────────────

def _find_series_dir_for_patient(
    patient_dir: Path,
    series_uid:  str,
) -> Optional[Path]:
    """
    Walk patient_dir (e.g. .../NSCLC Radiogenomics/R01-001/) to find the
    sub-folder whose name starts with or matches the series UID.
    TCIA layout:  R01-001 / <date-study> / <series-uid-prefix> / *.dcm
    """
    # Fast path: folder name starts with series UID prefix (first 30 chars)
    uid_prefix = series_uid[:30]
    for study_dir in sorted(patient_dir.iterdir()):
        if not study_dir.is_dir():
            continue
        for series_dir in sorted(study_dir.iterdir()):
            if not series_dir.is_dir():
                continue
            if series_uid in series_dir.name or series_dir.name.startswith(uid_prefix):
                return series_dir

    # Slow path: peek at first DICOM in each sub-folder and check SeriesInstanceUID
    try:
        import pydicom
    except ImportError:
        return None

    for study_dir in sorted(patient_dir.iterdir()):
        if not study_dir.is_dir():
            continue
        for series_dir in sorted(study_dir.iterdir()):
            if not series_dir.is_dir():
                continue
            dcm_files = list(series_dir.glob("*.dcm"))
            if not dcm_files:
                continue
            try:
                ds = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True)
                if str(getattr(ds, "SeriesInstanceUID", "")) == series_uid:
                    return series_dir
            except Exception:
                continue

    return None


# ─────────────────────────────────────────────────────────────────────────────
# DICOM loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_dicom_series(series_dir: Path) -> Tuple[Optional[np.ndarray], Optional[List]]:
    """
    Load all *.dcm files in series_dir, sort by z-position, stack into
    a 3D HU volume (S, H, W).  Returns (volume_hu, slices) or (None, None).
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError(
            "pydicom is required for DICOM loading.\n"
            "Install with:  pip install pydicom"
        )

    dcm_files = sorted(series_dir.glob("*.dcm"))
    if not dcm_files:
        logger.warning(f"No .dcm files in {series_dir}")
        return None, None

    slices = []
    for f in dcm_files:
        try:
            slices.append(pydicom.dcmread(str(f)))
        except Exception:
            continue

    if not slices:
        return None, None

    def _z(ds):
        try:
            return float(ds.ImagePositionPatient[2])
        except Exception:
            return 0.0

    slices.sort(key=_z)

    volume = np.stack(
        [ds.pixel_array.astype(np.float32) *
         float(getattr(ds, "RescaleSlope", 1)) +
         float(getattr(ds, "RescaleIntercept", 0))
         for ds in slices],
        axis=0,
    )   # (S, H, W) in HU
    return volume, slices


def _find_slice_index(slices: List, sop_uid: str) -> Optional[int]:
    for i, ds in enumerate(slices):
        if str(getattr(ds, "SOPInstanceUID", "")) == sop_uid:
            return i
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Patch extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_nodule_patch(
    patient_id:  str,
    dicom_root:  str,
    coord_map:   Dict,
    patch_size:  int = 32,
    hu_centre:   int = HU_WINDOW_CENTRE,
    hu_width:    int = HU_WINDOW_WIDTH,
) -> Optional[np.ndarray]:
    """
    Extract a (1, patch_size, patch_size, patch_size) CT patch around the
    nodule centroid.  Returns None if the DICOM series cannot be found.
    """
    if patient_id not in coord_map:
        logger.warning(f"No AIM coords for {patient_id}")
        return None

    info       = coord_map[patient_id]
    series_uid = info["series_uid"]
    sop_uid    = info["sop_uid"]
    col        = int(round(info["centroid_col"]))
    row        = int(round(info["centroid_row"]))

    # ── Locate patient folder ─────────────────────────────────────────────────
    # TCIA layout: <dicom_root> / NSCLC Radiogenomics / R01-001 / ...
    nsclc_root   = Path(dicom_root) / "NSCLC Radiogenomics"
    patient_dir  = nsclc_root / patient_id
    if not patient_dir.exists():
        logger.warning(f"Patient folder not found: {patient_dir}")
        return None

    # ── Find the correct series sub-folder ────────────────────────────────────
    series_dir = _find_series_dir_for_patient(patient_dir, series_uid)
    if series_dir is None:
        logger.warning(f"{patient_id}: series {series_uid[:30]}... not found in {patient_dir}")
        return None

    # ── Load volume ───────────────────────────────────────────────────────────
    volume, slices = _load_dicom_series(series_dir)
    if volume is None:
        return None
    S, H, W = volume.shape

    # ── Find annotated slice ──────────────────────────────────────────────────
    z = _find_slice_index(slices, sop_uid)
    if z is None:
        z = S // 2
        logger.warning(f"{patient_id}: SOP UID not matched, falling back to middle slice z={z}")

    # ── Crop patch ────────────────────────────────────────────────────────────
    half = patch_size // 2

    def _crop(centre, dim_size):
        lo = max(0, centre - half)
        hi = lo + patch_size
        if hi > dim_size:
            hi = dim_size
            lo = max(0, hi - patch_size)
        return lo, hi

    z_lo, z_hi = _crop(z,   S)
    r_lo, r_hi = _crop(row, H)
    c_lo, c_hi = _crop(col, W)

    patch = volume[z_lo:z_hi, r_lo:r_hi, c_lo:c_hi]

    # Pad if volume is smaller than patch_size in any dimension
    if patch.shape != (patch_size, patch_size, patch_size):
        padded = np.full((patch_size, patch_size, patch_size),
                         float(hu_centre), dtype=np.float32)
        dz, dr, dc = patch.shape
        padded[:dz, :dr, :dc] = patch
        patch = padded

    # ── HU window → [0,1] ─────────────────────────────────────────────────────
    patch = apply_hu_window(patch, centre=hu_centre, width=hu_width)

    return patch[np.newaxis].astype(np.float32)   # (1, D, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# Batch pre-extraction
# ─────────────────────────────────────────────────────────────────────────────

def precompute_patches(
    patient_ids: List[str],
    dicom_root:  str,
    coords_csv:  str,
    cache_dir:   str,
    patch_size:  int  = 32,
    overwrite:   bool = False,
) -> Dict[str, str]:
    """
    Extract patches for all patients and cache as .npy files.
    Returns { patient_id: npy_path } for successfully extracted patients.

    Call from precompute_patches.py before training.
    """
    from tqdm import tqdm

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    coord_map = build_aim_coord_map(coords_csv)
    cache_map = {}
    missing   = []

    for pid in tqdm(patient_ids, desc="Extracting CT patches"):
        out_path = cache_dir / f"{pid}.npy"

        if out_path.exists() and not overwrite:
            cache_map[pid] = str(out_path)
            continue

        patch = extract_nodule_patch(pid, dicom_root, coord_map, patch_size)
        if patch is not None:
            np.save(str(out_path), patch)
            cache_map[pid] = str(out_path)
        else:
            missing.append(pid)

    logger.info(f"Cached {len(cache_map)} patches → {cache_dir}")
    if missing:
        logger.warning(
            f"Could not extract patches for {len(missing)} patients: {missing}"
        )
    return cache_map
