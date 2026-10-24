"""
dicom_utils.py
─────────────────────────────────────────────────────────────────────────────
DICOM CT loading, segmentation mask loading, and tumor-bounding-box patch
extraction for the TCIA NSCLC Radiogenomics dataset (R01 cohort).

Patch strategy (NEW):
  - Find the segmentation mask for the patient (either "3D Slicer
    Segmentation Result" or "ePAD Generated DSO" folder containing 1-1.dcm)
  - Align mask slices to CT slices via ImagePositionPatient z-coordinates
  - Compute tight bounding box of the tumor in 3D (from the mask)
  - Extract that bounding box region from both the CT and the aligned mask
  - Resize both to (patch_size, patch_size, patch_size)
  - Save as shape (2, patch_size, patch_size, patch_size):
      channel 0 = HU-windowed CT [0, 1]
      channel 1 = binary mask    {0, 1}
  - If no mask is found: channel 0 = zeros (all-air patch), channel 1 = ones
    (white fallback indicating "no mask available")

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
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from highdicom.seg import Segmentation
import numpy as np
import pandas as pd
from pydicom import FileDataset
from scipy.ndimage import zoom
from collections.abc import Callable
try:
    from data.missing_ct_map import MISSING_CT_MAP
except ImportError:
    MISSING_CT_MAP = {}

logger = logging.getLogger(__name__)

# Lung window defaults
HU_WINDOW_CENTRE = -600
HU_WINDOW_WIDTH  = 1500

# Mask folder name patterns (case-insensitive)
_MASK_FOLDER_PATTERNS = [
    re.compile(r"3d\s*slicer\s*segmentation\s*result", re.IGNORECASE),
    re.compile(r"epad\s*generated\s*dso",              re.IGNORECASE),
    re.compile(r"scout",                               re.IGNORECASE),
]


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
# AIM coordinate map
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
# DICOM series finder (main CT)
# ─────────────────────────────────────────────────────────────────────────────

def _find_series_dir_for_patient(
    patient_dir: Path,
    series_uid:  str,
    uid_prefix: Optional[str] = None,
) -> Optional[Path]:
    """
    Walk patient_dir to find the sub-folder matching the CT series UID.
    Skips known mask folders so we never accidentally load the mask as CT.
    """
    uid_prefix = uid_prefix or series_uid[:30]

    for study_dir in sorted(patient_dir.iterdir()):
        if not study_dir.is_dir():
            continue
        for series_dir in sorted(study_dir.iterdir()):
            if not series_dir.is_dir():
                continue
            # Skip mask folders
            if any(p.search(series_dir.name) for p in _MASK_FOLDER_PATTERNS):
                continue
            if series_uid in series_dir.name or series_dir.name.startswith(uid_prefix):
                return series_dir

    # Slow path: peek at SeriesInstanceUID tag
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
            if any(p.search(series_dir.name) for p in _MASK_FOLDER_PATTERNS):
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
# Mask folder finder
# ─────────────────────────────────────────────────────────────────────────────

def _find_mask_file(patient_dir: Path, series_dir: Path) -> Tuple[Optional[Path], Optional[str]]:
    """
    First try to find the mask folder in the same study as the CT series.

    Then search patient_dir recursively for a segmentation mask folder.
    Returns (path_to_1-1.dcm, mask_type) or (None, None).

    mask_type is one of:
        "3d_slicer"  — same number of slices as the CT
        "epad_dso"   — covers only the tumor z-range
    """

    def _check_study_dir(study_dir: Path) -> Tuple[Optional[Path], Optional[str]]:
        if not study_dir.is_dir():
            return None, None
        for sub in sorted(study_dir.iterdir()):
            if not sub.is_dir():
                continue
            name = sub.name
            if _MASK_FOLDER_PATTERNS[0].search(name):
                candidate = sub / "1-1.dcm"
                if candidate.exists():
                    return candidate, "3d_slicer"
            elif _MASK_FOLDER_PATTERNS[1].search(name):
                candidate = sub / "1-1.dcm"
                if candidate.exists():
                    return candidate, "epad_dso"
            elif _MASK_FOLDER_PATTERNS[2].search(name):
                candidate = sub / "1-1.dcm"
                if candidate.exists():
                    return candidate, "scout"
        return None, None

    series_root = Path(series_dir / "..")
    mask_file, mask_type = _check_study_dir(series_root)
    if mask_file is not None:
        return mask_file, mask_type

    for study_dir in sorted(patient_dir.iterdir()):
        mask_file, mask_type = _check_study_dir(study_dir)
        if mask_file is not None:
            return mask_file, mask_type

    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# DICOM loaders
# ─────────────────────────────────────────────────────────────────────────────

class Spacing:
    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z

    def __repr__(self):
        return f"Spacing(x={self.x:.3f}, y={self.y:.3f}, z={self.z:.3f})"

def load_dicom_series(
    series_dir: Path,
) -> tuple[np.ndarray | None, list | None, Spacing | None]:
    """
    Load all *.dcm in series_dir, sort by z-position, stack into (S, H, W) HU.
    Returns (volume_hu, sorted_slices, spacing) or (None, None, None).
    """
    import pydicom

    dcm_files = sorted(series_dir.glob("*.dcm"))
    if not dcm_files:
        logger.warning(f"No .dcm files in {series_dir}")
        return None, None, None

    slices = []
    for f in dcm_files:
        try:
            slices.append(pydicom.dcmread(str(f)))
        except Exception:
            continue

    if not slices:
        return None, None, None

    spacing = Spacing(1.0, 1.0, 1.0)

    def _z(ds):
        try:
            return float(ds.ImagePositionPatient[2])
        except Exception:
            return 0.0

    slices.sort(key=_z)
    if len(slices) >= 2:
        z_positions = [_z(s) for s in slices]
        diffs = [abs(z_positions[i+1] - z_positions[i]) for i in range(len(z_positions) - 1)]
        dz = float(np.median(diffs)) if diffs else float(getattr(slices[0], "SliceThickness", 1.0))
        if dz <= 0:
            dz = float(getattr(slices[0], "SliceThickness", 1.0))
            
        spacing.z = dz
        pixelSpacing = getattr(slices[0], "PixelSpacing", [1.0, 1.0])
        spacing.x = float(pixelSpacing[1])
        spacing.y = float(pixelSpacing[0])

    volume = np.stack(
        [ds.pixel_array.astype(np.float32) *
         float(getattr(ds, "RescaleSlope", 1)) +
         float(getattr(ds, "RescaleIntercept", 0))
         for ds in slices],
        axis=0,
    )   # (S, H, W) in HU
    return volume, slices, spacing


def read_mask_file(mask_file: Path, _: str) -> tuple[FileDataset | None, np.ndarray | None, list[float] | None]:
    import pydicom


    try:
        ds = pydicom.dcmread(str(mask_file))
    except Exception as e:
        logger.warning(f"Cannot read mask file {mask_file}: {e}")
        return None, None, None

    try:
        pixel_array = ds.pixel_array
    except Exception as e:
            logger.warning(f"Cannot read pixel data from {mask_file}: {e}")
            return None, None, None

    if pixel_array.ndim == 2:
        pixel_array = pixel_array[np.newaxis]   # single-frame fallback 

    n_frames, _, _ = pixel_array.shape


    mask_z = []
    try:
        pfgs = ds.PerFrameFunctionalGroupsSequence
        # print(f"len pfgs {len(pfgs)}")
        for frame_item in pfgs:
            try:
                z = float(frame_item.PlanePositionSequence[0].ImagePositionPatient[2])
                mask_z.append(z)
            except Exception:
                mask_z.append(None)
    except AttributeError:
        # Fall back to ImagePositionPatient on the root dataset
        try:
            z0 = float(ds.ImagePositionPatient[2])
            # Assume contiguous slices; spacing from PixelMeasuresSequence or SliceThickness
            try:
                spacing = float(ds.SliceThickness)
            except Exception:
                spacing = 1.0
            mask_z = [z0 + i * spacing for i in range(n_frames)]
        except Exception:
            logger.warning(f"Cannot determine z-positions for mask {mask_file}")
            return None, None, None


    return ds, pixel_array, mask_z


def load_mask_volume(
    ds_load: Callable[[str | Path, str], tuple[Segmentation, np.ndarray, np.ndarray]],
    mask_file: Path,
    ct_slices:  list,
    ct_folder: str = "",
) -> tuple[np.ndarray | None, int | None]:
    """
    Load the segmentation mask from a single multi-frame DICOM (1-1.dcm).
    Aligns mask frames to the CT volume by matching z-coordinates (mm).

    Returns a binary uint8 array of shape (S_ct, H, W) aligned to the CT,
    where S_ct = number of CT slices.  Missing frames are left as 0.
    """
    ds, raw, mask_z = ds_load(mask_file, ct_folder)

    if ds is None:
        return None, None


    _, mH, mW = raw.shape

    # print(f"mask z {mask_z}")
    # print(len(ct_slices))
    # CT z-positions
    ct_z = []
    for slice_ds in ct_slices:
        try:
            ct_z.append(float(slice_ds.ImagePositionPatient[2]))
        except Exception:
            ct_z.append(None)

    S_ct = len(ct_slices)
    aligned = np.zeros((S_ct, mH, mW), dtype=np.uint8)

    n_matched = 0
    for fi, mz in enumerate(mask_z):
        if mz is None:
            continue
        # Find closest CT slice by z distance
        best_idx, best_dist = None, float("inf")
        for ci, cz in enumerate(ct_z):
            if cz is None:
                continue
            d = abs(mz - cz)
            if d < best_dist:
                best_dist = d
                best_idx = ci
        # Accept match only if within 2 mm (one slice thickness tolerance)
        if best_idx is not None and best_dist <= 2.0:
            aligned[best_idx] = (raw[fi] > 0).astype(np.uint8)
            n_matched += 1

    return aligned, n_matched


def _find_slice_index(slices: List, sop_uid: str) -> Optional[int]:
    for i, ds in enumerate(slices):
        if str(getattr(ds, "SOPInstanceUID", "")) == sop_uid:
            return i
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Bounding box helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_tumor_bbox(
    mask_volume: np.ndarray,
    margin_voxels: int = 4,
) -> Tuple[Tuple[int,int], Tuple[int,int], Tuple[int,int]]:
    """
    Compute tight 3D bounding box of nonzero voxels in mask_volume,
    expanded by margin_voxels on each side, clamped to volume bounds.
    Returns ((z0,z1), (r0,r1), (c0,c1)).
    """
    S, H, W = mask_volume.shape
    nz = np.nonzero(mask_volume)
    if len(nz[0]) == 0:
        # No tumor voxels found — return full volume
        return (0, S), (0, H), (0, W)

    z0, z1 = int(nz[0].min()), int(nz[0].max()) + 1
    r0, r1 = int(nz[1].min()), int(nz[1].max()) + 1
    c0, c1 = int(nz[2].min()), int(nz[2].max()) + 1

    mx = max(z1 - z0, r1 - r0, c1 - c0)
    zdiff = int((mx - z1 + z0) / 2)
    rdiff = int((mx - r1 + r0) / 2)
    cdiff = int((mx - c1 + c0) / 2)


    z0 = max(0, z0 - zdiff - margin_voxels)
    z1 = min(S, z1 + zdiff + margin_voxels)
    r0 = max(0, r0 - rdiff - margin_voxels)
    r1 = min(H, r1 + rdiff + margin_voxels)
    c0 = max(0, c0 - cdiff - margin_voxels)
    c1 = min(W, c1 + cdiff + margin_voxels)

    return (z0, z1), (r0, r1), (c0, c1)


def _resize_volume(vol: np.ndarray, target: int, order: int = 1) -> np.ndarray:
    """Resize a 3D volume to (target, target, target) using scipy zoom."""
    dz, dr, dc = vol.shape
    factors = (target / dz, target / dr, target / dc)
    return zoom(vol.astype(np.float32), factors, order=order)


def get_volume_and_mask_full_aligned(
    patient_id:  str,
    dicom_root:  str,
    coord_map:   dict,
) -> tuple[np.ndarray | None, np.ndarray | None, Spacing | None]:
    """
        Load the full CT volume and aligned mask for a patient.
        Returns (volume_hu, mask_volume) or (None, None) if the CT series cannot be loaded.
        mask_volume is aligned to the CT volume
    """
    pid = patient_id
    print(f"\n{'─'*60}")
    print(f"  Patient: {pid}")

    # ── AIM coords ────────────────────────────────────────────────────────────
    if pid in coord_map:
        info       = coord_map[pid]
        series_uid = info["series_uid"]
    else:
        series_uid = None
        print(f"  [WARN] No AIM coords found for {pid} — using first CT series")

    # ── Patient folder ────────────────────────────────────────────────────────
    nsclc_root  = Path(dicom_root) / "NSCLC Radiogenomics"
    patient_dir = nsclc_root / pid
    if not patient_dir.exists():
        print(f"  [MISSING] Patient folder not found: {patient_dir}")
        return None, None, None

    print(f"{pid in MISSING_CT_MAP}")
    # ── Find CT series ────────────────────────────────────────────────────────

    override_dir = None
    if pid in MISSING_CT_MAP:
        override_dir = Path(MISSING_CT_MAP[pid])

    if override_dir and override_dir.exists() and override_dir.is_dir():
        # override_dir = patient_dir / MISSING_CT_MAP[pid]
        # if override_dir.exists() and override_dir.is_dir():
        series_dir = override_dir
        print(f"  CT series  : {series_dir.name}  (override from missing_ct_map)")
    elif series_uid is None:
        print(f"  [WARN] missing_ct_map override path not found: {override_dir}")
        return None, None, None
    else:
        series_dir = _find_series_dir_for_patient(patient_dir, series_uid)

    if series_dir is None:
        print(f"  [MISSING] CT series {series_uid[:25]}... not found in {patient_dir}")
        return None, None, None
    print(f"  CT series  : {series_dir.name}")

    # ── Load CT volume ────────────────────────────────────────────────────────
    volume_hu, ct_slices, spacing = load_dicom_series(series_dir)
    if volume_hu is None:
        print("  [MISSING] Could not load CT DICOM series")
        return None, None, None

    S, H, W = volume_hu.shape
    print(f"  CT volume  : {S} slices × {H}×{W} px")

    # ── Find mask ─────────────────────────────────────────────────────────────
    mask_file, mask_type = _find_mask_file(patient_dir, series_dir)

    if mask_file is None:
        print("  [NO MASK] No segmentation folder found — using zeros CT + ones mask")
        return volume_hu, ct_slices, spacing

    print(f"  Mask type  : {mask_type}  ({mask_file})")
    result = load_mask_volume(read_mask_file, mask_file, ct_slices)

    if result is None:
        print("  [NO MASK] Could not load mask volume — using zeros CT + ones mask")
        return volume_hu, ct_slices, spacing

    mask_volume, n_matched = result
    n_tumor_voxels = int(mask_volume.sum())
    print(f"  Mask frames matched to CT: {n_matched}")
    print(f"  Tumor voxels in mask      : {n_tumor_voxels}")

    if n_tumor_voxels == 0:
        print("  [WARN] Mask is all zeros — no tumor voxels found after alignment")
        print("  Falling back to zeros CT + ones mask")
        return volume_hu, ct_slices, spacing

    return volume_hu, mask_volume, spacing


# ─────────────────────────────────────────────────────────────────────────────
# Main extraction function
# ─────────────────────────────────────────────────────────────────────────────

def extract_tumor_patch(
    pid:  str,
    dicom_root:  str,
    coord_map:   dict,
    patch_size:  int = 64,
    hu_centre:   int = HU_WINDOW_CENTRE,
    hu_width:    int = HU_WINDOW_WIDTH,
    margin:      int = 4,
) -> np.ndarray | None:
    """
    Extract a 2-channel (CT, mask) tumor patch for one patient.

    Returns float32 ndarray of shape (2, patch_size, patch_size, patch_size):
      channel 0: HU-windowed CT crop, resized to patch_size³, range [0,1]
      channel 1: binary mask crop, resized to patch_size³, values {0,1}

    If no mask is found:
      channel 0: zeros (all-air HU after windowing)
      channel 1: ones  (white fallback = "no mask")

    Returns None only if the CT series cannot be loaded at all.
    """

    volume_hu, mask_volume, _ = get_volume_and_mask_full_aligned(pid, dicom_root, coord_map)

    if volume_hu is None:
        print("  [MISSING] Could not load CT DICOM series")
        return None

    if mask_volume is None:
        print("  [NO MASK] Could not load mask volume — using zeros CT + ones mask")
        fallback = np.zeros((2, patch_size, patch_size, patch_size), dtype=np.float32)
        fallback[1] = 1.0
        return fallback

    return resize_volumes_into_patch(
        volume_hu=volume_hu,
        mask_volume=mask_volume,
        patch_size=patch_size,
        hu_centre=hu_centre,
        hu_width=hu_width,
        margin=margin
    )

def resize_volumes_into_patch(
    volume_hu: np.ndarray,
    mask_volume: np.ndarray,
    patch_size:  int = 64,
    hu_centre:   int = HU_WINDOW_CENTRE,
    hu_width:    int = HU_WINDOW_WIDTH,
    margin:      int = 4,
) -> np.ndarray:
    (z0, z1), (r0, r1), (c0, c1) = _get_tumor_bbox(mask_volume, margin_voxels=margin)
    
    bbox_dz = z1 - z0
    bbox_dr = r1 - r0
    bbox_dc = c1 - c0

    print(f"  Tumor bbox (with margin={margin}px):")
    print(f"    z : [{z0}, {z1})  →  {bbox_dz} slices")
    print(f"    row: [{r0}, {r1})  →  {bbox_dr} px")
    print(f"    col: [{c0}, {c1})  →  {bbox_dc} px")
    print(f"  Bounding box volume: {bbox_dz}×{bbox_dr}×{bbox_dc} voxels")

    # ── Extract crops ─────────────────────────────────────────────────────────
    ct_crop   = volume_hu[z0:z1, r0:r1, c0:c1]          # HU values
    mask_crop = mask_volume[z0:z1, r0:r1, c0:c1]        # binary {0,1}

    # ── Resize to patch_size³ ─────────────────────────────────────────────────
    print(f"  Resizing {ct_crop.shape} → ({patch_size}, {patch_size}, {patch_size})")
    ct_resized   = _resize_volume(ct_crop,   target=patch_size, order=1)  # linear
    mask_resized = _resize_volume(mask_crop, target=patch_size, order=0)  # nearest-neighbour

    # ── HU window → [0,1] ────────────────────────────────────────────────────
    ct_normed = apply_hu_window(ct_resized, centre=hu_centre, width=hu_width)

    # Binarise mask (zoom with order=0 can produce small float artefacts)
    mask_bin = (mask_resized > 0.5).astype(np.float32)

    print(f"  CT  range after windowing: [{ct_normed.min():.3f}, {ct_normed.max():.3f}]")
    print(f"  Mask voxels after resize : {int(mask_bin.sum())} / {patch_size**3}")

    # Stack channels: (2, D, H, W)
    patch = np.stack([ct_normed, mask_bin], axis=0).astype(np.float32)
    print(f"  Saved patch shape: {patch.shape}  (ch0=CT, ch1=mask)")

    return patch


# ─────────────────────────────────────────────────────────────────────────────
# Batch pre-extraction
# ─────────────────────────────────────────────────────────────────────────────

def precompute_patches(
    patient_ids: list[str],
    dicom_root:  str,
    coords_csv:  str,
    cache_dir:   str,
    patch_size:  int  = 64,
    overwrite:   bool = False,
    margin:      int  = 4,
) -> dict[str, str]:
    """
    Extract 2-channel (CT, mask) patches for all patients and cache as .npy.
    Returns { patient_id: npy_path } for successfully extracted patients.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    coord_map = build_aim_coord_map(coords_csv)
    cache_map = {}
    missing   = []

    total = len(patient_ids)
    for i, pid in enumerate(patient_ids, 1):
        out_path = cache_dir / f"{pid}.npy"

        if out_path.exists() and not overwrite:
            print(f"[{i:3d}/{total}] {pid}: already cached — skipping")
            cache_map[pid] = str(out_path)
            continue

        print(f"\n[{i:3d}/{total}] Processing {pid} ...")
        patch = extract_tumor_patch(
            pid, dicom_root, coord_map,
            patch_size=patch_size,
            margin=margin,
        )

        if patch is not None:
            np.save(str(out_path), patch)
            cache_map[pid] = str(out_path)
            print(f"  ✓ Saved → {out_path}")
        else:
            missing.append(pid)
            print(f"  ✗ FAILED — no patch saved for {pid}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(f"  Total patients   : {total}")
    print(f"  Patches saved    : {len(cache_map)}")
    print(f"  Failed (no CT)   : {len(missing)}")
    if missing:
        print("\n  [MISSING PATIENTS — no CT series found]")
        for m in missing:
            print(f"    - {m}")
    print(f"{'='*60}\n")

    return cache_map
