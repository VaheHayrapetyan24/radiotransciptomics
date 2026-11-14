"""
Tumour patches for the CT encoder (TCIA NSCLC Radiogenomics, R01 cohort).

  - Find the patient's CT series and segmentation mask (utils/imaging/tcia_paths.py)
  - Align the mask frames to the CT slices by z-coordinate (utils/imaging/dicom_io.py)
  - Take the tumour's bounding box from the mask, made cubic and widened by a margin
  - Crop CT and mask to it and resize both to patch_size³
  - Save as (2, patch_size, patch_size, patch_size):
      channel 0 = HU-windowed CT in [0, 1]
      channel 1 = binary mask {0, 1}
  - Without a usable mask: channel 0 = zeros, channel 1 = ones ("no mask" fallback)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

from utils.imaging.dicom_io import Spacing, load_dicom_series, load_mask_volume, read_mask_file
from utils.imaging.tcia_paths import (MISSING_CT_MAP, build_aim_coord_map, find_mask_file,
                                      find_series_dir_for_patient)

logger = logging.getLogger(__name__)

# Lung window defaults (imaging.hu_window_centre / hu_window_width in the config)
HU_WINDOW_CENTRE = -600
HU_WINDOW_WIDTH = 1500


def apply_hu_window(volume: np.ndarray, centre: int = HU_WINDOW_CENTRE,
                    width: int = HU_WINDOW_WIDTH) -> np.ndarray:
    """Clip HU to the window and scale it to [0, 1]."""
    low = centre - width // 2
    high = centre + width // 2
    volume = np.clip(volume, low, high).astype(np.float32)
    return (volume - low) / (high - low)


def tumor_bbox(mask_volume: np.ndarray, margin_voxels: int = 4
               ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """
    Bounding box of the nonzero voxels of ``mask_volume``, padded to a cube on its
    shorter sides, widened by ``margin_voxels`` and clamped to the volume.
    Returns ((z0, z1), (row0, row1), (col0, col1)); the whole volume if the mask is empty.
    """
    n_slices, n_rows, n_cols = mask_volume.shape
    tumor_voxel_idx = np.nonzero(mask_volume)
    if len(tumor_voxel_idx[0]) == 0:
        return (0, n_slices), (0, n_rows), (0, n_cols)

    z0, z1 = int(tumor_voxel_idx[0].min()), int(tumor_voxel_idx[0].max()) + 1
    row0, row1 = int(tumor_voxel_idx[1].min()), int(tumor_voxel_idx[1].max()) + 1
    col0, col1 = int(tumor_voxel_idx[2].min()), int(tumor_voxel_idx[2].max()) + 1

    max_extent = max(z1 - z0, row1 - row0, col1 - col0)
    z_pad = int((max_extent - z1 + z0) / 2)
    row_pad = int((max_extent - row1 + row0) / 2)
    col_pad = int((max_extent - col1 + col0) / 2)

    z0 = max(0, z0 - z_pad - margin_voxels)
    z1 = min(n_slices, z1 + z_pad + margin_voxels)
    row0 = max(0, row0 - row_pad - margin_voxels)
    row1 = min(n_rows, row1 + row_pad + margin_voxels)
    col0 = max(0, col0 - col_pad - margin_voxels)
    col1 = min(n_cols, col1 + col_pad + margin_voxels)
    return (z0, z1), (row0, row1), (col0, col1)


def resize_volume(volume: np.ndarray, target: int, order: int = 1) -> np.ndarray:
    """Resize a 3D volume to (target, target, target) with scipy zoom."""
    depth, rows, cols = volume.shape
    return zoom(volume.astype(np.float32), (target / depth, target / rows, target / cols), order=order)


def get_volume_and_mask_full_aligned(
    patient_id:  str,
    dicom_root:  str,
    coord_map:   dict,
) -> tuple[np.ndarray | None, np.ndarray | None, Spacing | None]:
    """
    Load the full CT volume and the mask aligned to it for a patient.
    Returns (volume_hu, mask_volume, spacing), or (None, None, None) if the CT series
    cannot be loaded.

    NOTE (known bug, kept as is): when there is no usable mask, the second element is
    the list of CT slices, not None.
    """
    print(f"\n{'─' * 60}")
    print(f"  Patient: {patient_id}")

    if patient_id in coord_map:
        series_uid = coord_map[patient_id]["series_uid"]
    else:
        series_uid = None
        print(f"  [WARN] No AIM coords found for {patient_id} — using first CT series")

    patient_dir = Path(dicom_root) / "NSCLC Radiogenomics" / patient_id
    if not patient_dir.exists():
        print(f"  [MISSING] Patient folder not found: {patient_dir}")
        return None, None, None

    print(f"{patient_id in MISSING_CT_MAP}")
    override_dir = Path(MISSING_CT_MAP[patient_id]) if patient_id in MISSING_CT_MAP else None
    if override_dir and override_dir.exists() and override_dir.is_dir():
        series_dir = override_dir
        print(f"  CT series  : {series_dir.name}  (override from missing_ct_map)")
    elif series_uid is None:
        print(f"  [WARN] missing_ct_map override path not found: {override_dir}")
        return None, None, None
    else:
        series_dir = find_series_dir_for_patient(patient_dir, series_uid)

    if series_dir is None:
        print(f"  [MISSING] CT series {series_uid[:25]}... not found in {patient_dir}")
        return None, None, None
    print(f"  CT series  : {series_dir.name}")

    # ── Load CT volume ────────────────────────────────────────────────────────
    volume_hu, ct_slices, spacing = load_dicom_series(series_dir)
    if volume_hu is None:
        print("  [MISSING] Could not load CT DICOM series")
        return None, None, None

    n_slices, n_rows, n_cols = volume_hu.shape
    print(f"  CT volume  : {n_slices} slices × {n_rows}×{n_cols} px")

    mask_file, mask_type = find_mask_file(patient_dir, series_dir)
    if mask_file is None:
        print("  [NO MASK] No segmentation folder found — using zeros CT + ones mask")
        return volume_hu, ct_slices, spacing

    print(f"  Mask type  : {mask_type}  ({mask_file})")
    mask_result = load_mask_volume(read_mask_file, mask_file, ct_slices)
    if mask_result is None:   # never true: load_mask_volume returns (None, None) (known bug)
        print("  [NO MASK] Could not load mask volume — using zeros CT + ones mask")
        return volume_hu, ct_slices, spacing

    mask_volume, n_matched = mask_result
    n_tumor_voxels = int(mask_volume.sum())
    print(f"  Mask frames matched to CT: {n_matched}")
    print(f"  Tumor voxels in mask      : {n_tumor_voxels}")

    if n_tumor_voxels == 0:
        print("  [WARN] Mask is all zeros — no tumor voxels found after alignment")
        print("  Falling back to zeros CT + ones mask")
        return volume_hu, ct_slices, spacing

    return volume_hu, mask_volume, spacing


def extract_tumor_patch(
    patient_id: str,
    dicom_root: str,
    coord_map: dict,
    patch_size: int = 64,
    hu_centre: int = HU_WINDOW_CENTRE,
    hu_width: int = HU_WINDOW_WIDTH,
    margin: int = 4,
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

    volume_hu, mask_volume, _ = get_volume_and_mask_full_aligned(patient_id, dicom_root, coord_map)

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
    patch_size: int = 64,
    hu_centre: int = HU_WINDOW_CENTRE,
    hu_width: int = HU_WINDOW_WIDTH,
    margin: int = 4,
) -> np.ndarray:
    """Crop CT and mask to the tumour's bounding box, resize to patch_size³ and stack
    them as (2, P, P, P) = (HU-windowed CT, binary mask)."""
    (z0, z1), (row0, row1), (col0, col1) = tumor_bbox(mask_volume, margin_voxels=margin)

    print(f"  Tumor bbox (with margin={margin}px):")
    print(f"    z : [{z0}, {z1})  →  {z1 - z0} slices")
    print(f"    row: [{row0}, {row1})  →  {row1 - row0} px")
    print(f"    col: [{col0}, {col1})  →  {col1 - col0} px")
    print(f"  Bounding box volume: {z1 - z0}×{row1 - row0}×{col1 - col0} voxels")

    ct_crop = volume_hu[z0:z1, row0:row1, col0:col1]          # HU values
    mask_crop = mask_volume[z0:z1, row0:row1, col0:col1]      # binary {0,1}

    print(f"  Resizing {ct_crop.shape} → ({patch_size}, {patch_size}, {patch_size})")
    ct_resized = resize_volume(ct_crop, target=patch_size, order=1)        # linear
    mask_resized = resize_volume(mask_crop, target=patch_size, order=0)    # nearest-neighbour

    ct_normed = apply_hu_window(ct_resized, centre=hu_centre, width=hu_width)

    # Binarise mask (zoom with order=0 can produce small float artefacts)
    mask_bin = (mask_resized > 0.5).astype(np.float32)

    print(f"  CT  range after windowing: [{ct_normed.min():.3f}, {ct_normed.max():.3f}]")
    print(f"  Mask voxels after resize : {int(mask_bin.sum())} / {patch_size**3}")

    # Stack channels: (2, D, H, W)
    patch = np.stack([ct_normed, mask_bin], axis=0).astype(np.float32)
    print(f"  Saved patch shape: {patch.shape}  (ch0=CT, ch1=mask)")

    return patch


def precompute_patches(
    patient_ids: list[str],
    dicom_root: str,
    coords_csv: str,
    cache_dir: str,
    patch_size: int = 64,
    overwrite: bool = False,
    margin: int = 4,
    hu_centre: int = HU_WINDOW_CENTRE,
    hu_width: int = HU_WINDOW_WIDTH,
) -> dict[str, str]:
    """
    Extract 2-channel (CT, mask) patches for all patients and cache them as .npy.
    Returns {patient_id: npy_path} for the patients that were extracted.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    coord_map = build_aim_coord_map(coords_csv)
    cache_map = {}
    missing = []

    total = len(patient_ids)
    for i, patient_id in enumerate(patient_ids, 1):
        out_path = cache_dir / f"{patient_id}.npy"

        if out_path.exists() and not overwrite:
            print(f"[{i:3d}/{total}] {patient_id}: already cached — skipping")
            cache_map[patient_id] = str(out_path)
            continue

        print(f"\n[{i:3d}/{total}] Processing {patient_id} ...")
        patch = extract_tumor_patch(patient_id, dicom_root, coord_map, patch_size=patch_size,
                                    hu_centre=hu_centre, hu_width=hu_width, margin=margin)

        if patch is not None:
            np.save(str(out_path), patch)
            cache_map[patient_id] = str(out_path)
            print(f"  ✓ Saved → {out_path}")
        else:
            missing.append(patient_id)
            print(f"  ✗ FAILED — no patch saved for {patient_id}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(f"  Total patients   : {total}")
    print(f"  Patches saved    : {len(cache_map)}")
    print(f"  Failed (no CT)   : {len(missing)}")
    if missing:
        print("\n  [MISSING PATIENTS — no CT series found]")
        for patient_id in missing:
            print(f"    - {patient_id}")
    print(f"{'='*60}\n")

    return cache_map
