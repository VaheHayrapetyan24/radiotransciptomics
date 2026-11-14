"""
Reading DICOM CT series and segmentation masks.

  load_dicom_series : a CT series folder → (S, H, W) HU volume, sorted slices, voxel spacing
  read_mask_file    : a multi-frame segmentation DICOM → dataset, frames, frame z-positions
  load_mask_volume  : mask frames aligned to the CT slices by z-position
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
from pydicom import FileDataset

logger = logging.getLogger(__name__)

MASK_MATCH_TOLERANCE_MM = 2.0   # a mask frame is matched to the nearest CT slice within this


class Spacing:
    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z

    def __repr__(self):
        return f"Spacing(x={self.x:.3f}, y={self.y:.3f}, z={self.z:.3f})"


def slice_z(dataset) -> float | None:
    """z of ImagePositionPatient (mm), None if absent."""
    try:
        return float(dataset.ImagePositionPatient[2])
    except Exception:
        return None


def load_dicom_series(series_dir: Path) -> tuple[np.ndarray | None, list | None, Spacing | None]:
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
    for dcm_file in dcm_files:
        try:
            slices.append(pydicom.dcmread(str(dcm_file)))
        except Exception:
            continue
    if not slices:
        return None, None, None

    spacing = Spacing(1.0, 1.0, 1.0)

    def z_or_zero(dataset) -> float:
        z = slice_z(dataset)
        return 0.0 if z is None else z

    slices.sort(key=z_or_zero)
    if len(slices) >= 2:
        z_positions = [z_or_zero(dataset) for dataset in slices]
        z_steps = [abs(z_positions[i + 1] - z_positions[i]) for i in range(len(z_positions) - 1)]
        slice_spacing = (float(np.median(z_steps)) if z_steps
                         else float(getattr(slices[0], "SliceThickness", 1.0)))
        if slice_spacing <= 0:
            slice_spacing = float(getattr(slices[0], "SliceThickness", 1.0))
        spacing.z = slice_spacing
        pixel_spacing = getattr(slices[0], "PixelSpacing", [1.0, 1.0])
        spacing.x = float(pixel_spacing[1])
        spacing.y = float(pixel_spacing[0])

    volume = np.stack(
        [dataset.pixel_array.astype(np.float32) * float(getattr(dataset, "RescaleSlope", 1))
         + float(getattr(dataset, "RescaleIntercept", 0))
         for dataset in slices],
        axis=0,
    )   # (S, H, W) in HU
    return volume, slices, spacing


def read_mask_file(mask_file: Path, ct_folder: str = "") -> tuple[FileDataset | None, np.ndarray | None,
                                                                   list[float | None] | None]:
    """
    (dataset, frames (n, H, W), z-position of each frame) of a segmentation DICOM, or
    (None, None, None). ``ct_folder`` is unused; it keeps the signature of the mask
    readers that ``load_mask_volume`` accepts.
    """
    import pydicom

    try:
        mask_dataset = pydicom.dcmread(str(mask_file))
    except Exception as e:
        logger.warning(f"Cannot read mask file {mask_file}: {e}")
        return None, None, None
    try:
        mask_frames = mask_dataset.pixel_array
    except Exception as e:
        logger.warning(f"Cannot read pixel data from {mask_file}: {e}")
        return None, None, None

    if mask_frames.ndim == 2:
        mask_frames = mask_frames[np.newaxis]   # single-frame fallback
    n_frames = mask_frames.shape[0]

    mask_z = []
    try:
        for frame_item in mask_dataset.PerFrameFunctionalGroupsSequence:
            try:
                mask_z.append(float(frame_item.PlanePositionSequence[0].ImagePositionPatient[2]))
            except Exception:
                mask_z.append(None)
    except AttributeError:
        # Fall back to ImagePositionPatient on the root dataset, assuming contiguous slices
        try:
            first_z = float(mask_dataset.ImagePositionPatient[2])
            try:
                frame_spacing = float(mask_dataset.SliceThickness)
            except Exception:
                frame_spacing = 1.0
            mask_z = [first_z + i * frame_spacing for i in range(n_frames)]
        except Exception:
            logger.warning(f"Cannot determine z-positions for mask {mask_file}")
            return None, None, None

    return mask_dataset, mask_frames, mask_z


MaskReader = Callable[[Path, str], tuple]


def load_mask_volume(read_mask: MaskReader, mask_file: Path, ct_slices: list,
                     ct_folder: str = "") -> tuple[np.ndarray | None, int | None]:
    """
    Load a segmentation mask with ``read_mask`` (e.g. ``read_mask_file``) and align its
    frames to the CT volume by z-coordinate.

    Returns (binary uint8 array (n_ct_slices, H, W) aligned to the CT, number of matched
    frames), or (None, None). CT slices without a matching frame stay 0.
    """
    mask_dataset, mask_frames, mask_z = read_mask(mask_file, ct_folder)
    if mask_dataset is None:
        return None, None

    _, mask_height, mask_width = mask_frames.shape
    ct_z = [slice_z(dataset) for dataset in ct_slices]
    aligned = np.zeros((len(ct_slices), mask_height, mask_width), dtype=np.uint8)

    n_matched = 0
    for frame_idx, frame_z in enumerate(mask_z):
        if frame_z is None:
            continue
        nearest_ct_idx, nearest_distance = None, float("inf")
        for ct_idx, z in enumerate(ct_z):
            if z is not None and abs(frame_z - z) < nearest_distance:
                nearest_distance = abs(frame_z - z)
                nearest_ct_idx = ct_idx
        if nearest_ct_idx is not None and nearest_distance <= MASK_MATCH_TOLERANCE_MM:
            aligned[nearest_ct_idx] = (mask_frames[frame_idx] > 0).astype(np.uint8)
            n_matched += 1

    return aligned, n_matched
