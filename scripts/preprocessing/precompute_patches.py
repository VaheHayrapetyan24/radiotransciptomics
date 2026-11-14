"""
One-time script: extract 2-channel (CT + segmentation mask) tumour patches from the
DICOM volumes and save them as .npy files (needed for imaging.encoder: cnn).

Usage
─────
    uv run python -m scripts.preprocessing.precompute_patches
    uv run python -m scripts.preprocessing.precompute_patches --overwrite         # re-extract all
    uv run python -m scripts.preprocessing.precompute_patches --patient R01-033   # one patient

What it does
────────────
  1. Reads patient IDs from data.ct_features_path
  2. Looks up each patient's nodule series in imaging.coords_csv
  3. For each patient under <imaging.dicom_root>/NSCLC Radiogenomics/R01-xxx/:
       a. Loads the main CT DICOM series → 3D HU volume
       b. Looks for a segmentation mask ("3D Slicer Segmentation Result/1-1.dcm" or
          "ePAD Generated DSO/1-1.dcm"), aligns its frames to the CT slices, takes the
          tumour's bounding box + margin from both and resizes them to patch_size³
       c. Without a mask: channel 0 (CT) = zeros, channel 1 (mask) = ones
  4. Saves each patch as <imaging.patch_cache_dir>/R01-xxx.npy, shape (2, P, P, P):
       channel 0 = CT windowed with imaging.hu_window_centre / hu_window_width, in [0, 1]
       channel 1 = binary mask {0, 1}
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

from utils.config import DEFAULT_CONFIG, REPO_ROOT, load_config, setup_logging
from utils.imaging.patches import HU_WINDOW_CENTRE, HU_WINDOW_WIDTH, precompute_patches

logger = logging.getLogger("precompute_patches")


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Precompute 2-channel CT+mask tumor patches")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-extract even if .npy already exists")
    parser.add_argument("--patient", default=None,
                        help="Process only one patient ID (e.g. R01-033) — for debugging")
    parser.add_argument("--margin", type=int, default=4,
                        help="Extra voxels to add around tumor bounding box (default: 4)")
    args = parser.parse_args()

    cfg = load_config(Path(args.config).resolve())
    os.chdir(REPO_ROOT)   # the config's relative paths are relative to the repository root

    imaging_cfg = cfg.get("imaging", {})
    data_cfg = cfg.get("data", {})
    dicom_root = imaging_cfg.get("dicom_root", "")
    coords_csv = imaging_cfg.get("coords_csv", "data/aim_nodule_coords.csv")
    patch_cache = imaging_cfg["patch_cache_dir"]
    patch_size = imaging_cfg.get("patch_size", 64)
    hu_centre = imaging_cfg.get("hu_window_centre", HU_WINDOW_CENTRE)
    hu_width = imaging_cfg.get("hu_window_width", HU_WINDOW_WIDTH)
    ct_features_path = data_cfg.get("ct_features_path", "data/ct_semantic_clinical_features.csv")
    id_column = data_cfg.get("sample_id_col", "Case ID")

    # ── Validate paths ────────────────────────────────────────────────────────
    if not dicom_root or not Path(dicom_root).exists():
        logger.error(f"\nDICOM root not found: {dicom_root}\n"
                     f"Update imaging.dicom_root in {args.config} (the TCIA manifest folder)")
        sys.exit(1)

    nsclc_dir = Path(dicom_root) / "NSCLC Radiogenomics"
    if not nsclc_dir.exists():
        logger.error(
            f"\nExpected subfolder not found: {nsclc_dir}\n"
            f"The TCIA download should contain 'NSCLC Radiogenomics' inside the manifest folder."
        )
        sys.exit(1)

    if not Path(coords_csv).exists():
        logger.error(
            f"\nCoordinate file not found: {coords_csv}\n"
            f"This file should be at data/aim_nodule_coords.csv"
        )
        sys.exit(1)

    # ── Load patient IDs ──────────────────────────────────────────────────────
    features_df = pd.read_csv(ct_features_path)
    patient_ids = (features_df[id_column].tolist() if id_column in features_df.columns
                   else features_df.index.tolist())
    patient_ids = [str(pid) for pid in patient_ids if str(pid).startswith("R01")]

    # Single-patient debug mode
    if args.patient:
        if args.patient not in patient_ids:
            logger.error(f"Patient {args.patient} not in feature CSV. Check the ID.")
            sys.exit(1)
        patient_ids = [args.patient]
        logger.info(f"DEBUG MODE — processing single patient: {args.patient}")

    # ── Print run config ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  CT Patch Pre-extraction")
    print("=" * 60)
    print(f"  Patients to process : {len(patient_ids)}")
    print(f"  DICOM root          : {dicom_root}")
    print(f"  Coords CSV          : {coords_csv}")
    print(f"  Patch cache         : {patch_cache}")
    print(f"  Patch size          : {patch_size}³ voxels")
    print(f"  HU window           : centre {hu_centre}, width {hu_width}")
    print(f"  Bounding box margin : {args.margin} voxels")
    print(f"  Overwrite existing  : {args.overwrite}")
    print(f"  Output shape        : (2, {patch_size}, {patch_size}, {patch_size})")
    print(f"    channel 0 = HU-windowed CT  [0, 1]")
    print(f"    channel 1 = binary mask     {{0, 1}}")
    print("=" * 60)
    print()
    print("  For each patient you will see:")
    print("    - Which mask type was found (3D Slicer / ePAD / none)")
    print("    - Tumor bounding box dimensions and voxel count")
    print("    - Resize details (from bbox to patch_size³)")
    print("    - MISSING / WARN if something goes wrong")
    print()

    cache_map = precompute_patches(
        patient_ids=patient_ids,
        dicom_root=dicom_root,
        coords_csv=coords_csv,
        cache_dir=patch_cache,
        patch_size=patch_size,
        overwrite=args.overwrite,
        margin=args.margin,
        hu_centre=hu_centre,
        hu_width=hu_width,
    )

    n_missing = len(patient_ids) - len(cache_map)
    print(f"\n{'=' * 60}\n  DONE\n{'=' * 60}")
    print(f"  Extracted : {len(cache_map)}/{len(patient_ids)} patches")
    if n_missing > 0:
        print(f"  Missing   : {n_missing} patients had no CT series; training with "
              "imaging.encoder: cnn needs a patch for every patient")
    print("\n  Next: imaging.enabled: true and imaging.encoder: cnn in the config, then")
    print("    uv run python -m scripts.check_imaging   # optional check")
    print("    uv run python train.py")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
