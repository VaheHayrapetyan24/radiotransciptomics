"""
precompute_patches.py
─────────────────────────────────────────────────────────────────────────────
One-time script: extract 2-channel (CT + segmentation mask) tumor patches
from DICOM volumes and save them as .npy files.

Run this ONCE before training with imaging enabled.

Usage
─────
    pip install pydicom scipy
    python precompute_patches.py
    python precompute_patches.py --overwrite   # re-extract all
    python precompute_patches.py --patient R01-033  # single patient debug

What it does
────────────
  1. Reads patient IDs from data/ct_semantic_clinical_features.csv
  2. Looks up each patient's nodule series from data/aim_nodule_coords.csv
  3. For each patient under <dicom_root>/NSCLC Radiogenomics/R01-xxx/:
       a. Loads the main CT DICOM series → 3D HU volume
       b. Searches for a segmentation mask folder:
            - "3D Slicer Segmentation Result/1-1.dcm"  (full-volume mask)
            - "ePAD Generated DSO/1-1.dcm"             (partial-volume mask)
       c. If mask found:
            - Aligns mask frames to CT slices via z mm coordinates
            - Computes tight 3D bounding box of the tumor + margin
            - Extracts that bounding box from both CT and mask
            - Resizes both to patch_size³
       d. If no mask found:
            - Channel 0 (CT) = zeros
            - Channel 1 (mask) = ones (white fallback)
  4. Saves each patch as data/ct_patches/R01-xxx.npy
     Shape: (2, patch_size, patch_size, patch_size)
       channel 0 = HU-windowed CT  [0, 1]
       channel 1 = binary mask     {0, 1}

After running:
  - Open configs/config.yaml
  - Set imaging.enabled: true and model.use_image_encoder: true
  - Run: python train.py
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

# Ensure the repository root is on sys.path so top-level packages (e.g. `utils`)
# can be imported whether running as a script or as a module.
repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("precompute_patches")


def main():
    parser = argparse.ArgumentParser(
        description="Precompute 2-channel CT+mask tumor patches"
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract even if .npy already exists",
    )
    parser.add_argument(
        "--patient",
        default=None,
        help="Process only one patient ID (e.g. R01-033) — for debugging",
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=4,
        help="Extra voxels to add around tumor bounding box (default: 4)",
    )
    args = parser.parse_args()

    # Use the repository root as working directory so relative config paths
    # (like `configs/config.yaml`) resolve correctly regardless of how
    # the script/module is invoked.
    os.chdir(repo_root)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    icfg = cfg.get("imaging", {})
    dcfg = cfg.get("data", {})

    dicom_root = icfg.get("dicom_root", "")
    coords_csv = icfg.get("coords_csv", "data/aim_nodule_coords.csv")
    patch_cache = icfg.get("patch_cache_dir", "data/ct_patches")
    patch_size = icfg.get("patch_size", 64)
    ct_feat_path = dcfg.get(
        "ct_features_path", "data/ct_semantic_clinical_features.csv"
    )
    id_col = dcfg.get("sample_id_col", "Case ID")

    # ── Validate paths ────────────────────────────────────────────────────────
    if not dicom_root or not Path(dicom_root).exists():
        logger.error(
            f"\nDICOM root not found: {dicom_root}\n"
            f"Update  imaging.dicom_root  in configs/config.yaml\n"
            f"Expected something like:\n"
            f"  /media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074"
        )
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
    ct_df = pd.read_csv(ct_feat_path)
    if id_col in ct_df.columns:
        patient_ids = ct_df[id_col].tolist()
    else:
        patient_ids = ct_df.index.tolist()
    patient_ids = [str(p) for p in patient_ids if str(p).startswith("R01")]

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

    from utils.dicom_utils import precompute_patches

    cache_map = precompute_patches(
        patient_ids=patient_ids,
        dicom_root=dicom_root,
        coords_csv=coords_csv,
        cache_dir=patch_cache,
        patch_size=patch_size,
        overwrite=args.overwrite,
        margin=args.margin,
    )

    n_ok = len(cache_map)
    n_total = len(patient_ids)
    n_missing = n_total - n_ok

    print(f"\n{'=' * 60}")
    print(f"  DONE")
    print(f"{'=' * 60}")
    print(f"  Extracted : {n_ok}/{n_total} patches")
    if n_missing > 0:
        print(f"  Missing   : {n_missing} patients had no CT series")
        print(f"              They will train without imaging data")
        print(
            f"              (model degrades gracefully — tabular features still used)"
        )
    print()
    print(f"  Next steps:")
    print(f"    1. Open configs/config.yaml and confirm:")
    print(f"         imaging:")
    print(f"           enabled: true")
    print(f"           patch_size: {patch_size}")
    print(f"         model:")
    print(f"           use_image_encoder: true")
    print(f"           patch_size: {patch_size}")
    print(f"    2. Run:  python train.py")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
