"""
precompute_patches.py
─────────────────────────────────────────────────────────────────────────────
One-time script: extract 3D CT nodule patches from DICOM volumes and save
them as .npy files.  Run this ONCE before training with imaging enabled.

Usage
─────
    pip install pydicom
    python precompute_patches.py

What it does:
  1. Reads patient IDs from data/ct_semantic_clinical_features.csv
  2. Looks up each patient's nodule location from data/aim_nodule_coords.csv
     (pre-exported from the AIM XML files — no XMLs needed at runtime)
  3. Walks the DICOM folder structure:
        <dicom_root>/NSCLC Radiogenomics/R01-xxx/<date>/<series>/
  4. Crops a 32x32x32 voxel patch around the nodule centroid
  5. Saves each patch as data/ct_patches/R01-xxx.npy  (shape: 1,32,32,32)

After running, edit configs/config.yaml:
    imaging:
      enabled: true
    model:
      use_image_encoder: true

Then run python train.py as usual.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("precompute_patches")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default="configs/config.yaml")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-extract even if .npy already exists")
    args = parser.parse_args()

    os.chdir(Path(__file__).parent)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    icfg = cfg.get("imaging", {})
    dcfg = cfg.get("data", {})

    dicom_root   = icfg.get("dicom_root", "")
    coords_csv   = "data/aim_nodule_coords.csv"   # always here — shipped with project
    patch_cache  = icfg.get("patch_cache_dir", "data/ct_patches")
    patch_size   = icfg.get("patch_size", 32)
    ct_feat_path = dcfg.get("ct_features_path", "data/ct_semantic_clinical_features.csv")
    id_col       = dcfg.get("sample_id_col", "Case ID")

    # ── Validate paths ────────────────────────────────────────────────────────
    if not dicom_root or not Path(dicom_root).exists():
        logger.error(
            f"\nDICOM root not found: {dicom_root}\n"
            f"Update  imaging.dicom_root  in configs/config.yaml\n"
            f"Expected something like: /media/vahe/Samsung SSD980/imaging_project/manifest-1622561851074"
        )
        sys.exit(1)

    nsclc_dir = Path(dicom_root) / "NSCLC Radiogenomics"
    if not nsclc_dir.exists():
        logger.error(
            f"\nExpected subfolder not found: {nsclc_dir}\n"
            f"The TCIA download should contain a folder called 'NSCLC Radiogenomics' inside the manifest folder."
        )
        sys.exit(1)

    if not Path(coords_csv).exists():
        logger.error(
            f"\nCoordinate file not found: {coords_csv}\n"
            f"This file is shipped with the project under data/aim_nodule_coords.csv"
        )
        sys.exit(1)

    # ── Load patient IDs ──────────────────────────────────────────────────────
    ct_df = pd.read_csv(ct_feat_path)
    if id_col in ct_df.columns:
        patient_ids = ct_df[id_col].tolist()
    else:
        patient_ids = ct_df.index.tolist()
    patient_ids = [str(p) for p in patient_ids if str(p).startswith("R01")]

    logger.info(f"Patients to process : {len(patient_ids)}")
    logger.info(f"DICOM root          : {dicom_root}")
    logger.info(f"NSCLC folder        : {nsclc_dir}")
    logger.info(f"Coords CSV          : {coords_csv}")
    logger.info(f"Patch cache         : {patch_cache}")
    logger.info(f"Patch size          : {patch_size}\u00b3 voxels")
    logger.info("")
    logger.info("This will take 20-60 minutes depending on disk speed.")
    logger.info("Patches are saved incrementally — safe to interrupt and resume.")

    from utils.dicom_utils import precompute_patches

    cache_map = precompute_patches(
        patient_ids = patient_ids,
        dicom_root  = dicom_root,
        coords_csv  = coords_csv,
        cache_dir   = patch_cache,
        patch_size  = patch_size,
        overwrite   = args.overwrite,
    )

    n_ok      = len(cache_map)
    n_total   = len(patient_ids)
    n_missing = n_total - n_ok

    logger.info(f"\n{'='*50}")
    logger.info(f"Done: {n_ok}/{n_total} patches extracted successfully")
    if n_missing > 0:
        logger.warning(
            f"{n_missing} patients had no DICOM found. They will train without "
            f"image data (model degrades gracefully \u2014 tabular features still used)."
        )
    logger.info(f"\nNext steps:")
    logger.info(f"  1. Open configs/config.yaml and set:")
    logger.info(f"       imaging:")
    logger.info(f"         enabled: true")
    logger.info(f"       model:")
    logger.info(f"         use_image_encoder: true")
    logger.info(f"  2. Run:  python train.py")


if __name__ == "__main__":
    main()
