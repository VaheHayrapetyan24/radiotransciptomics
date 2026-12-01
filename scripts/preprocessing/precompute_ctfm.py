"""
One-time script: CT-FM foundation-model features for every patient's tumour
(imaging.encoder: ctfm, see FEATURES.md).

CT-FM (Pai et al., "Vision foundation models for computed tomography", 2025;
huggingface.co/project-lighter/ct_fm_feature_extractor) is monai's SegResEncoder
(77.8M parameters, 5 stages, 4 stride-2 steps) pretrained with intra-sample SimCLR
on 148k whole CT scans. Its pretraining input, from the CT-FM repository's
experiments/fm configs:
  orientation : SPL. This project's (z, row, col) arrays are already SPL, because
                slices are sorted by ascending z (index grows towards superior),
                rows grow towards posterior and columns towards the patient's left.
  spacing     : 3 × 1 × 1 mm (z, y, x)
  patch       : 32 × 128 × 128 voxels (96 × 128 × 128 mm); every axis must be
                divisible by 16
  intensity   : HU clipped to [−1024, 2048] and scaled to [0, 1]; padding −1024 HU
  output      : last stage (512, D/16, H/16, W/16), averaged to a 512-d vector

Step 1 — crops (needs only this project's DICOM utilities):
  one crop per patient at the pretraining geometry, centred on the tumour-mask
  centroid (or the AIM annotation centroid when there is no usable mask), plus the
  tumour mask resampled onto the same grid.
  → <ctfm_crop_dir>/<patient>.npy       float32 (32, 128, 128), already scaled
  → <ctfm_crop_dir>/<patient>_mask.npy  uint8   (32, 128, 128), absent without a mask
  → <ctfm_crop_dir>/seeds.csv           seed source, position, spacing, mask size

Step 2 — features (needs safetensors and the CT-FM weights). Three feature sets come
from the same crop:
  ctx      : the full crop, global average of the last stage (2 × 8 × 8)
  tight    : the centre 16 × 64 × 64 voxels (48 × 64 × 64 mm), global average
             (1 × 4 × 4), a field of view close to FMCIB's 50 mm cube
  maskpool : the full crop, last-stage average weighted by the fraction of tumour
             voxels in each cell (global average when there is no mask)
  → <features_dir>/ctfm_{ctx,tight,maskpool}_features.csv   CSV, patients × 512
  The network is rebuilt with monai's SegResEncoder from the repository's
  config.json, and the weights are loaded with a check that every parameter is
  found. lighter_zoo is not used, so it cannot change this environment's packages.
    uv pip install safetensors
  Weights: model.safetensors (311 MB) + config.json from Hugging Face, fetched into
  --weights-dir with --download.

Usage
─────
    uv run python -m scripts.preprocessing.precompute_ctfm --crops-only   # step 1 only
    uv run python -m scripts.preprocessing.precompute_ctfm --download     # crops, weights, features
    uv run python -m scripts.preprocessing.precompute_ctfm                # crops, features
    uv run python -m scripts.preprocessing.precompute_ctfm --patient R01-033 --overwrite   # one crop

Then set imaging.encoder: ctfm and imaging.ctfm_features to one of the three CSVs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.preprocessing.precompute_fmcib import (ZippedDicoms, find_dicom_zip, load_ct_seed_and_mask,
                                                    modelling_patient_ids, resample_crop)
from utils.config import DEFAULT_CONFIG, REPO_ROOT, load_config, setup_logging
from utils.imaging.tcia_paths import build_aim_coord_map

logger = logging.getLogger("precompute_ctfm")

SPACING_MM = (3.0, 1.0, 1.0)     # (z, y, x), CT-FM pretraining
CROP_VOXELS = (32, 128, 128)     # CT-FM pretraining patch
TIGHT_VOXELS = (16, 64, 64)      # centre sub-crop for the "tight" features
HU_MIN, HU_MAX = -1024.0, 2048.0
FEATURE_DIM = 512
VARIANTS = ("ctx", "tight", "maskpool")

HF_REPO = "project-lighter/ct_fm_feature_extractor"
HF_URL = f"https://huggingface.co/{HF_REPO}/resolve/main/{{}}"
WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: crops
# ─────────────────────────────────────────────────────────────────────────────

def ctfm_crop(volume_hu: np.ndarray, seed: tuple, spacing: tuple) -> np.ndarray:
    """CROP_VOXELS crop at SPACING_MM around ``seed``, linear interpolation, air outside
    the scan, HU clipped to [HU_MIN, HU_MAX] and scaled to [0, 1] as CT-FM expects."""
    hu = resample_crop(volume_hu, seed, spacing, SPACING_MM, CROP_VOXELS, order=1, cval=HU_MIN)
    return ((np.clip(hu, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)).astype(np.float32)


def ctfm_mask_crop(mask: np.ndarray, seed: tuple, spacing: tuple) -> np.ndarray:
    """The tumour mask on the crop grid: linear interpolation of the 0/1 mask,
    thresholded at 0.5 (nearest neighbour would jitter at the 3 mm z steps)."""
    resampled = resample_crop(mask.astype(np.float32), seed, spacing, SPACING_MM, CROP_VOXELS,
                              order=1, cval=0.0)
    return (resampled >= 0.5).astype(np.uint8)


def make_crops(patient_ids: list[str], dicom_root: str, coords_csv: str, crop_dir: Path,
               overwrite: bool, dicom_zip: Path | None = None, tmp_dir: str | None = None) -> None:
    crop_dir.mkdir(parents=True, exist_ok=True)
    coord_map = build_aim_coord_map(coords_csv)
    seeds_path = crop_dir / "seeds.csv"
    seeds = (pd.read_csv(seeds_path, index_col=0).to_dict("index") if seeds_path.exists() else {})
    todo = [pid for pid in patient_ids if overwrite or not (crop_dir / f"{pid}.npy").exists()]
    zipped = ZippedDicoms(dicom_zip) if dicom_zip is not None and todo else None
    failed = []
    for i, pid in enumerate(patient_ids, 1):
        if pid not in todo:
            continue
        if zipped is not None:
            with tempfile.TemporaryDirectory(dir=tmp_dir, prefix="ctfm_dicom_") as tmp:
                root = zipped.extract(pid, coord_map.get(pid), Path(tmp))
                loaded = load_ct_seed_and_mask(pid, root, coord_map) if root else None
        else:
            loaded = load_ct_seed_and_mask(pid, dicom_root, coord_map)
        if loaded is None:
            failed.append(pid)
            continue
        volume, seed, spacing, source, mask = loaded
        crop = ctfm_crop(volume, seed, spacing)
        np.save(crop_dir / f"{pid}.npy", crop)
        mask_path = crop_dir / f"{pid}_mask.npy"
        if mask is not None:
            mask_crop = ctfm_mask_crop(mask, seed, spacing)
            np.save(mask_path, mask_crop)
            mask_voxels = int(mask_crop.sum())
            if mask_voxels == 0:
                logger.warning(f"{pid}: the mask is empty on the crop grid; maskpool falls back "
                               "to the global average")
        else:
            mask_path.unlink(missing_ok=True)
            mask_voxels = 0
            logger.warning(f"{pid}: no tumour mask; maskpool falls back to the global average")
        seeds[pid] = {"seed_source": source,
                      "seed_z": seed[0], "seed_row": seed[1], "seed_col": seed[2],
                      "spacing_z": spacing[0], "spacing_row": spacing[1], "spacing_col": spacing[2],
                      "mask_voxels": mask_voxels, "crop_mean": float(crop.mean())}
        logger.info(f"[{i}/{len(patient_ids)}] {pid}: seed from {source}, spacing "
                    f"({spacing[0]:.2f}, {spacing[1]:.2f}, {spacing[2]:.2f}) mm, "
                    f"{mask_voxels} mask voxels on the crop grid")
    if seeds:
        pd.DataFrame.from_dict(seeds, orient="index").rename_axis("Case ID").sort_index().to_csv(
            seeds_path, float_format="%.4f")
    n_done = sum((crop_dir / f"{pid}.npy").exists() for pid in patient_ids)
    logger.info(f"Crops: {n_done}/{len(patient_ids)} in {crop_dir}"
                + (f" | FAILED: {failed}" if failed else ""))


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: features
# ─────────────────────────────────────────────────────────────────────────────

def download_weights(weights_dir: Path) -> None:
    import urllib.request

    weights_dir.mkdir(parents=True, exist_ok=True)
    for name in (CONFIG_FILE, WEIGHTS_FILE):
        target = weights_dir / name
        if target.exists():
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        logger.info(f"Downloading {HF_URL.format(name)} → {target}")
        urllib.request.urlretrieve(HF_URL.format(name), tmp)
        tmp.rename(target)


def load_ctfm_encoder(weights_dir: Path):
    """
    monai's SegResEncoder built from the repository's config.json, with every
    parameter loaded from model.safetensors; otherwise the features would come from
    random weights. ``forward`` returns the feature maps of all five stages.
    """
    from monai.networks.nets.segresnet_ds import SegResEncoder

    try:
        from safetensors.torch import load_file
    except ImportError:
        logger.error("safetensors is not installed. Install it with:\n"
                     "    uv pip install safetensors\n"
                     "and run this script again (the crops are kept).")
        sys.exit(1)

    config = json.loads((weights_dir / CONFIG_FILE).read_text())
    encoder = SegResEncoder(spatial_dims=config.get("spatial_dims", 3),
                            in_channels=config.get("in_channels", 1),
                            init_filters=config.get("init_filters", 32),
                            blocks_down=tuple(config.get("blocks_down", (1, 2, 2, 4, 4))))
    state = load_file(weights_dir / WEIGHTS_FILE)
    encoder_state = encoder.state_dict()
    matched_state = {}
    for name, tensor in state.items():
        for prefix in ("module.", "model.", "backbone.", "encoder."):
            if name.startswith(prefix):
                name = name[len(prefix):]
        if name in encoder_state:
            matched_state[name] = tensor
    missing = sorted(set(encoder_state) - set(matched_state))
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(encoder_state)} encoder parameters are not in "
                           f"{weights_dir / WEIGHTS_FILE} (e.g. {missing[:5]}). The checkpoint does "
                           "not match the expected CT-FM architecture.")
    unused = len(state) - len(matched_state)
    if unused:
        logger.warning(f"{unused} checkpoint tensors are not encoder parameters and were ignored")
    encoder.load_state_dict(matched_state, strict=True)
    logger.info(f"CT-FM encoder: {len(encoder_state)} tensors loaded from {weights_dir / WEIGHTS_FILE}")
    return encoder.eval()


def centre_slices(full: tuple, part: tuple) -> tuple:
    """Slices of the centre ``part`` of an array of shape ``full``; the seed, at index
    full // 2, stays at index part // 2."""
    return tuple(slice((f - p) // 2, (f - p) // 2 + p) for f, p in zip(full, part))


def pooled_features(encoder, crops, masks):
    """
    ``crops`` (B, 1, 32, 128, 128) and ``masks`` (B, 1, 32, 128, 128) float tensors.
    Returns {variant: (B, 512) array}.
    """
    import torch.nn.functional as F

    last = encoder(crops)[-1]                                    # (B, 512, 2, 8, 8)
    ctx = last.mean(dim=(2, 3, 4))
    # fraction of tumour voxels in the 16³ input region of each last-stage cell
    weights = F.adaptive_avg_pool3d(masks, last.shape[2:])       # (B, 1, 2, 8, 8)
    weight_sum = weights.sum(dim=(2, 3, 4))
    maskpool = (last * weights).sum(dim=(2, 3, 4)) / weight_sum.clamp_min(1e-8)
    maskpool = maskpool.where(weight_sum > 0, ctx)               # no mask: global average
    tight_crops = crops[(slice(None), slice(None)) + centre_slices(CROP_VOXELS, TIGHT_VOXELS)]
    tight = encoder(tight_crops)[-1].mean(dim=(2, 3, 4))
    return {name: values.float().cpu().numpy()
            for name, values in (("ctx", ctx), ("tight", tight), ("maskpool", maskpool))}


def extract_features(patient_ids: list[str], crop_dir: Path, features_dir: Path, weights_dir: Path,
                     batch_size: int, device: str, download: bool) -> None:
    import torch

    ids = [pid for pid in patient_ids if (crop_dir / f"{pid}.npy").exists()]
    if not ids:
        logger.error(f"No crops in {crop_dir}")
        sys.exit(1)
    if not ((weights_dir / WEIGHTS_FILE).exists() and (weights_dir / CONFIG_FILE).exists()):
        if not download:
            logger.error(f"CT-FM weights not found in {weights_dir}\n"
                         f"Run again with --download, or fetch {WEIGHTS_FILE} and {CONFIG_FILE} "
                         f"from https://huggingface.co/{HF_REPO} into that folder.")
            sys.exit(1)
        download_weights(weights_dir)

    encoder = load_ctfm_encoder(weights_dir).to(device)

    def load_mask(pid: str) -> np.ndarray:
        path = crop_dir / f"{pid}_mask.npy"
        return np.load(path).astype(np.float32) if path.exists() else np.zeros(CROP_VOXELS, np.float32)

    batches = {name: [] for name in VARIANTS}
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start:start + batch_size]
            crops = torch.from_numpy(np.stack([np.load(crop_dir / f"{pid}.npy") for pid in batch_ids]))
            masks = torch.from_numpy(np.stack([load_mask(pid) for pid in batch_ids]))
            if crops.shape[1:] != CROP_VOXELS:
                raise RuntimeError(f"Crops in {crop_dir} have shape {tuple(crops.shape[1:])}, "
                                   f"expected {CROP_VOXELS}; re-run with --overwrite")
            features = pooled_features(encoder, crops.unsqueeze(1).to(device),
                                       masks.unsqueeze(1).to(device))
            for name in VARIANTS:
                batches[name].append(features[name])
            logger.info(f"Features: {start + len(batch_ids)}/{len(ids)}")

    features_dir.mkdir(parents=True, exist_ok=True)
    for name in VARIANTS:
        features = np.vstack(batches[name])
        if features.shape[1] != FEATURE_DIM:
            raise RuntimeError(f"Expected {FEATURE_DIM} features per patient, got {features.shape[1]}")
        out_csv = features_dir / f"ctfm_{name}_features.csv"
        pd.DataFrame(features, index=pd.Index(ids, name="Case ID"),
                     columns=[f"ctfm_{j}" for j in range(FEATURE_DIM)]).to_csv(
            out_csv, float_format="%.6g")
        logger.info(f"CT-FM {name} features {features.shape} → {out_csv}")


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Precompute CT-FM features of the CT tumours")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--crops-only", action="store_true", help="Step 1 only (weights not needed)")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract existing crops")
    parser.add_argument("--patient", default=None, help="Process a single patient ID (crops only)")
    parser.add_argument("--weights-dir", default="pretrained_models/ctfm",
                        help=f"Folder that holds (or receives) {WEIGHTS_FILE} and {CONFIG_FILE}")
    parser.add_argument("--download", action="store_true",
                        help=f"Fetch {WEIGHTS_FILE} (311 MB) and {CONFIG_FILE} from Hugging Face "
                             "if they are missing")
    parser.add_argument("--features-dir", default="data",
                        help="Where ctfm_{ctx,tight,maskpool}_features.csv are written")
    parser.add_argument("--dicom-zip", default=None,
                        help="Packed DICOM download; default: <dicom_root>/NSCLC Radiogenomics/"
                             "R01-xxx.zip when the patient folders are not unpacked")
    parser.add_argument("--tmp-dir", default=None,
                        help="Where one patient at a time is unpacked from the zip "
                             "(default: the system temp folder)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(Path(args.config).resolve())
    os.chdir(REPO_ROOT)   # the config's relative paths are relative to the repository root
    icfg = cfg.get("imaging", {})
    crop_dir = Path(icfg.get("ctfm_crop_dir", "data/ctfm_crops"))

    patient_ids = modelling_patient_ids(cfg, args.patient)
    dicom_zip = find_dicom_zip(icfg["dicom_root"], args.dicom_zip)
    make_crops(patient_ids, icfg["dicom_root"], icfg.get("coords_csv", "data/aim_nodule_coords.csv"),
               crop_dir, args.overwrite, dicom_zip, args.tmp_dir)
    if args.crops_only or args.patient:
        return

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    extract_features(patient_ids, crop_dir, Path(args.features_dir), Path(args.weights_dir),
                     args.batch_size, device, args.download)


if __name__ == "__main__":
    main()
