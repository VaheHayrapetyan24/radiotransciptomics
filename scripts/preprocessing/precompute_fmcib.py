"""
One-time script: FMCIB foundation-model features for every patient's tumour
(imaging.encoder: fmcib, see FEATURES.md).

FMCIB (Pai et al., "Foundation model for cancer imaging biomarkers",
Nat. Mach. Intell. 2024) is a 3D wide-ResNet50 pretrained on 11,467 CT lesions.
Its input is a 50×50×50 crop at 1 mm isotropic spacing centred on a seed point
inside the lesion, in (z, y, x) order, LPS orientation, scaled (HU + 1024) / 3072.
The output is one 4096-d vector per lesion.

Step 1 — crops (needs only this project's DICOM utilities):
  seed point : centroid of the segmentation mask; if there is no usable mask,
               the AIM annotation centroid on its annotated slice
               (data/aim_nodule_coords.csv)
  crop       : 50 mm cube around the seed, linearly resampled to 1 mm voxels.
               Unlike the 64³ bounding-box patches, this keeps the absolute size
               of the tumour. Outside the scan the crop is filled with air.
  → <fmcib_crop_dir>/<patient>.npy  float32 (50, 50, 50), already scaled
  → <fmcib_crop_dir>/seeds.csv      seed source, position and voxel spacing
  DICOM source: the patient folders under <dicom_root>/NSCLC Radiogenomics, or, when
  they are packed, <dicom_root>/NSCLC Radiogenomics/R01-xxx.zip (--dicom-zip). From
  the zip only one patient's CT series and mask are unpacked at a time, into a
  temporary folder (--tmp-dir) that is deleted right after.

Step 2 — features (needs monai and the FMCIB weights):
    uv pip install --no-deps "monai==1.4.0"
  The network is rebuilt here exactly as the FMCIB package builds it (monai's 3D
  ResNet-50, widen factor 2) and the published weights are loaded with a strict key
  check. The package itself is not used: installing it would downgrade numpy,
  pandas, scipy and pydicom in this environment.
  Weights: model_weights.torch (738 MB) from https://zenodo.org/records/10528450,
  fetched into --weights-dir with --download.
  → <fmcib_features>  CSV, patients × 4096

Usage
─────
    uv run python -m scripts.preprocessing.precompute_fmcib --crops-only   # step 1 only
    uv run python -m scripts.preprocessing.precompute_fmcib --download     # crops, weights, features
    uv run python -m scripts.preprocessing.precompute_fmcib                # crops, features
    uv run python -m scripts.preprocessing.precompute_fmcib --patient R01-033 --overwrite   # one crop

Then set imaging.encoder: fmcib in configs/config.yaml and run train.py.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import center_of_mass, map_coordinates

from utils.config import DEFAULT_CONFIG, REPO_ROOT, load_config, setup_logging
from utils.imaging.dicom_io import load_dicom_series, load_mask_volume, read_mask_file
from utils.imaging.tcia_paths import (MASK_FOLDER_PATTERNS, MISSING_CT_MAP, build_aim_coord_map,
                                      find_mask_file, find_series_dir_for_patient, find_slice_index)

logger = logging.getLogger("precompute_fmcib")

CROP_MM = 50           # FMCIB input: 50³ voxels at 1 mm
HU_AIR = -1024.0       # FMCIB scaling: (HU + 1024) / 3072
HU_DIVISOR = 3072.0
WEIGHTS_FILE = "model_weights.torch"
WEIGHTS_URL = "https://zenodo.org/records/10528450/files/model_weights.torch?download=1"
FEATURE_DIM = 4096


NSCLC_DIR = "NSCLC Radiogenomics"


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: crops
# ─────────────────────────────────────────────────────────────────────────────

def override_series_relative_path(pid: str) -> str | None:
    """Path of the patient's CT series in utils/imaging/missing_ct_map.py, relative to NSCLC_DIR."""
    override = MISSING_CT_MAP.get(pid)
    if not override:
        return None
    return override.split(NSCLC_DIR + "/")[-1].strip("/")


class ZippedDicoms:
    """
    The packed TCIA download (members ``R01-xxx/<study>/<series>/*.dcm``). ``extract``
    unpacks one patient's CT series and segmentation folders into ``tmp_root`` with
    the layout the DICOM utilities expect.
    """

    def __init__(self, zip_path: Path):
        self.zf = zipfile.ZipFile(zip_path)
        self.members = defaultdict(list)
        for name in self.zf.namelist():
            if not name.endswith("/"):
                self.members[name.split("/", 1)[0]].append(name)
        logger.info(f"DICOM zip: {zip_path} ({len(self.members)} patients)")

    def extract(self, pid: str, info: dict | None, tmp_root: Path) -> str | None:
        names = [name for name in self.members.get(pid, []) if name.count("/") >= 3]
        if not names:
            logger.warning(f"{pid}: not in the DICOM zip")
            return None

        def series_of(member: str) -> str:
            return member.split("/")[2]

        def is_mask(folder_name: str) -> bool:   # 3D Slicer / ePAD masks only (not scouts)
            return any(pattern.search(folder_name) for pattern, _ in MASK_FOLDER_PATTERNS[:2])

        override = override_series_relative_path(pid)
        if override:
            ct_members = [name for name in names if name.startswith(override + "/")]
        elif info is not None:
            # TCIA folder names end with the last 5 digits of the SeriesInstanceUID
            suffix = "-" + str(info["series_uid"])[-5:]
            ct_members = [name for name in names
                          if series_of(name).endswith(suffix) and not is_mask(series_of(name))]
        else:
            ct_members = []
        if not ct_members:   # unknown series: unpack the whole patient and let the tag search find it
            ct_members = names
        wanted = sorted(set(ct_members) | {name for name in names if is_mask(series_of(name))})
        self.zf.extractall(tmp_root / NSCLC_DIR, members=wanted)
        return str(tmp_root)


def load_ct_and_seed(pid: str, dicom_root: str, coord_map: dict):
    """
    Load the patient's CT series and find the seed point.
    Returns (volume_hu (S, H, W) sorted by z, seed (z, row, col) in voxels,
    spacing (z, row, col) in mm, seed source) or None if the CT or the seed is missing.
    """
    loaded = load_ct_seed_and_mask(pid, dicom_root, coord_map)
    return None if loaded is None else loaded[:4]


def load_ct_seed_and_mask(pid: str, dicom_root: str, coord_map: dict):
    """
    As ``load_ct_and_seed``, plus the tumour mask (S, H, W) bool on the CT grid as a
    fifth element (None when the seed comes from the AIM annotation).
    Slices are sorted by ascending z, so the arrays are in SPL order: index 0 grows
    towards superior, rows towards posterior, columns towards the patient's left.
    """
    patient_dir = Path(dicom_root) / NSCLC_DIR / pid
    if not patient_dir.exists():
        logger.warning(f"{pid}: patient folder not found: {patient_dir}")
        return None

    info = coord_map.get(pid)
    override = override_series_relative_path(pid)
    if override and (Path(dicom_root) / NSCLC_DIR / override).is_dir():
        series_dir = Path(dicom_root) / NSCLC_DIR / override
    elif info is not None:
        series_dir = find_series_dir_for_patient(patient_dir, info["series_uid"])
    else:
        series_dir = None
    if series_dir is None:
        logger.warning(f"{pid}: CT series not found")
        return None

    volume, slices, spacing = load_dicom_series(series_dir)
    if volume is None:
        logger.warning(f"{pid}: could not load the CT series {series_dir}")
        return None

    orientation = [float(v) for v in getattr(slices[0], "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])]
    if not np.allclose(orientation, [1, 0, 0, 0, 1, 0], atol=0.05):
        logger.warning(f"{pid}: ImageOrientationPatient is {orientation}, not the standard axial "
                       "orientation — the crop will not be in LPS orientation")

    seed, source, tumour_mask = None, None, None
    mask_file, mask_type = find_mask_file(patient_dir, series_dir)
    if mask_file is not None:
        mask, _ = load_mask_volume(read_mask_file, mask_file, slices)
        if mask is not None and mask.shape == volume.shape and mask.any():
            seed, source = center_of_mass(mask), f"mask:{mask_type}"
            tumour_mask = mask > 0
    if seed is None and info is not None:
        annotated_slice = find_slice_index(slices, info["sop_uid"])
        if annotated_slice is not None:
            seed, source = (float(annotated_slice), info["centroid_row"], info["centroid_col"]), "aim"
    if seed is None:
        logger.warning(f"{pid}: no usable mask and no AIM annotation on this series")
        return None
    return volume, tuple(float(v) for v in seed), (spacing.z, spacing.y, spacing.x), source, tumour_mask


def resample_crop(volume: np.ndarray, seed: tuple, spacing: tuple, out_spacing: tuple,
                  out_size: tuple, order: int = 1, cval: float = HU_AIR) -> np.ndarray:
    """
    Crop of ``out_size`` voxels at ``out_spacing`` mm (both per axis, in the volume's
    axis order) centred on ``seed`` (voxel indices); ``spacing`` is the volume's own
    spacing. Axis ``d`` covers seed + (i − out_size[d] // 2) · out_spacing[d] mm for
    i = 0 … out_size[d] − 1. Interpolation order ``order``, ``cval`` outside the volume.
    """
    voxel_axes = [seed[dim] + (np.arange(out_size[dim], dtype=np.float64) - out_size[dim] // 2)
                  * out_spacing[dim] / spacing[dim] for dim in range(3)]
    grid = np.stack(np.meshgrid(*voxel_axes, indexing="ij"))
    return map_coordinates(volume, grid, order=order, mode="constant", cval=cval)


def crop_1mm(volume_hu: np.ndarray, seed: tuple, spacing: tuple, size: int = CROP_MM) -> np.ndarray:
    """
    ``size``³ crop at 1 mm isotropic spacing centred on ``seed`` (voxel indices),
    linear interpolation, air outside the scan, scaled as FMCIB expects.
    The crop covers seed − size/2 … seed + size/2 − 1 mm, as in FMCIB's seed-based crop.
    """
    hu = resample_crop(volume_hu, seed, spacing, (1.0, 1.0, 1.0), (size, size, size))
    hu = np.maximum(hu, HU_AIR)   # scanner padding outside the field of view (e.g. −2000/−3024)
    return ((hu - HU_AIR) / HU_DIVISOR).astype(np.float32)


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
        out = crop_dir / f"{pid}.npy"
        if pid not in todo:
            continue
        if zipped is not None:
            with tempfile.TemporaryDirectory(dir=tmp_dir, prefix="fmcib_dicom_") as tmp:
                root = zipped.extract(pid, coord_map.get(pid), Path(tmp))
                loaded = load_ct_and_seed(pid, root, coord_map) if root else None
        else:
            loaded = load_ct_and_seed(pid, dicom_root, coord_map)
        if loaded is None:
            failed.append(pid)
            continue
        volume, seed, spacing, source = loaded
        crop = crop_1mm(volume, seed, spacing)
        np.save(out, crop)
        seeds[pid] = {"seed_source": source,
                      "seed_z": seed[0], "seed_row": seed[1], "seed_col": seed[2],
                      "spacing_z": spacing[0], "spacing_row": spacing[1], "spacing_col": spacing[2],
                      "crop_mean": float(crop.mean())}
        logger.info(f"[{i}/{len(patient_ids)}] {pid}: seed from {source} at "
                    f"(z, row, col) = ({seed[0]:.1f}, {seed[1]:.1f}, {seed[2]:.1f}), spacing "
                    f"({spacing[0]:.2f}, {spacing[1]:.2f}, {spacing[2]:.2f}) mm → {out.name}")
    if seeds:
        pd.DataFrame.from_dict(seeds, orient="index").rename_axis("Case ID").sort_index().to_csv(
            seeds_path, float_format="%.4f")
    n_done = sum((crop_dir / f"{pid}.npy").exists() for pid in patient_ids)
    logger.info(f"Crops: {n_done}/{len(patient_ids)} in {crop_dir}"
                + (f" | FAILED: {failed}" if failed else ""))


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: features
# ─────────────────────────────────────────────────────────────────────────────

def download_weights(weights_path: Path) -> None:
    import urllib.request

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = weights_path.with_suffix(".part")
    logger.info(f"Downloading {WEIGHTS_URL} (738 MB) → {weights_path}")
    urllib.request.urlretrieve(WEIGHTS_URL, tmp)
    tmp.rename(weights_path)


def load_fmcib_trunk(weights_path: Path):
    """
    The FMCIB trunk as built by ``fmcib.models.fmcib_model``: monai's 3D ResNet-50
    with one input channel, widen factor 2 and no classification layer, so the
    output is the pooled 4096-d feature vector. Every trunk parameter must be found
    in the checkpoint; otherwise the features would come from random weights.
    """
    import torch

    try:
        from monai.networks.nets import resnet50
    except ImportError:
        logger.error('monai is not installed. Install it with:\n'
                     '    uv pip install --no-deps "monai==1.4.0"\n'
                     "and run this script again (the crops are kept).")
        sys.exit(1)

    trunk = resnet50(pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2,
                     feed_forward=False, bias_downsample=True)
    # The file is a plain checkpoint dict of tensors, so weights_only=True is enough.
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = checkpoint
    for key in ("trunk_state_dict", "state_dict"):
        if isinstance(checkpoint, dict) and key in checkpoint:
            state = checkpoint[key]
            break
    trunk_state = trunk.state_dict()
    matched_state = {}
    for name, tensor in state.items():
        for prefix in ("module.", "backbone.", "trunk."):
            if name.startswith(prefix):
                name = name[len(prefix):]
        if name in trunk_state:
            matched_state[name] = tensor
    missing = sorted(set(trunk_state) - set(matched_state))
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(trunk_state)} trunk parameters are not in "
                           f"{weights_path} (e.g. {missing[:5]}). The checkpoint does not match "
                           "the expected FMCIB architecture.")
    trunk.load_state_dict(matched_state, strict=True)
    logger.info(f"FMCIB trunk: {len(trunk_state)} tensors loaded from {weights_path}")
    return trunk.eval()


def extract_features(patient_ids: list[str], crop_dir: Path, out_csv: Path, weights_path: Path,
                     batch_size: int, device: str, download: bool) -> None:
    import torch

    ids = [pid for pid in patient_ids if (crop_dir / f"{pid}.npy").exists()]
    if not ids:
        logger.error(f"No crops in {crop_dir}")
        sys.exit(1)
    if not weights_path.exists():
        if not download:
            logger.error(f"FMCIB weights not found: {weights_path}\n"
                         f"Run again with --download, or fetch {WEIGHTS_URL} to that path.")
            sys.exit(1)
        download_weights(weights_path)

    model = load_fmcib_trunk(weights_path).to(device)

    batch_features = []
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            crops = np.stack([np.load(crop_dir / f"{pid}.npy") for pid in ids[start:start + batch_size]])
            crops = torch.from_numpy(crops).unsqueeze(1).to(device)   # (B, 1, 50, 50, 50), (z, y, x)
            batch_features.append(model(crops).flatten(1).float().cpu().numpy())
            logger.info(f"Features: {min(start + batch_size, len(ids))}/{len(ids)}")
    features = np.vstack(batch_features)
    if features.shape[1] != FEATURE_DIM:
        raise RuntimeError(f"Expected {FEATURE_DIM} features per patient, got {features.shape[1]}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(features, index=pd.Index(ids, name="Case ID"),
                 columns=[f"fmcib_{j}" for j in range(features.shape[1])]).to_csv(
        out_csv, float_format="%.6g")
    logger.info(f"FMCIB features {features.shape} → {out_csv}")


def modelling_patient_ids(cfg: dict, patient: str | None = None) -> list[str]:
    """R01 patients of the feature CSV, or only ``patient`` (which must be one of them)."""
    dcfg = cfg.get("data", {})
    features_df = pd.read_csv(dcfg.get("ct_features_path", "data/ct_semantic_clinical_features.csv"))
    id_column = dcfg.get("sample_id_col", "Case ID")
    patient_ids = sorted(str(pid) for pid in features_df[id_column] if str(pid).startswith("R01"))
    if patient:
        if patient not in patient_ids:
            logger.error(f"Patient {patient} is not in the feature CSV")
            sys.exit(1)
        patient_ids = [patient]
    return patient_ids


def find_dicom_zip(dicom_root: str, dicom_zip_arg: str | None) -> Path | None:
    """``--dicom-zip`` if given, else the packed download when the patient folders are not unpacked."""
    if dicom_zip_arg:
        return Path(dicom_zip_arg)
    nsclc_dir = Path(dicom_root) / NSCLC_DIR
    if not any(nsclc_dir.glob("R01-*/")) and (nsclc_dir / "R01-xxx.zip").exists():
        return nsclc_dir / "R01-xxx.zip"
    return None


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Precompute FMCIB features of the CT tumours")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--crops-only", action="store_true", help="Step 1 only (monai and weights not needed)")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract existing crops")
    parser.add_argument("--patient", default=None, help="Process a single patient ID (crops only)")
    parser.add_argument("--weights-dir", default="pretrained_models/fmcib",
                        help=f"Folder that holds (or receives) {WEIGHTS_FILE}")
    parser.add_argument("--download", action="store_true",
                        help=f"Fetch {WEIGHTS_FILE} (738 MB) from Zenodo if it is missing")
    parser.add_argument("--dicom-zip", default=None,
                        help="Packed DICOM download; default: <dicom_root>/NSCLC Radiogenomics/"
                             "R01-xxx.zip when the patient folders are not unpacked")
    parser.add_argument("--tmp-dir", default=None,
                        help="Where one patient at a time is unpacked from the zip "
                             "(default: the system temp folder)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(Path(args.config).resolve())
    os.chdir(REPO_ROOT)   # the config's relative paths are relative to the repository root
    icfg = cfg.get("imaging", {})
    crop_dir = Path(icfg.get("fmcib_crop_dir", "data/fmcib_crops"))
    out_csv = Path(icfg.get("fmcib_features", "data/fmcib_features.csv"))

    patient_ids = modelling_patient_ids(cfg, args.patient)
    dicom_zip = find_dicom_zip(icfg["dicom_root"], args.dicom_zip)
    make_crops(patient_ids, icfg["dicom_root"], icfg.get("coords_csv", "data/aim_nodule_coords.csv"),
               crop_dir, args.overwrite, dicom_zip, args.tmp_dir)
    if args.crops_only or args.patient:
        return

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    extract_features(patient_ids, crop_dir, out_csv, Path(args.weights_dir) / WEIGHTS_FILE,
                     args.batch_size, device, args.download)


if __name__ == "__main__":
    main()
