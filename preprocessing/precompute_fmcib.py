"""
precompute_fmcib.py
─────────────────────────────────────────────────────────────────────────────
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
    python preprocessing/precompute_fmcib.py --crops-only   # step 1 only
    python preprocessing/precompute_fmcib.py --download     # crops, weights, features
    python preprocessing/precompute_fmcib.py                # crops, features (weights present)
    python preprocessing/precompute_fmcib.py --patient R01-033 --overwrite   # one crop, for checking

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
import yaml
from scipy.ndimage import center_of_mass, map_coordinates

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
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

def _override_series_rel(pid: str) -> str | None:
    """Path of the patient's CT series in data/missing_ct_map.py, relative to NSCLC_DIR."""
    from utils.dicom_utils import MISSING_CT_MAP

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
        from utils.dicom_utils import _MASK_FOLDER_PATTERNS

        names = [n for n in self.members.get(pid, []) if n.count("/") >= 3]
        if not names:
            logger.warning(f"{pid}: not in the DICOM zip")
            return None
        series_of = lambda n: n.split("/")[2]
        is_mask = lambda s: any(p.search(s) for p in _MASK_FOLDER_PATTERNS[:2])

        override = _override_series_rel(pid)
        if override:
            ct = [n for n in names if n.startswith(override + "/")]
        elif info is not None:
            # TCIA folder names end with the last 5 digits of the SeriesInstanceUID
            suffix = "-" + str(info["series_uid"])[-5:]
            ct = [n for n in names if series_of(n).endswith(suffix) and not is_mask(series_of(n))]
        else:
            ct = []
        if not ct:   # unknown series: unpack the whole patient and let the tag search find it
            ct = names
        wanted = sorted(set(ct) | {n for n in names if is_mask(series_of(n))})
        out = tmp_root / NSCLC_DIR
        self.zf.extractall(out, members=wanted)
        return str(tmp_root)


def load_ct_and_seed(pid: str, dicom_root: str, coord_map: dict):
    """
    Load the patient's CT series and find the seed point.
    Returns (volume_hu (S, H, W) sorted by z, seed (z, row, col) in voxels,
    spacing (z, row, col) in mm, seed source) or None if the CT or the seed is missing.
    """
    from utils.dicom_utils import (_find_mask_file, _find_series_dir_for_patient,
                                   _find_slice_index, load_dicom_series, load_mask_volume,
                                   read_mask_file)

    patient_dir = Path(dicom_root) / NSCLC_DIR / pid
    if not patient_dir.exists():
        logger.warning(f"{pid}: patient folder not found: {patient_dir}")
        return None

    info = coord_map.get(pid)
    override = _override_series_rel(pid)
    if override and (Path(dicom_root) / NSCLC_DIR / override).is_dir():
        series_dir = Path(dicom_root) / NSCLC_DIR / override
    elif info is not None:
        series_dir = _find_series_dir_for_patient(patient_dir, info["series_uid"])
    else:
        series_dir = None
    if series_dir is None:
        logger.warning(f"{pid}: CT series not found")
        return None

    volume, slices, sp = load_dicom_series(series_dir)
    if volume is None:
        logger.warning(f"{pid}: could not load the CT series {series_dir}")
        return None

    iop = [float(v) for v in getattr(slices[0], "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])]
    if not np.allclose(iop, [1, 0, 0, 0, 1, 0], atol=0.05):
        logger.warning(f"{pid}: ImageOrientationPatient is {iop}, not the standard axial "
                       "orientation — the crop will not be in LPS orientation")

    seed, source = None, None
    mask_file, mask_type = _find_mask_file(patient_dir, series_dir)
    if mask_file is not None:
        mask, _ = load_mask_volume(read_mask_file, mask_file, slices)
        if mask is not None and mask.shape == volume.shape and mask.any():
            seed, source = center_of_mass(mask), f"mask:{mask_type}"
    if seed is None and info is not None:
        z = _find_slice_index(slices, info["sop_uid"])
        if z is not None:
            seed, source = (float(z), info["centroid_row"], info["centroid_col"]), "aim"
    if seed is None:
        logger.warning(f"{pid}: no usable mask and no AIM annotation on this series")
        return None
    return volume, tuple(float(v) for v in seed), (sp.z, sp.y, sp.x), source


def crop_1mm(volume_hu: np.ndarray, seed: tuple, spacing: tuple, size: int = CROP_MM) -> np.ndarray:
    """
    ``size``³ crop at 1 mm isotropic spacing centred on ``seed`` (voxel indices),
    linear interpolation, air outside the scan, scaled as FMCIB expects.
    The crop covers seed − size/2 … seed + size/2 − 1 mm, as in FMCIB's seed-based crop.
    """
    offsets = np.arange(size, dtype=np.float64) - size // 2          # mm from the seed
    axes = [seed[d] + offsets / spacing[d] for d in range(3)]         # voxel coordinates
    grid = np.stack(np.meshgrid(*axes, indexing="ij"))
    hu = map_coordinates(volume_hu, grid, order=1, mode="constant", cval=HU_AIR)
    hu = np.maximum(hu, HU_AIR)   # scanner padding outside the field of view (e.g. −2000/−3024)
    return ((hu - HU_AIR) / HU_DIVISOR).astype(np.float32)


def make_crops(patient_ids: list[str], dicom_root: str, coords_csv: str, crop_dir: Path,
               overwrite: bool, dicom_zip: Path | None = None, tmp_dir: str | None = None) -> None:
    from utils.dicom_utils import build_aim_coord_map

    crop_dir.mkdir(parents=True, exist_ok=True)
    coord_map = build_aim_coord_map(coords_csv)
    seeds_path = crop_dir / "seeds.csv"
    seeds = (pd.read_csv(seeds_path, index_col=0).to_dict("index") if seeds_path.exists() else {})
    todo = [p for p in patient_ids if overwrite or not (crop_dir / f"{p}.npy").exists()]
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
    n_done = sum((crop_dir / f"{p}.npy").exists() for p in patient_ids)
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
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = ckpt
    for key in ("trunk_state_dict", "state_dict"):
        if isinstance(ckpt, dict) and key in ckpt:
            state = ckpt[key]
            break
    own = trunk.state_dict()
    clean = {}
    for k, v in state.items():
        for prefix in ("module.", "backbone.", "trunk."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        if k in own:
            clean[k] = v
    missing = sorted(set(own) - set(clean))
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(own)} trunk parameters are not in "
                           f"{weights_path} (e.g. {missing[:5]}). The checkpoint does not match "
                           "the expected FMCIB architecture.")
    trunk.load_state_dict(clean, strict=True)
    logger.info(f"FMCIB trunk: {len(own)} tensors loaded from {weights_path}")
    return trunk.eval()


def extract_features(patient_ids: list[str], crop_dir: Path, out_csv: Path, weights_path: Path,
                     batch_size: int, device: str, download: bool) -> None:
    import torch

    ids = [p for p in patient_ids if (crop_dir / f"{p}.npy").exists()]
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

    feats = []
    with torch.inference_mode():
        for i in range(0, len(ids), batch_size):
            x = np.stack([np.load(crop_dir / f"{p}.npy") for p in ids[i:i + batch_size]])
            x = torch.from_numpy(x).unsqueeze(1).to(device)        # (B, 1, 50, 50, 50), (z, y, x)
            feats.append(model(x).flatten(1).float().cpu().numpy())
            logger.info(f"Features: {min(i + batch_size, len(ids))}/{len(ids)}")
    feats = np.vstack(feats)
    if feats.shape[1] != FEATURE_DIM:
        raise RuntimeError(f"Expected {FEATURE_DIM} features per patient, got {feats.shape[1]}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feats, index=pd.Index(ids, name="Case ID"),
                 columns=[f"fmcib_{j}" for j in range(feats.shape[1])]).to_csv(
        out_csv, float_format="%.6g")
    logger.info(f"FMCIB features {feats.shape} → {out_csv}")


def main():
    parser = argparse.ArgumentParser(description="Precompute FMCIB features of the CT tumours")
    parser.add_argument("--config", default="configs/config.yaml")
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

    os.chdir(repo_root)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    icfg, dcfg = cfg.get("imaging", {}), cfg.get("data", {})
    crop_dir = Path(icfg.get("fmcib_crop_dir", "data/fmcib_crops"))
    out_csv = Path(icfg.get("fmcib_features", "data/fmcib_features.csv"))

    ct_df = pd.read_csv(dcfg.get("ct_features_path", "data/ct_semantic_clinical_features.csv"))
    id_col = dcfg.get("sample_id_col", "Case ID")
    patient_ids = sorted(str(p) for p in ct_df[id_col] if str(p).startswith("R01"))
    if args.patient:
        if args.patient not in patient_ids:
            logger.error(f"Patient {args.patient} is not in the feature CSV")
            sys.exit(1)
        patient_ids = [args.patient]

    nsclc_dir = Path(icfg["dicom_root"]) / NSCLC_DIR
    dicom_zip = Path(args.dicom_zip) if args.dicom_zip else None
    if dicom_zip is None and not any(nsclc_dir.glob("R01-*/")) and (nsclc_dir / "R01-xxx.zip").exists():
        dicom_zip = nsclc_dir / "R01-xxx.zip"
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
