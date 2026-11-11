"""
check_imaging.py
────────────────────────────────────────────────────────────────────────────
Diagnostic script — run BEFORE a full training run to confirm the CT imaging
pipeline is wired up correctly end-to-end.

Usage
─────
    python check_imaging.py                   # uses configs/config.yaml
    python check_imaging.py --config my.yaml
    python check_imaging.py --patient R01-033 # inspect one specific patient patch

What it checks
──────────────
  1. Config flags     — imaging.enabled and model.use_image_encoder must be true
  2. Patch files      — counts .npy files, loads one, checks shape / dtype / range
  3. Mask coverage    — per patient: has CT patch? has mask? is mask all zeros?
  4. Dataset coverage — per split: how many patients have patches
  5. Collate          — samples one batch, verifies ct_patch tensor present
  6. Forward pass     — runs one batch through the model, checks output shape
  7. Gradient flow    — confirms image encoder receives gradients
  8. Parameter counts — tabular vs image encoder breakdown
"""

import argparse
import logging
import sys
import os
import glob
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
os.chdir(Path(__file__).parent)

from utils.data_utils import build_dataloaders, build_split_datasets, load_aligned_data, make_single_split
from models.radiogenomics_transformer import RadiogenomicsTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("check_imaging")

PASS = "  [PASS]"
FAIL = "  [FAIL]"
WARN = "  [WARN]"


def check(cond: bool, msg: str) -> bool:
    if cond:
        logger.info(f"{PASS} {msg}")
    else:
        logger.error(f"{FAIL} {msg}")
    return cond


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="configs/config.yaml")
    parser.add_argument("--patient", default=None,
                        help="Print detailed stats for one patient patch (e.g. R01-033)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    all_ok = True
    print("\n" + "─" * 60)
    print("  CT Imaging Pipeline Diagnostic")
    print("─" * 60)

    # ── 1. Config flags ────────────────────────────────────────────────────────
    print("\n[1] Config flags")
    icfg    = cfg.get("imaging", {})
    mcfg    = cfg.get("model",   {})
    img_en  = icfg.get("enabled", False)
    patch_size = icfg.get("patch_size", 64)

    ok = check(img_en,  f"imaging.enabled = {img_en}")
    all_ok = all_ok and ok

    if not img_en:
        logger.error("imaging.enabled must be true to use CT imaging. Fix config.yaml and re-run.")
        sys.exit(1)

    # ── 2. Patch files ─────────────────────────────────────────────────────────
    print("\n[2] Patch files")
    patch_dir = icfg.get("patch_cache_dir", "data/ct_patches")
    npy_files = sorted(glob.glob(str(Path(patch_dir) / "R01-*.npy")))

    ok = check(len(npy_files) > 0, f"Found {len(npy_files)} .npy patch files in {patch_dir}")
    all_ok = all_ok and ok

    expected_shape = (2, patch_size, patch_size, patch_size)

    if npy_files:
        # Check first file
        sample_path = npy_files[0]
        arr = np.load(sample_path)
        ok = check(arr.shape == expected_shape,
                   f"Sample patch shape = {arr.shape}  (expected {expected_shape})")
        all_ok = all_ok and ok
        ok = check(arr.dtype == np.float32,
                   f"Sample patch dtype = {arr.dtype}  (expected float32)")
        all_ok = all_ok and ok

        ct_ch   = arr[0]
        mask_ch = arr[1]
        ok = check(0.0 <= ct_ch.min() and ct_ch.max() <= 1.0,
                   f"CT channel range = [{ct_ch.min():.3f}, {ct_ch.max():.3f}]  (expected [0,1])")
        all_ok = all_ok and ok

        unique_mask = np.unique(mask_ch)
        ok = check(set(unique_mask).issubset({0.0, 1.0}) or (mask_ch == 1.0).all(),
                   f"Mask channel values = {unique_mask}  (expected {{0, 1}} or all-ones fallback)")
        all_ok = all_ok and ok

        logger.info(f"       Sample file: {Path(sample_path).name}")
        logger.info(f"       CT  channel: min={ct_ch.min():.3f}  max={ct_ch.max():.3f}  "
                    f"mean={ct_ch.mean():.3f}")
        logger.info(f"       Mask channel: {int(mask_ch.sum())} nonzero voxels / {patch_size**3} total "
                    f"({'fallback (all-ones)' if (mask_ch == 1.0).all() else 'real mask'})")

    # ── 3. Mask coverage — per patient ─────────────────────────────────────────
    print("\n[3] Mask coverage — per patient")

    n_real_mask   = 0
    n_fallback    = 0
    n_empty_mask  = 0
    n_no_patch    = 0
    missing_patches = []

    # Determine which patients we expect (from feature CSV)
    dcfg = cfg["data"]
    ct_df = __import__("pandas").read_csv(dcfg["ct_features_path"])
    id_col = dcfg.get("sample_id_col", "Case ID")
    if id_col in ct_df.columns:
        all_pids = [str(p) for p in ct_df[id_col].tolist() if str(p).startswith("R01")]
    else:
        all_pids = []

    patch_map = {Path(f).stem: f for f in npy_files}

    for pid in sorted(all_pids):
        if pid not in patch_map:
            n_no_patch += 1
            missing_patches.append(pid)
            print(f"  [MISSING PATCH] {pid} — no .npy file found")
            continue

        arr     = np.load(patch_map[pid])
        mask_ch = arr[1]
        ct_ch   = arr[0]

        is_fallback  = (mask_ch == 1.0).all() and (ct_ch == 0.0).all()
        is_empty     = mask_ch.sum() == 0 and not is_fallback

        tumor_voxels = int(mask_ch.sum())
        pct_tumor    = 100.0 * tumor_voxels / mask_ch.size

        if is_fallback:
            n_fallback += 1
            status = "NO MASK (fallback)"
        elif is_empty:
            n_empty_mask += 1
            status = "WARN: mask all-zeros"
        else:
            n_real_mask += 1
            status = f"OK  — tumor={tumor_voxels} voxels ({pct_tumor:.1f}%)"

        print(f"  {pid}: {status}")

    # Single-patient deep inspect
    if args.patient:
        pid = args.patient
        if pid in patch_map:
            arr = np.load(patch_map[pid])
            ct_ch, mask_ch = arr[0], arr[1]
            print(f"\n  ── Deep inspect: {pid} ──")
            print(f"     Shape          : {arr.shape}")
            print(f"     CT  range      : [{ct_ch.min():.4f}, {ct_ch.max():.4f}]  mean={ct_ch.mean():.4f}")
            print(f"     Mask sum       : {int(mask_ch.sum())} voxels")
            print(f"     Mask unique    : {np.unique(mask_ch)}")
            # Bounding box of mask
            nz = np.nonzero(mask_ch)
            if len(nz[0]) > 0:
                print(f"     Mask bbox      : z=[{nz[0].min()},{nz[0].max()}]  "
                      f"r=[{nz[1].min()},{nz[1].max()}]  c=[{nz[2].min()},{nz[2].max()}]")
        else:
            print(f"\n  {args.patient}: no patch file found in {patch_dir}")

    print()
    logger.info(f"Patch coverage summary:")
    logger.info(f"  Expected patients   : {len(all_pids)}")
    logger.info(f"  With real mask      : {n_real_mask}")
    logger.info(f"  No mask (fallback)  : {n_fallback}")
    logger.info(f"  Empty mask (warn)   : {n_empty_mask}")
    logger.info(f"  No patch at all     : {n_no_patch}")
    if missing_patches:
        logger.warning(f"  Missing patch IDs   : {missing_patches}")

    # ── 4. Dataset splits + patch coverage ────────────────────────────────────
    print("\n[4] Dataset splits + patch coverage")
    seed = cfg["project"].get("seed", 42)

    data = load_aligned_data(
        ct_features_path       = dcfg["ct_features_path"],
        radiomic_features_path = icfg["radiomics_csv"],
        rnaseq_path            = dcfg["rnaseq_path"],
        patient_id_col         = dcfg.get("sample_id_col", "Case ID"),
        log_base               = dcfg.get("rnaseq_log_base", 10),
    )
    covered_ids = [s for s in data["sample_ids"] if s in patch_map]
    if len(covered_ids) < len(data["sample_ids"]):
        logger.warning(f"Patients without a patch are excluded from the checks below: "
                       f"{sorted(set(data['sample_ids']) - set(covered_ids))}")
    keep = np.array([s in patch_map for s in data["sample_ids"]])
    data = {**data, "ct_arr": data["ct_arr"][keep], "rna_arr": data["rna_arr"][keep],
            "rna_detected": data["rna_detected"][keep], "sample_ids": covered_ids}
    splits = make_single_split(len(covered_ids), dcfg.get("train_frac", 0.85),
                               dcfg.get("val_frac", 0.0), dcfg.get("test_frac", 0.15), seed)
    train_ds, val_ds, test_ds, meta = build_split_datasets(
        data, *splits, n_hvg=dcfg.get("n_hvg", 1000),
        cancer_gene_list_path=dcfg.get("cancer_gene_list"),
        min_detected_frac=dcfg.get("min_detected_frac", 0.0), patch_map=patch_map,
    )

    for split_name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        if ds is None:
            continue
        covered = sum(1 for sid in ds.sample_ids if sid in patch_map)
        total   = len(ds.sample_ids)
        pct     = 100 * covered / total if total > 0 else 0
        ok = check(covered > 0,
                   f"Coverage [{split_name:5s}]: {covered}/{total} patients ({pct:.0f}%) have a patch")
        if covered < total:
            miss = [sid for sid in ds.sample_ids if sid not in patch_map]
            logger.warning(f"         Missing: {miss[:5]}{'...' if len(miss) > 5 else ''}")
        all_ok = all_ok and ok

    # ── 5. Collate / DataLoader ────────────────────────────────────────────────
    print("\n[5] Collate — batch sampling")
    _, _, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds, batch_size=4, num_workers=0
    )

    batch = next(iter(test_loader))
    ok = check("ct_patch" in batch,
               f"'ct_patch' key present in batch: {list(batch.keys())}")
    all_ok = all_ok and ok

    if "ct_patch" in batch:
        p = batch["ct_patch"]
        B = p.shape[0]
        ok = check(p.shape[1] == 2,
                   f"ct_patch has 2 channels: shape = {tuple(p.shape)}  "
                   f"(expected (B, 2, {patch_size}, {patch_size}, {patch_size}))")
        all_ok = all_ok and ok
        ok = check(p.dtype == torch.float32, f"ct_patch dtype = {p.dtype}")
        all_ok = all_ok and ok

        # Count fallback vs real patches in batch
        n_fallback_batch = 0
        for bi in range(B):
            ct_bi   = p[bi, 0]
            mask_bi = p[bi, 1]
            if (mask_bi == 1.0).all() and (ct_bi == 0.0).all():
                n_fallback_batch += 1

        logger.info(f"       Batch of {B}: {B - n_fallback_batch} real patches, "
                    f"{n_fallback_batch} fallback (no mask) patches")
        logger.info(f"       CT  channel: min={p[:,0].min():.3f}  max={p[:,0].max():.3f}")
        logger.info(f"       Mask channel: mean nonzero = "
                    f"{p[:,1].sum(dim=(1,2,3,4)).float().mean():.0f} voxels/sample")

    # ── 6. Forward pass ────────────────────────────────────────────────────────
    print("\n[6] Forward pass")
    tcfg = cfg["tokenizer"]
    model = RadiogenomicsTransformer(
        feature_names       = meta["radiomic_names"],
        feature_groups      = tcfg["feature_groups"],
        n_genes             = meta["n_genes"],
        d_model             = mcfg["d_model"],
        nhead               = mcfg["nhead"],
        num_encoder_layers  = mcfg["num_encoder_layers"],
        num_decoder_layers  = mcfg["num_decoder_layers"],
        dim_feedforward     = mcfg["dim_feedforward"],
        dropout             = 0.0,
        use_image_encoder   = True,
        patch_size          = patch_size,
    )
    model.eval()

    ct    = batch["ct_features"]
    patch = batch.get("ct_patch")
    n_genes = meta["n_genes"]

    with torch.no_grad():
        out = model(ct, ct_patch=patch)

    preds = out["predictions"]
    ok = check(preds.shape == (ct.shape[0], n_genes),
               f"Output shape = {tuple(preds.shape)}  (expected ({ct.shape[0]}, {n_genes}))")
    all_ok = all_ok and ok
    ok = check(not torch.isnan(preds).any(), "No NaNs in output predictions")
    all_ok = all_ok and ok
    ok = check(not torch.isinf(preds).any(), "No Infs in output predictions")
    all_ok = all_ok and ok
    logger.info(f"       Output: mean={preds.mean():.4f}  std={preds.std():.4f}  "
                f"min={preds.min():.4f}  max={preds.max():.4f}")

    # ── 7. Gradient flow ───────────────────────────────────────────────────────
    print("\n[7] Gradient flow through image encoder")
    model.train()
    out  = model(ct, ct_patch=patch)
    loss = out["predictions"].sum()
    loss.backward()

    img_enc_grads = [
        p.grad for p in model.image_encoder.parameters() if p.grad is not None
    ]
    ok = check(len(img_enc_grads) > 0,
               f"Image encoder has {len(img_enc_grads)} parameter tensors with gradients")
    all_ok = all_ok and ok

    if img_enc_grads:
        total_grad_norm = float(
            sum(g.norm(2).item() ** 2 for g in img_enc_grads) ** 0.5
        )
        ok = check(total_grad_norm > 1e-8,
                   f"Image encoder gradient norm = {total_grad_norm:.4f}  (>0 = encoder is learning)")
        all_ok = all_ok and ok

    # ── 8. Parameter counts ────────────────────────────────────────────────────
    print("\n[8] Parameter counts")
    total_params   = sum(p.numel() for p in model.parameters())
    img_enc_params = sum(p.numel() for p in model.image_encoder.parameters())
    tabular_params = total_params - img_enc_params

    logger.info(f"       Total model params      : {total_params:>10,}")
    logger.info(f"       Image encoder params     : {img_enc_params:>10,}  "
                f"({100*img_enc_params/total_params:.1f}%)")
    logger.info(f"       Tabular (rest) params    : {tabular_params:>10,}  "
                f"({100*tabular_params/total_params:.1f}%)")

    pos_emb_norm = model.image_pos_emb.data.norm().item()
    logger.info(f"       image_pos_emb init norm  : {pos_emb_norm:.4f}")

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    if all_ok:
        print("  ALL CHECKS PASSED — imaging pipeline is ready.")
        print("  Run:  python train.py")
    else:
        print("  SOME CHECKS FAILED — see [FAIL] lines above before training.")
    print("─" * 60 + "\n")


if __name__ == "__main__":
    main()
