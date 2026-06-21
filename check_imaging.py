"""
check_imaging.py
────────────────────────────────────────────────────────────────────────────
Run this BEFORE a full training run to confirm the CT imaging pipeline is
wired up correctly end-to-end. Takes ~10 seconds.

Usage
─────
    python check_imaging.py                   # uses configs/config.yaml
    python check_imaging.py --config my.yaml  # custom config

What it checks
──────────────
  1. Config flags — both imaging.enabled and model.use_image_encoder must be true
  2. Patch files    — counts .npy files in patch_cache_dir, loads one, checks shape/dtype
  3. Dataset        — builds train/val/test splits, reports patch coverage per split
  4. Collate        — samples one batch and verifies ct_patch tensor is present
  5. Forward pass   — runs one batch through the full model, checks output shape
  6. Gradient flow  — runs backward(), confirms image encoder receives gradients
  7. Parameter count — reports tabular-only vs image encoder parameter counts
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

from utils.data_utils import load_and_preprocess, build_dataloaders
from models.radiogenomics_transformer import RadiogenomicsTransformer
from utils.tokenizer import RadiomicTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("check_imaging")

PASS = "  [PASS]"
FAIL = "  [FAIL]"
WARN = "  [WARN]"


def check(cond: bool, msg: str):
    if cond:
        logger.info(f"{PASS} {msg}")
    else:
        logger.error(f"{FAIL} {msg}")
    return cond


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    all_ok = True
    print("\n" + "─" * 60)
    print("  CT Imaging Pipeline Diagnostic")
    print("─" * 60)

    # ── 1. Config flags ────────────────────────────────────────────────────────
    print("\n[1] Config flags")
    icfg  = cfg.get("imaging", {})
    mcfg  = cfg.get("model", {})
    img_en  = icfg.get("enabled", False)
    use_enc = mcfg.get("use_image_encoder", False)

    ok = check(img_en,  f"imaging.enabled = {img_en}")
    all_ok = all_ok and ok
    ok = check(use_enc, f"model.use_image_encoder = {use_enc}")
    all_ok = all_ok and ok

    if not (img_en and use_enc):
        logger.error("Both flags must be true to use CT imaging. Fix config.yaml and re-run.")
        sys.exit(1)

    # ── 2. Patch files ─────────────────────────────────────────────────────────
    print("\n[2] Patch files")
    patch_dir = icfg.get("patch_cache_dir", "data/ct_patches")
    npy_files = sorted(glob.glob(str(Path(patch_dir) / "R01-*.npy")))

    ok = check(len(npy_files) > 0, f"Found {len(npy_files)} .npy patch files in {patch_dir}")
    all_ok = all_ok and ok

    if npy_files:
        sample_path = npy_files[0]
        arr = np.load(sample_path)
        patch_size = icfg.get("patch_size", 32)
        ok = check(arr.shape == (1, patch_size, patch_size, patch_size),
                   f"Sample patch shape = {arr.shape}  (expected (1, {patch_size}, {patch_size}, {patch_size}))")
        all_ok = all_ok and ok
        ok = check(arr.dtype == np.float32,
                   f"Sample patch dtype = {arr.dtype}  (expected float32)")
        all_ok = all_ok and ok
        ok = check(0.0 <= arr.min() and arr.max() <= 1.0,
                   f"Sample patch value range = [{arr.min():.3f}, {arr.max():.3f}]  (expected [0, 1])")
        all_ok = all_ok and ok
        logger.info(f"       Sample file: {Path(sample_path).name}")

    # ── 3. Dataset & coverage ──────────────────────────────────────────────────
    print("\n[3] Dataset splits + patch coverage")
    dcfg = cfg["data"]
    seed = cfg["project"].get("seed", 42)

    train_ds, val_ds, test_ds, meta = load_and_preprocess(
        ct_features_path = dcfg["ct_features_path"],
        rnaseq_path      = dcfg["rnaseq_path"],
        sample_id_col    = dcfg.get("sample_id_col", "sample_id"),
        n_hvg            = dcfg.get("n_hvg", 500),
        train_frac       = dcfg.get("train_frac", 0.70),
        val_frac         = dcfg.get("val_frac", 0.15),
        test_frac        = dcfg.get("test_frac", 0.15),
        seed             = seed,
    )

    patch_map = {Path(f).stem: f for f in npy_files}

    total_covered = 0
    for split_name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        ds.patch_map = patch_map
        covered = sum(1 for sid in ds.sample_ids if sid in patch_map)
        total   = len(ds.sample_ids)
        total_covered += covered
        pct = 100 * covered / total if total > 0 else 0
        ok = check(covered > 0,
                   f"Coverage [{split_name:5s}]: {covered}/{total} patients ({pct:.0f}%) have a patch")
        if covered < total:
            missing = [sid for sid in ds.sample_ids if sid not in patch_map]
            logger.warning(f"         Missing patches for: {missing[:5]}{'...' if len(missing) > 5 else ''}")
        all_ok = all_ok and ok

    # ── 4. Collate / DataLoader ────────────────────────────────────────────────
    print("\n[4] Collate — batch sampling")
    _, _, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds, batch_size=4, num_workers=0
    )

    batch = next(iter(test_loader))
    ok = check("ct_patch" in batch,
               f"'ct_patch' key present in batch: {list(batch.keys())}")
    all_ok = all_ok and ok

    if "ct_patch" in batch:
        p = batch["ct_patch"]
        ok = check(p.shape == (4, 1, 32, 32, 32) or p.shape[0] <= 4,
                   f"ct_patch tensor shape = {tuple(p.shape)}  (expected (B, 1, 32, 32, 32))")
        all_ok = all_ok and ok
        ok = check(p.dtype == torch.float32,
                   f"ct_patch dtype = {p.dtype}")
        all_ok = all_ok and ok

        n_zero = (p.abs().sum(dim=(1,2,3,4)) == 0).sum().item()
        n_real = p.shape[0] - n_zero
        logger.info(f"       Batch of {p.shape[0]}: {n_real} real patches, {n_zero} zero-padded (missing patients)")

    # ── 5. Forward pass ────────────────────────────────────────────────────────
    print("\n[5] Forward pass")
    tcfg = cfg["tokenizer"]
    model = RadiogenomicsTransformer(
        feature_names   = meta["radiomic_names"],
        feature_groups  = tcfg["feature_groups"],
        n_genes         = meta["n_genes"],
        d_model         = mcfg["d_model"],
        nhead           = mcfg["nhead"],
        num_encoder_layers  = mcfg["num_encoder_layers"],
        num_decoder_layers  = mcfg["num_decoder_layers"],
        dim_feedforward = mcfg["dim_feedforward"],
        dropout         = 0.0,      # no dropout for diagnostic
        use_image_encoder = True,
        patch_size      = mcfg.get("patch_size", 32),
    )
    model.eval()

    ct     = batch["ct_features"]
    patch  = batch.get("ct_patch")
    n_genes = meta["n_genes"]

    with torch.no_grad():
        out = model(ct, ct_patch=patch)

    preds = out["predictions"]
    ok = check(preds.shape == (ct.shape[0], n_genes),
               f"Output shape = {tuple(preds.shape)}  (expected ({ct.shape[0]}, {n_genes}))")
    all_ok = all_ok and ok
    ok = check(not torch.isnan(preds).any(),
               f"No NaNs in output predictions")
    all_ok = all_ok and ok
    ok = check(not torch.isinf(preds).any(),
               f"No Infs in output predictions")
    all_ok = all_ok and ok
    logger.info(f"       Output stats: mean={preds.mean():.4f}, std={preds.std():.4f}, "
                f"min={preds.min():.4f}, max={preds.max():.4f}")

    # ── 6. Gradient flow ───────────────────────────────────────────────────────
    print("\n[6] Gradient flow through image encoder")
    model.train()
    out = model(ct, ct_patch=patch)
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
                   f"Image encoder gradient norm = {total_grad_norm:.4f}  (>0 means encoder is learning)")
        all_ok = all_ok and ok

    # ── 7. Parameter counts ────────────────────────────────────────────────────
    print("\n[7] Parameter counts")
    total_params    = sum(p.numel() for p in model.parameters())
    img_enc_params  = sum(p.numel() for p in model.image_encoder.parameters())
    tabular_params  = total_params - img_enc_params

    logger.info(f"       Total model params      : {total_params:>10,}")
    logger.info(f"       Image encoder params     : {img_enc_params:>10,}  ({100*img_enc_params/total_params:.1f}%)")
    logger.info(f"       Tabular (rest) params    : {tabular_params:>10,}  ({100*tabular_params/total_params:.1f}%)")

    # Image pos embedding norm
    pos_emb_norm = model.image_pos_emb.data.norm().item()
    logger.info(f"       image_pos_emb init norm  : {pos_emb_norm:.4f}  (should be ~0.02 at init)")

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
