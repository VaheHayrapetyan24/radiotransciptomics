"""
Diagnostic: run before a training run with imaging.encoder: cnn to confirm the CT patch
pipeline is wired up end to end. The model and the datasets are built exactly as in
train.py (fold 0 of the K-fold split).

Usage
─────
    uv run python -m scripts.check_imaging                    # uses configs/config.yaml
    uv run python -m scripts.check_imaging --config my.yaml
    uv run python -m scripts.check_imaging --patient R01-033  # inspect one patient's patch

Checks
──────
  1. Config        — imaging.enabled and imaging.encoder: cnn
  2. Patch files   — count, shape, dtype and value range of one patch
  3. Mask coverage — per patient: patch present? real mask, fallback or empty?
  4. Datasets      — every patient of each split has a patch
  5. Batch         — a test batch carries a (B, 2, P, P, P) ct_patch
  6. Forward pass  — output shape, no NaN / Inf
  7. Gradients     — the image encoder receives gradients (unless it is frozen)
  8. Parameter counts
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.radiogenomics_transformer import build_transformer_model
from utils.config import DEFAULT_CONFIG, load_experiment_config, setup_logging, uses_cnn_image_token
from utils.data.datasets import build_dataloaders
from utils.experiment import prepare_experiment

logger = logging.getLogger("check_imaging")


class CheckLog:
    """Logs [PASS] / [FAIL] lines and remembers whether everything passed."""

    def __init__(self):
        self.all_ok = True

    def __call__(self, condition: bool, message: str) -> bool:
        if condition:
            logger.info(f"  [PASS] {message}")
        else:
            logger.error(f"  [FAIL] {message}")
        self.all_ok = self.all_ok and condition
        return condition


def is_fallback_patch(patch: np.ndarray) -> bool:
    """Patch written without CT data: an all-ones mask and an all-zero CT channel."""
    return bool((patch[1] == 1.0).all() and (patch[0] == 0.0).all())


def check_patch_files(check: CheckLog, patch_dir: Path, patch_size: int) -> dict[str, str]:
    print("\n[2] Patch files")
    patch_map = {path.stem: str(path) for path in sorted(patch_dir.glob("R01-*.npy"))}
    check(len(patch_map) > 0, f"Found {len(patch_map)} .npy patch files in {patch_dir}")
    if not patch_map:
        return patch_map

    sample_path = next(iter(patch_map.values()))
    patch = np.load(sample_path)
    ct_channel, mask_channel = patch[0], patch[1]
    expected_shape = (2, patch_size, patch_size, patch_size)
    check(patch.shape == expected_shape, f"Sample patch shape = {patch.shape}  (expected {expected_shape})")
    check(patch.dtype == np.float32, f"Sample patch dtype = {patch.dtype}  (expected float32)")
    check(0.0 <= ct_channel.min() and ct_channel.max() <= 1.0,
          f"CT channel range = [{ct_channel.min():.3f}, {ct_channel.max():.3f}]  (expected [0,1])")
    mask_values = np.unique(mask_channel)
    check(set(mask_values).issubset({0.0, 1.0}),
          f"Mask channel values = {mask_values}  (expected {{0, 1}})")
    logger.info(f"       Sample file: {Path(sample_path).name}")
    logger.info(f"       CT  channel: min={ct_channel.min():.3f}  max={ct_channel.max():.3f}  "
                f"mean={ct_channel.mean():.3f}")
    logger.info(f"       Mask channel: {int(mask_channel.sum())} nonzero voxels / {patch_size ** 3} total")
    return patch_map


def check_mask_coverage(cfg: dict, patch_map: dict[str, str]):
    print("\n[3] Mask coverage — per patient")
    data_cfg = cfg["data"]
    features_df = pd.read_csv(data_cfg["ct_features_path"])
    id_column = data_cfg.get("sample_id_col", "Case ID")
    patient_ids = (sorted(str(pid) for pid in features_df[id_column] if str(pid).startswith("R01"))
                   if id_column in features_df.columns else [])

    counts = {"real mask": 0, "fallback": 0, "empty mask": 0, "no patch": 0}
    missing = []
    for patient_id in patient_ids:
        if patient_id not in patch_map:
            counts["no patch"] += 1
            missing.append(patient_id)
            print(f"  [MISSING PATCH] {patient_id} — no .npy file found")
            continue
        patch = np.load(patch_map[patient_id])
        tumour_voxels = int(patch[1].sum())
        if is_fallback_patch(patch):
            counts["fallback"] += 1
            status = "NO MASK (fallback)"
        elif tumour_voxels == 0:
            counts["empty mask"] += 1
            status = "WARN: mask all-zeros"
        else:
            counts["real mask"] += 1
            status = f"OK  — tumor={tumour_voxels} voxels ({100.0 * tumour_voxels / patch[1].size:.1f}%)"
        print(f"  {patient_id}: {status}")

    print()
    logger.info(f"Patch coverage summary: expected patients {len(patient_ids)} | "
                + " | ".join(f"{name} {count}" for name, count in counts.items()))
    if missing:
        logger.warning(f"  Missing patch IDs: {missing}")


def inspect_patient(patient_id: str, patch_map: dict[str, str], patch_dir: Path):
    if patient_id not in patch_map:
        print(f"\n  {patient_id}: no patch file found in {patch_dir}")
        return
    patch = np.load(patch_map[patient_id])
    ct_channel, mask_channel = patch[0], patch[1]
    print(f"\n  ── Deep inspect: {patient_id} ──")
    print(f"     Shape          : {patch.shape}")
    print(f"     CT  range      : [{ct_channel.min():.4f}, {ct_channel.max():.4f}]  "
          f"mean={ct_channel.mean():.4f}")
    print(f"     Mask sum       : {int(mask_channel.sum())} voxels")
    print(f"     Mask unique    : {np.unique(mask_channel)}")
    tumour_voxels = np.nonzero(mask_channel)
    if len(tumour_voxels[0]) > 0:
        print(f"     Mask bbox      : z=[{tumour_voxels[0].min()},{tumour_voxels[0].max()}]  "
              f"r=[{tumour_voxels[1].min()},{tumour_voxels[1].max()}]  "
              f"c=[{tumour_voxels[2].min()},{tumour_voxels[2].max()}]")


def check_batch(check: CheckLog, batch: dict, patch_size: int):
    print("\n[5] Batch")
    if not check("ct_patch" in batch, f"'ct_patch' key present in batch: {list(batch.keys())}"):
        return
    patches = batch["ct_patch"]
    check(patches.shape[1] == 2, f"ct_patch has 2 channels: shape = {tuple(patches.shape)}  "
                                 f"(expected (B, 2, {patch_size}, {patch_size}, {patch_size}))")
    check(patches.dtype == torch.float32, f"ct_patch dtype = {patches.dtype}")
    n_fallback = sum(is_fallback_patch(patch.numpy()) for patch in patches)
    logger.info(f"       Batch of {len(patches)}: {len(patches) - n_fallback} real patches, "
                f"{n_fallback} fallback (no mask) patches")
    logger.info(f"       CT  channel: min={patches[:, 0].min():.3f}  max={patches[:, 0].max():.3f}")
    logger.info(f"       Mask channel: mean nonzero = "
                f"{patches[:, 1].sum(dim=(1, 2, 3, 4)).float().mean():.0f} voxels/sample")


def check_model(check: CheckLog, model, batch: dict, n_genes: int):
    print("\n[6] Forward pass")
    features, patches = batch["ct_features"], batch.get("ct_patch")
    model.eval()
    with torch.no_grad():
        preds = model(features, ct_patch=patches)["predictions"]
    check(preds.shape == (features.shape[0], n_genes),
          f"Output shape = {tuple(preds.shape)}  (expected ({features.shape[0]}, {n_genes}))")
    check(not torch.isnan(preds).any(), "No NaNs in output predictions")
    check(not torch.isinf(preds).any(), "No Infs in output predictions")
    logger.info(f"       Output: mean={preds.mean():.4f}  std={preds.std():.4f}  "
                f"min={preds.min():.4f}  max={preds.max():.4f}")

    print("\n[7] Gradient flow through image encoder")
    if model.freeze_image_encoder:
        logger.info("       Image encoder is frozen (training.freeze_image_encoder: true) — skipped")
        return
    model.train()
    model(features, ct_patch=patches)["predictions"].sum().backward()
    encoder_grads = [param.grad for param in model.image_encoder.parameters() if param.grad is not None]
    check(len(encoder_grads) > 0, f"Image encoder has {len(encoder_grads)} parameter tensors with gradients")
    if encoder_grads:
        grad_norm = float(sum(grad.norm(2).item() ** 2 for grad in encoder_grads) ** 0.5)
        check(grad_norm > 1e-8, f"Image encoder gradient norm = {grad_norm:.4f}  (>0 = encoder is learning)")


def report_parameter_counts(model):
    print("\n[8] Parameter counts")
    total_params = sum(param.numel() for param in model.parameters())
    image_encoder_params = sum(param.numel() for param in model.image_encoder.parameters())
    tabular_params = total_params - image_encoder_params
    logger.info(f"       Total model params      : {total_params:>10,}")
    logger.info(f"       Image encoder params     : {image_encoder_params:>10,}  "
                f"({100 * image_encoder_params / total_params:.1f}%)")
    logger.info(f"       Tabular (rest) params    : {tabular_params:>10,}  "
                f"({100 * tabular_params / total_params:.1f}%)")
    logger.info(f"       image_pos_emb init norm  : {model.image_pos_emb.data.norm().item():.4f}")


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="CT imaging pipeline diagnostic")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--patient", default=None,
                        help="Print detailed stats for one patient patch (e.g. R01-033)")
    args = parser.parse_args()
    cfg, _ = load_experiment_config(args.config)
    check = CheckLog()

    print("\n" + "─" * 60 + "\n  CT Imaging Pipeline Diagnostic\n" + "─" * 60)
    print("\n[1] Config")
    imaging_cfg = cfg.get("imaging", {}) or {}
    if not check(uses_cnn_image_token(cfg), f"imaging.enabled = {imaging_cfg.get('enabled', False)}, "
                                            f"imaging.encoder = {imaging_cfg.get('encoder', 'cnn')}"):
        logger.error("This diagnostic needs imaging.enabled: true and imaging.encoder: cnn.")
        sys.exit(1)

    patch_dir = Path(imaging_cfg["patch_cache_dir"])
    patch_size = imaging_cfg.get("patch_size", 64)
    patch_map = check_patch_files(check, patch_dir, patch_size)
    check_mask_coverage(cfg, patch_map)
    if args.patient:
        inspect_patient(args.patient, patch_map, patch_dir)

    print("\n[4] Datasets (fold 0)")
    experiment = prepare_experiment(cfg, cfg["project"].get("seed", 42))
    train_ds, val_ds, test_ds, meta = experiment.fold_datasets(*experiment.splits[0], for_training=False)
    for split_name, dataset in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        if dataset is not None:
            check(dataset.patch_shape is not None,
                  f"Coverage [{split_name:5s}]: all {len(dataset)} patients have a patch")

    _, _, test_loader = build_dataloaders(train_ds, val_ds, test_ds, batch_size=4, num_workers=0)
    batch = next(iter(test_loader))
    check_batch(check, batch, patch_size)

    model = build_transformer_model(cfg, meta["feature_names"], meta["n_genes"])
    model.load_pretrained(gene_names=meta["gene_names"])
    if model.head == "lowrank":
        model.set_lowrank_axes(meta["lowrank_axes"], meta["lowrank_score_scale"])
    check_model(check, model, batch, meta["n_genes"])
    report_parameter_counts(model)

    print("\n" + "─" * 60)
    if check.all_ok:
        print("  ALL CHECKS PASSED — imaging pipeline is ready.\n  Run:  uv run python train.py")
    else:
        print("  SOME CHECKS FAILED — see [FAIL] lines above before training.")
    print("─" * 60 + "\n")


if __name__ == "__main__":
    main()
