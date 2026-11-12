"""
train.py
─────────────────────────────────────────────────────────────────────────────
Main entry point for training the RadiogenomicsTransformer (or the CNN baseline).

Usage
─────
    python train.py                          # uses configs/config.yaml
    python train.py --config my_config.yaml  # custom config path
    python train.py --device cpu             # override device
    python train.py --eval_only --ckpt outputs/run_x/checkpoints/final_model.pt

Pipeline
  1. Load + validate config
  2. Load and align data (no fitting)
  3. Per split / fold: gene selection, imputation and scaling fitted on train
  4. Train
       data.val_frac > 0  → validation, best-checkpoint selection, early stopping
       data.val_frac == 0 → fixed number of epochs, final weights are evaluated
  5. Evaluate on the test split. Significance: with a single split, per-gene
     permutation p-values + FDR on that test set; with K-fold CV, the out-of-fold
     predictions of all folds are pooled and every gene is tested once on all
     patients (utils/pooled_eval.py)
  6. Attention analysis (transformer only)

K-fold cross-validation
───────────────────────
Set ``training.kfold: K`` (K >= 2). Each patient is in exactly one test fold;
the rest is split into train/val by train_frac:val_frac. Fold outputs go to
outputs/run_<ts>/fold_<i>/, the per-fold averages to cv_summary.csv,
cv_metrics.txt and cv_per_gene.csv, and the pooled significance test to
outputs/run_<ts>/pooled/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import logging
import os
import random
import shutil
import time
import warnings

import numpy as np
import pandas as pd
import torch
import yaml
from statsmodels.stats.multitest import multipletests

from models.cnn import build_cnn_model
from models.gene_decoder import compute_latent_targets
from models.radiogenomics_transformer import build_transformer_model
from postprocess import postprocess
from save_model_metrics import save_model_metrics
from utils.attention_analysis import run_attention_analysis
from utils.data_utils import (
    build_dataloaders,
    build_split_datasets,
    load_aligned_data,
    make_kfold_splits,
    make_single_split,
    random_flip_rot90,
)
from utils.losses import RadiogenomicsLoss
from utils.metrics import permutation_pvalues, print_and_save_metrics_summary
from utils.pooled_eval import pooled_evaluation, to_expression_scale
from utils.runner import run_epoch
from utils.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*does not have a deterministic implementation.*",
)


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility / config
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# Keys that older configs may still contain; they are ignored now.
DEPRECATED_KEYS = {
    ("data", "use_pca_output"): "not implemented",
    ("data", "pca_components"): "not implemented",
    ("tokenizer", "embed_dim"): "model.d_model is used",
    ("model", "use_image_encoder"): "derived from imaging.enabled",
    ("model", "patch_size"): "derived from imaging.patch_size",
    ("training", "optimizer"): "AdamW is always used",
    ("training", "warmup_steps"): "use training.warmup_frac",
    ("evaluation", "metrics"): "all metrics are always computed",
    ("evaluation", "null_hypothesis"): "replaced by a per-gene permutation test",
    ("attention", "output_dir"): "maps are written to <run>/attention_maps",
}


def validate_config(cfg: dict):
    for (section, key), why in DEPRECATED_KEYS.items():
        if key in (cfg.get(section) or {}):
            logger.warning(f"Config key {section}.{key} is ignored ({why})")

    d = cfg["data"]
    fracs = (d.get("train_frac", 0.85), d.get("val_frac", 0.0), d.get("test_frac", 0.15))
    if any(f < 0 for f in fracs) or abs(sum(fracs) - 1.0) > 1e-6:
        raise ValueError(f"data.train_frac/val_frac/test_frac must be >= 0 and sum to 1, got {fracs}")

    m = cfg["model"]
    if m["d_model"] % m["nhead"]:
        raise ValueError("model.d_model must be divisible by model.nhead")

    model_type = cfg["project"].get("model", "transformer")
    if model_type not in ("transformer", "cnn"):
        raise ValueError(f"project.model must be 'transformer' or 'cnn', got '{model_type}'")
    if model_type == "cnn" and not cfg.get("imaging", {}).get("enabled", False):
        raise ValueError("project.model=cnn requires imaging.enabled=true")

    if int(cfg["training"].get("kfold", 1) or 1) < 1:
        raise ValueError("training.kfold must be >= 1")

    gcfg = cfg.get("gene_pretraining") or {}
    if gcfg.get("checkpoint"):
        if model_type != "transformer":
            raise ValueError("gene_pretraining.checkpoint requires project.model=transformer")
        if not Path(gcfg["checkpoint"]).exists():
            raise FileNotFoundError(f"gene_pretraining.checkpoint not found: {gcfg['checkpoint']} "
                                    "(run pretrain_gene_decoder.py first)")


def shuffle_patch_map(patch_map, seed=0):
    """
    Assign each patient another patient's CT patch (random derangement) — a
    control experiment for how much the imaging actually contributes.
    """
    rng = random.Random(seed)
    keys = sorted(patch_map)
    vals = [patch_map[k] for k in keys]
    perm = list(range(len(keys)))
    while any(i == p for i, p in enumerate(perm)):
        rng.shuffle(perm)
    return {k: vals[perm[i]] for i, k in enumerate(keys)}


# ─────────────────────────────────────────────────────────────────────────────
# Single fold: train → evaluate on test
# ─────────────────────────────────────────────────────────────────────────────

def significance_table(per_gene_df: pd.DataFrame, preds_np, targets_np,
                       gene_names: list[str], cfg: dict, seed: int) -> pd.DataFrame:
    """Add per-gene permutation p-values and FDR-corrected significance.
    ``gene_names`` is the column order of ``preds_np`` / ``targets_np``."""
    ecfg = cfg.get("evaluation", {}) or {}
    n_perm = int(ecfg.get("n_permutations", 1000))
    alpha = float(ecfg.get("alpha", 0.05))
    method = ecfg.get("fdr_method", "fdr_bh")

    _, p = permutation_pvalues(
        preds_np, targets_np, n_permutations=n_perm, seed=seed,
        device=ecfg.get("permutation_device", "auto"),
        stop_exceed=ecfg.get("permutation_stop_exceed", 20),
    )
    p_by_gene = pd.Series(p, index=gene_names)
    df = per_gene_df.copy()
    df["p_value"] = df["gene"].map(p_by_gene).to_numpy()
    reject, p_corr, _, _ = multipletests(df["p_value"], alpha=alpha, method=method)
    df["p_corrected"] = p_corr
    df["significant"] = reject
    return df.sort_values(["significant", "p_value", "pearson_r"],
                          ascending=[False, True, False]).reset_index(drop=True)


def run_fold(
    cfg: dict,
    args: argparse.Namespace,
    train_ds,
    val_ds,
    test_ds,
    meta: dict,
    output_dir: Path,
    device: str,
    seed: int,
    per_fold_significance: bool = True,
) -> dict:
    """Train one model on (train_ds[, val_ds]) and evaluate it on test_ds.
    ``per_fold_significance=False`` (K-fold) skips the per-fold test; the folds
    are tested together on their pooled predictions instead."""
    output_dir.mkdir(parents=True, exist_ok=True)

    split_rows = [(sid, name) for name, ds in (("train", train_ds), ("val", val_ds),
                                               ("test", test_ds)) if ds is not None
                  for sid in ds.sample_ids]
    pd.DataFrame(split_rows, columns=["sample_id", "split"]).to_csv(
        output_dir / "splits.csv", index=False)

    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"].get("num_workers", 4),
        seed=seed,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model_type = cfg["project"].get("model", "transformer")
    if model_type == "transformer":
        model = build_transformer_model(cfg, meta["radiomic_names"], meta["n_genes"])
    else:
        model = build_cnn_model(cfg, meta["n_genes"])
    if model_type == "transformer":
        info = model.load_pretrained(gene_names=meta["gene_names"])
        if info:
            logger.info(f"Pretrained gene decoder loaded: {info['n_pretrained_queries']} / "
                        f"{info['n_genes']} gene queries initialised from TCGA")
    else:
        model.load_pretrained()
    logger.info(f"Model: {model_type} | trainable params: {model.count_parameters():,}")

    # ── Train ─────────────────────────────────────────────────────────────────
    train_info = {"best_val_score": float("nan"), "epochs_trained": -1}
    if not args.eval_only:
        trainer = Trainer(model=model, train_loader=train_loader, val_loader=val_loader,
                          cfg=cfg, device=device, gene_names=meta["gene_names"],
                          output_dir=output_dir)
        results = trainer.train()
        ckpt_path = results["checkpoint"]
        train_info = {"best_val_score": float(results["best_score"]),
                      "epochs_trained": int(results["best_epoch"])}
    else:
        ckpt_path = Path(args.ckpt) if args.ckpt else None

    if ckpt_path is not None and Path(ckpt_path).exists():
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        logger.info(f"Loaded {ckpt_path} (epoch {ckpt.get('epoch', '?')})")
    else:
        logger.warning("No checkpoint found — evaluating with the current weights")

    model = model.to(device)

    # ── Test evaluation ───────────────────────────────────────────────────────
    logger.info("Evaluating on test set...")
    test_results = run_epoch(test_loader, model, RadiogenomicsLoss(), device)
    preds_np, targets_np = test_results.preds_np, test_results.targets_np

    genes = meta["gene_names"]
    pd.concat(
        [pd.DataFrame(preds_np, columns=[f"Pred {g}" for g in genes]),
         pd.DataFrame(targets_np, columns=[f"Target {g}" for g in genes])],
        axis=1,
    ).set_axis(pd.Index(test_ds.sample_ids, name="sample_id"), axis=0).to_csv(
        output_dir / "test_predictions.csv", float_format="%.6f")

    per_gene_df, _, test_metrics = save_model_metrics(
        output_dir=output_dir / "trained_metrics",
        preds_np=preds_np,
        targets_np=targets_np,
        sample_ids=test_ds.sample_ids,
        meta=meta,
    )

    descriptive_sig = None
    if per_fold_significance:
        per_gene_df = significance_table(per_gene_df, preds_np, targets_np, genes, cfg, seed)
        logger.info(
            f"Per-gene significance: raw p<0.05: {(per_gene_df['p_value'] < 0.05).sum()} | "
            f"significant after {cfg.get('evaluation', {}).get('fdr_method', 'fdr_bh')}: "
            f"{int(per_gene_df['significant'].sum())} / {len(per_gene_df)}"
        )
    per_gene_df.to_csv(output_dir / "trained_per_gene.csv", index=False, float_format="%.6f")

    print_and_save_metrics_summary(test_metrics, output_dir=output_dir, split="test")

    if per_fold_significance:
        try:
            descriptive_sig = postprocess(directory=output_dir)
        except Exception as e:  # descriptive extra; never fail the run on it
            logger.warning(f"Descriptive significant-gene metrics failed: {e}")

    # ── Attention analysis ────────────────────────────────────────────────────
    acfg = cfg.get("attention", {}) or {}
    if acfg.get("save_maps", True) and hasattr(model, "tokenizer"):
        logger.info("Running attention interpretability analysis...")
        token_names = [g["name"] for g in model.tokenizer.get_group_info()]
        if model.use_image_encoder:
            token_names.append("ct_image")
        run_attention_analysis(
            model=model,
            test_loader=test_loader,
            gene_names=genes,
            token_names=token_names,
            output_dir=output_dir / "attention_maps",
            device=device,
            top_k_radiomic=acfg.get("top_k_radiomic", 10),
            top_k_genes=acfg.get("top_k_genes", 50),
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "test_metrics": test_metrics,
        "descriptive_sig_metrics": descriptive_sig,
        "per_gene_df": per_gene_df,
        "fold_predictions": to_expression_scale(
            preds_np, targets_np, meta["rnaseq_scaler"], test_ds.sample_ids, genes),
        **train_info,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cross-validation aggregation
# ─────────────────────────────────────────────────────────────────────────────

SCALAR_METRICS = [
    "mse", "rmse", "mae",
    "mean_per_gene_pearson", "median_per_gene_pearson",
    "mean_per_gene_spearman", "median_per_gene_spearman",
    "mean_per_gene_r2",
    "mean_per_sample_pearson", "median_per_sample_pearson",
    "frac_genes_r_pos", "frac_genes_r_gt_05", "n_collapsed_genes",
]


def _mean_std_table(rows: list[dict]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    per_fold = pd.DataFrame(rows).set_index("fold")
    mean = per_fold.mean(numeric_only=True)
    std = per_fold.std(numeric_only=True, ddof=1)
    table = pd.concat([per_fold, mean.to_frame("mean").T, std.to_frame("std").T])
    table.index.name = "fold"
    return table, mean, std


def aggregate_folds(fold_results: list[dict], output_dir: Path, cfg: dict, seed: int) -> dict:
    """Per-fold averages (cv_summary.csv, cv_metrics.txt, cv_per_gene.csv) plus the
    pooled out-of-fold significance test (output_dir/pooled/)."""
    pooled = pooled_evaluation([r["fold_predictions"] for r in fold_results], cfg, seed,
                               output_dir / "pooled")

    rows = []
    for i, r in enumerate(fold_results):
        row = {"fold": i, **{k: r["test_metrics"][k] for k in SCALAR_METRICS}}
        row["best_val_score"] = r["best_val_score"]
        row["epochs_trained"] = r["epochs_trained"]
        rows.append(row)
    summary, mean, std = _mean_std_table(rows)
    summary.to_csv(output_dir / "cv_summary.csv", float_format="%.6f")

    pm = pooled["metrics"]
    lines = ["─" * 60,
             f"  {len(fold_results)}-fold cross-validation — TEST SET (mean ± std over folds)",
             "─" * 60]
    lines += [f"    {c:30s}: {mean[c]:.4f} ± {std[c]:.4f}" for c in mean.index]
    lines += ["─" * 60,
              f"  Pooled out-of-fold (n={len(pm['per_sample_pearson'])}, within-fold centred)",
              "─" * 60,
              f"    {'mean_per_gene_pearson':30s}: {pm['mean_per_gene_pearson']:.4f}",
              f"    {'median_per_gene_pearson':30s}: {pm['median_per_gene_pearson']:.4f}",
              f"    {'frac_genes_r_gt_05':30s}: {pm['frac_genes_r_gt_05']:.4f}",
              f"    {'n_significant_genes':30s}: {pooled['n_significant']} / "
              f"{len(pooled['per_gene_df'])}",
              "─" * 60]
    text = "\n".join(lines)
    logger.info("\n" + text)
    (output_dir / "cv_metrics.txt").write_text(text + "\n")

    per_gene = pd.concat([
        r["per_gene_df"][["gene", "pearson_r", "spearman_r", "r2"]].assign(fold=i)
        for i, r in enumerate(fold_results)
    ])
    per_gene_cv = per_gene.groupby("gene").agg(
        n_folds=("fold", "nunique"),
        pearson_r_mean=("pearson_r", "mean"),
        pearson_r_std=("pearson_r", "std"),
        spearman_r_mean=("spearman_r", "mean"),
        r2_mean=("r2", "mean"),
    )
    pooled_cols = pooled["per_gene_df"].set_index("gene")[
        ["pearson_r", "p_value", "p_corrected", "significant"]].add_prefix("pooled_")
    per_gene_cv = per_gene_cv.join(pooled_cols).sort_values(
        ["pooled_p_value", "pearson_r_mean"], ascending=[True, False], na_position="last")
    per_gene_cv.to_csv(output_dir / "cv_per_gene.csv", float_format="%.6g")

    logger.info(f"CV results saved → {output_dir}/cv_summary.csv, cv_metrics.txt, "
                f"cv_per_gene.csv, pooled/")
    return pooled


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train RadiogenomicsTransformer")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda/cpu)")
    parser.add_argument("--eval_only", action="store_true",
                        help="Skip training, run evaluation + attention analysis only")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path for eval_only mode")
    args = parser.parse_args()
    args.config = str(Path(args.config).resolve())  # before the chdir below

    cfg = load_config(args.config)
    validate_config(cfg)

    device = args.device or cfg["project"].get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"
    cfg["project"]["device"] = device

    seed = cfg["project"].get("seed", 42)
    set_seed(seed)
    logger.info(f"Device: {device} | Seed: {seed}")

    n_folds = int(cfg["training"].get("kfold", 1) or 1)
    if n_folds > 1 and args.eval_only:
        raise ValueError("--eval_only uses a single checkpoint and cannot be combined with "
                         f"training.kfold={n_folds}. Set kfold: 1 for eval-only runs.")

    icfg = cfg.get("imaging", {}) or {}
    dcfg = cfg["data"]
    logger.info("Pipeline mode: " + ("TABULAR + CT IMAGE" if icfg.get("enabled") else "TABULAR ONLY")
                + f" | model: {cfg['project'].get('model', 'transformer')}")

    # Relative paths in the config are relative to the project root
    os.chdir(Path(__file__).resolve().parent)

    train_frac = dcfg.get("train_frac", 0.85)
    val_frac = dcfg.get("val_frac", 0.0)
    test_frac = dcfg.get("test_frac", 0.15)
    logger.info("Validation: " + (f"on (val_frac={val_frac}) — best checkpoint + early stopping"
                                  if val_frac > 0 else
                                  f"off — training for {cfg['training']['epochs']} epochs"))

    # ── Data ──────────────────────────────────────────────────────────────────
    data = load_aligned_data(
        ct_features_path=dcfg["ct_features_path"],
        radiomic_features_path=icfg["radiomics_csv"],
        rnaseq_path=dcfg["rnaseq_path"],
        patient_id_col=dcfg.get("sample_id_col", "Case ID"),
        log_base=dcfg.get("rnaseq_log_base", 10),
    )
    n_samples = len(data["sample_ids"])
    logger.info(f"Dataset: {n_samples} samples | {len(data['radiomic_names'])} features | "
                f"{len(data['gene_names'])} genes before selection")

    if n_folds > 1:
        logger.info(f"{n_folds}-fold cross-validation (test_frac ignored; "
                    f"train:val = {train_frac}:{val_frac})")
        splits = make_kfold_splits(n_samples, n_folds, train_frac, val_frac, seed)
    else:
        splits = [make_single_split(n_samples, train_frac, val_frac, test_frac, seed)]

    # ── Output directory ─────────────────────────────────────────────────────
    output_dir = Path(cfg["training"].get("output_dir", "outputs")) / f"run_{int(time.time())}"
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, output_dir / Path(args.config).name)
    logger.info(f"Run directory: {output_dir}")

    # ── CT patch map ──────────────────────────────────────────────────────────
    patch_map = None
    if icfg.get("enabled", False):
        patch_dir = Path(icfg.get("patch_cache_dir", "data/ct_patches"))
        patch_map = {f.stem: str(f) for f in sorted(patch_dir.glob("R01-*.npy"))}
        if not patch_map:
            raise FileNotFoundError(f"imaging.enabled=true but no patches in {patch_dir}. "
                                    "Run preprocessing/precompute_patches.py first.")
        # patch_map = shuffle_patch_map(patch_map)  # imaging-contribution control
        logger.info(f"CT patch map: {len(patch_map)} patches from {patch_dir}")
    train_transform = random_flip_rot90 if icfg.get("augment_ct_patches", False) else None

    # ── Pretrained gene decoder (TCGA) ────────────────────────────────────────
    gcfg = cfg.get("gene_pretraining") or {}
    gene_ckpt = gcfg.get("checkpoint")
    candidate_genes = None
    if gene_ckpt:
        vocab = torch.load(gene_ckpt, map_location="cpu", weights_only=False)["vocab"]
        logger.info(f"Gene pretraining: {gene_ckpt} | vocabulary {len(vocab)} genes | "
                    f"alignment_weight={gcfg.get('alignment_weight', 0.0)} | "
                    f"freeze_decoder={gcfg.get('freeze_decoder', False)}")
        if gcfg.get("restrict_hvg_to_vocab", True):
            candidate_genes = set(vocab)

    # ── Folds ─────────────────────────────────────────────────────────────────
    fold_results = []
    for fold, (idx_train, idx_val, idx_test) in enumerate(splits):
        fold_dir = output_dir / f"fold_{fold}" if n_folds > 1 else output_dir
        if n_folds > 1:
            logger.info(f"{'═' * 20} Fold {fold + 1}/{n_folds} → {fold_dir} {'═' * 20}")

        set_seed(seed)  # same initial weights / data order in every fold

        train_latents = None
        if gene_ckpt and gcfg.get("alignment_weight", 0.0) > 0:
            train_latents, n_present, n_vocab = compute_latent_targets(
                gene_ckpt, data["rna_arr"], data["gene_names"], idx_train)
            logger.info(f"Alignment targets: RNA-encoder latents {train_latents.shape[1:]} for "
                        f"{len(idx_train)} train patients ({n_present}/{n_vocab} vocab genes present)")

        train_ds, val_ds, test_ds, meta = build_split_datasets(
            data, idx_train, idx_val, idx_test,
            radiomic_scaler=dcfg.get("radiomic_scaler", "robust"),
            rnaseq_scaler=dcfg.get("rnaseq_scaler", "standard"),
            n_hvg=dcfg.get("n_hvg", 2000),
            cancer_gene_list_path=dcfg.get("cancer_gene_list"),
            min_detected_frac=dcfg.get("min_detected_frac", 0.0),
            patch_map=patch_map,
            train_transform=train_transform,
            candidate_genes=candidate_genes,
            train_latents=train_latents,
        )
        fold_results.append(run_fold(cfg, args, train_ds, val_ds, test_ds, meta,
                                     fold_dir, device, seed,
                                     per_fold_significance=(n_folds == 1)))

    if n_folds > 1:
        aggregate_folds(fold_results, output_dir, cfg, seed)
    logger.info("Done.")


if __name__ == "__main__":
    main()
