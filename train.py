"""
train.py
─────────────────────────────────────────────────────────────────────────────
Main entry point for training the RadiogenomicsTransformer.

Usage
─────
    python train.py                          # uses configs/config.yaml
    python train.py --config my_config.yaml  # custom config path
    python train.py --device cpu             # override device
    python train.py --eval_only --ckpt outputs/checkpoints/best_model.pt

The script:
  1. Loads config
  2. Preprocesses data (load → HVG → split → scale)
  3. Builds tokenizer + model
  4. Trains with early stopping + checkpointing
  5. Evaluates on test set
  6. Runs full attention analysis and saves reports

K-fold cross-validation
───────────────────────
Set ``training.kfold: K`` (K >= 2) in the config. The patients are split into K
disjoint test folds. For each fold the remaining patients are split into
train/val using the train_frac:val_frac ratio from the config; val is used for
early stopping and the best checkpoint is evaluated on the fold's test set.
Each fold is written to outputs/run_<ts>/fold_<i>/ and the averaged results to
outputs/run_<ts>/cv_summary.csv, cv_metrics.txt and cv_per_gene.csv.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from models.cnn import build_cnn_model
from postprocess import postprocess
from save_model_metrics import get_per_gene_metrics, save_model_metrics
from utils.losses import RadiogenomicsLoss

# ── Add project root to path ──────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from statsmodels.stats.multitest import multipletests

from models.radiogenomics_transformer import RadiogenomicsTransformer, build_transformer_model
from utils.attention_analysis import run_attention_analysis
from utils.data_utils import (
    build_dataloaders,
    build_split_datasets,
    load_aligned_data,
    make_kfold_splits,
    make_single_split,
)
from utils.metrics import get_metrics_summary, print_and_save_metrics_summary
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
# Reproducibility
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


# ─────────────────────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────────────────────


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ----

def shuffle_patch_map(patch_map, seed=0):
    """
    Used for shuffling the ct patches in the dataset, to see how much really the imaging plays a 
    role in the predictions.  
    """
    rng = random.Random(seed)
    keys = sorted(patch_map)
    vals = [patch_map[k] for k in keys]

    # random derangement: nobody keeps their own patch
    perm = list(range(len(keys)))
    while any(i == p for i, p in enumerate(perm)):
        rng.shuffle(perm)

    return {k: vals[perm[i]] for i, k in enumerate(keys)}

# ─────────────────────────────────────────────────────────────────────────────
# Single fold: train → early stop on val → evaluate on test
# ─────────────────────────────────────────────────────────────────────────────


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
) -> dict:
    """
    Train one model on (train_ds, val_ds) and evaluate it on test_ds.
    All artifacts are written to ``output_dir``.

    Returns a dict with the test metrics, the per-gene dataframe and training info.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Patch coverage report ─────────────────────────────────────────────────
    if train_ds.patch_map:
        for split_name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
            covered = sum(1 for sid in ds.sample_ids if sid in ds.patch_map)
            total = len(ds.sample_ids)
            logger.info(
                f"CT patch coverage [{split_name:5s}]: {covered}/{total} patients "
                f"({100 * covered / total:.0f}%) will receive image token"
            )
    else:
        logger.info(
            "CT patch coverage: no patches loaded — image encoder will receive zero tensors only"
        )

    # Save which patients ended up in which split (useful to audit CV folds)
    pd.DataFrame(
        [(sid, "train") for sid in train_ds.sample_ids]
        + [(sid, "val") for sid in val_ds.sample_ids]
        + [(sid, "test") for sid in test_ds.sample_ids],
        columns=["sample_id", "split"],
    ).to_csv(output_dir / "splits.csv", index=False)

    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds,
        val_ds,
        test_ds,
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"].get("num_workers", 4),
        seed=seed,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model_type = cfg["project"].get("model", "transformer")

    logger.info(f"Building model: {model_type}")
    if model_type == "transformer":
        model = build_transformer_model(cfg, meta["radiomic_names"], meta["n_genes"])
    else:
        model = build_cnn_model(cfg, meta["n_genes"])

    logger.info(f"Model: {model}")

    # Run the test set on untrained model and save the results
    # In order to get the threshold for Pearson Correlation per Gene

    untrained_per_gene_df = None
    with torch.no_grad():
        test_results = run_epoch(
            loader=test_loader,
            model=model.to(device),
            criterion=RadiogenomicsLoss(),
            device=device,
        )

        untrained_per_gene_df, _, _ = save_model_metrics(
            output_dir=output_dir / "untrained_metrics",
            preds_np=test_results.preds_np,
            targets_np=test_results.targets_np,
            sample_ids=test_ds.sample_ids,
            meta=meta,
        )

    # after null hypothesis load pretrained model if needed
    model.load_pretrained()

    # ── Train ─────────────────────────────────────────────────────────────────
    train_info = {"best_val_pearson": float("nan"), "best_epoch": -1}
    if not args.eval_only:
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            gene_names=meta["gene_names"],
            output_dir=output_dir,
        )
        try:
            results = trainer.train()
            logger.info(f"Training complete: {results}")
        except KeyboardInterrupt:
            logger.warning(
                "Training interrupted by Ctrl+C. Best checkpoint has already been saved. "
                "Proceeding with the best available weights for evaluation."
            )
            results = {
                "best_val_pearson": trainer.best_val_pearson,
                "best_epoch": trainer.best_epoch,
                "history": trainer.history,
            }
            logger.info(f"Interrupted training summary: {results}")

        train_info = {
            "best_val_pearson": float(results["best_val_pearson"]),
            "best_epoch": int(results["best_epoch"]),
        }

        # Load best checkpoint for evaluation
        ckpt_path = (
            output_dir / Path(cfg["training"]["checkpoint_dir"]) / "best_model.pt"
        )
    else:
        ckpt_path = Path(args.ckpt) if args.ckpt else None

    # ── Load best model ───────────────────────────────────────────────────────
    if ckpt_path and ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)  # noqa: S614
        model.load_state_dict(ckpt["model_state"])
        logger.info(
            f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')} "
            f"(val_pearson={ckpt.get('val_pearson', '?'):.4f})"
        )
    else:
        logger.warning("No checkpoint found — evaluating with current (final) weights")

    model = model.to(device)
    model.eval()

    # ── Test evaluation ───────────────────────────────────────────────────────
    logger.info("Evaluating on test set...")

    with torch.no_grad():
        test_results = run_epoch(
            loader=test_loader,
            model=model,
            criterion=RadiogenomicsLoss(),
            device=device,
        )

    preds_np = test_results.preds_np
    targets_np = test_results.targets_np

    test_preds_actual_df = pd.DataFrame(
        [
            [test_ds.sample_ids[i]]
            + [
                x
                for j in range(preds_np.shape[1])
                for x in (preds_np[i, j], targets_np[i, j])
            ]
            for i in range(len(test_ds))
        ],
        columns=(
            ["sample_id"]
            + (
                [
                    x
                    for j in range(preds_np.shape[1])
                    for x in (
                        f"Pred {test_ds.gene_names[j]}",
                        f"Target {test_ds.gene_names[j]}",
                    )
                ]
            )
        ),
    )

    test_preds_actual_df.to_csv(
        output_dir / "test_predictions.csv", index=False, float_format="%.6f"
    )

    trained_per_gene_df, _, test_metrics = save_model_metrics(
        output_dir=output_dir / "trained_metrics",
        preds_np=preds_np,
        targets_np=targets_np,
        sample_ids=test_ds.sample_ids,
        meta=meta,
    )

    rng = np.random.default_rng(seed + 13)
    perm = rng.permutation(targets_np.shape[0])  # one permutation of patient rows
    targets_shuffled = targets_np[perm]

    per_gene_shuffled, _ = get_per_gene_metrics(
        preds_np=preds_np,
        targets_np=targets_shuffled,
        meta=meta,
    )

    null_hypothesis = (
        untrained_per_gene_df
        if cfg["evaluation"]["null_hypothesis"] == "untrained"
        else per_gene_shuffled
    )

    # p value computation
    trained_per_gene_df["p_value"] = trained_per_gene_df.apply(
        lambda row: (
            (null_hypothesis["pearson_r"] >= row["pearson_r"]).sum()
            / len(null_hypothesis)
        ),
        axis=1,
    )

    # holm-sidak correction

    reject, p_corrected, _, _ = multipletests(
        trained_per_gene_df["p_value"], alpha=0.05, method="holm-sidak"
    )

    trained_per_gene_df["significant"] = reject
    trained_per_gene_df["p_corrected"] = p_corrected

    trained_per_gene_df = trained_per_gene_df.sort_values(
        ["significant", "p_value"], ascending=False
    ).reset_index(drop=True)
    trained_per_gene_df.to_csv(
        str(output_dir / "trained_per_gene.csv"), index=False, float_format="%.6f"
    )

    print(f"Trained per-gene metrics saved → {output_dir / 'trained_per_gene.csv'}")
    print(
        f"p values < 0.05 count: {(trained_per_gene_df['p_value'] < 0.05).sum()} / {len(trained_per_gene_df)}"
    )

    print_and_save_metrics_summary(test_metrics, output_dir=output_dir, split="test")

    # calculating useful only gene metrics
    significant_metrics = None
    try:
        significant_metrics = postprocess(directory=output_dir)
    except Exception as e:
        logger.warning(f"Postprocessing (significant genes only) failed: {e}")

    # ── Attention analysis ────────────────────────────────────────────────────
    acfg = cfg.get("attention", {})
    if acfg.get("save_maps", True):
        logger.info("Running attention interpretability analysis...")
        token_names = [g["name"] for g in model.tokenizer.get_group_info()]
        if model.use_image_encoder:
            token_names = token_names + ["ct_image"]
        run_attention_analysis(
            model=model,
            test_loader=test_loader,
            gene_names=meta["gene_names"],
            token_names=token_names,
            output_dir=output_dir / "attention_maps",
            device=device,
            top_k_radiomic=acfg.get("top_k_radiomic", 10),
            top_k_genes=acfg.get("top_k_genes", 50),
        )

    # Free GPU memory before the next fold
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "test_metrics": test_metrics,
        "significant_metrics": significant_metrics,
        "per_gene_df": trained_per_gene_df,
        **train_info,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cross-validation aggregation
# ─────────────────────────────────────────────────────────────────────────────

SCALAR_METRICS = [
    "mse",
    "rmse",
    "mae",
    "mean_per_gene_pearson",
    "median_per_gene_pearson",
    "mean_per_gene_spearman",
    "median_per_gene_spearman",
    "mean_per_gene_r2",
    "mean_per_sample_pearson",
    "median_per_sample_pearson",
    "frac_genes_r_pos",
    "frac_genes_r_gt_05",
    "n_collapsed_genes",
]


def aggregate_folds(fold_results: list[dict], output_dir: Path):
    """Average the per-fold test results and write CV summaries to output_dir."""
    # ── Scalar metrics: one row per fold + mean / std ─────────────────────────
    rows = []
    for i, r in enumerate(fold_results):
        row = {"fold": i}
        row.update({k: r["test_metrics"][k] for k in SCALAR_METRICS})
        row["n_significant_genes"] = int(r["per_gene_df"]["significant"].sum())
        sig = r["significant_metrics"]
        if sig is not None:
            row["sig_mean_per_gene_pearson"] = sig["mean_per_gene_pearson"]
            row["sig_mean_per_sample_pearson"] = sig["mean_per_sample_pearson"]
        row["best_val_pearson"] = r["best_val_pearson"]
        row["best_epoch"] = r["best_epoch"]
        rows.append(row)

    per_fold = pd.DataFrame(rows).set_index("fold")
    mean = per_fold.mean(numeric_only=True)
    std = per_fold.std(numeric_only=True, ddof=1)
    summary = pd.concat([per_fold, mean.to_frame("mean").T, std.to_frame("std").T])
    summary.index.name = "fold"
    summary.to_csv(output_dir / "cv_summary.csv", float_format="%.6f")

    # Human-readable mean ± std, same layout as test_metrics.txt
    lines = [
        "─" * 60,
        f"  {len(fold_results)}-fold cross-validation — TEST SET (mean ± std)",
        "─" * 60,
    ]
    for col in per_fold.columns:
        lines.append(f"    {col:30s}: {mean[col]:.4f} ± {std[col]:.4f}")
    lines.append("─" * 60)
    text = "\n".join(lines)
    logger.info("\n" + text)
    (output_dir / "cv_metrics.txt").write_text(text + "\n")

    # ── Per-gene metrics averaged across folds ────────────────────────────────
    per_gene = pd.concat(
        [
            r["per_gene_df"][["gene", "pearson_r", "spearman_r", "r2", "significant"]]
            .assign(fold=i)
            for i, r in enumerate(fold_results)
        ]
    )
    per_gene_cv = per_gene.groupby("gene").agg(
        pearson_r_mean=("pearson_r", "mean"),
        pearson_r_std=("pearson_r", "std"),
        spearman_r_mean=("spearman_r", "mean"),
        r2_mean=("r2", "mean"),
        n_folds_significant=("significant", "sum"),
    )
    per_gene_cv = per_gene_cv.sort_values("pearson_r_mean", ascending=False)
    per_gene_cv.to_csv(output_dir / "cv_per_gene.csv", float_format="%.6f")

    logger.info(f"CV results saved → {output_dir}/cv_summary.csv, cv_metrics.txt, cv_per_gene.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Train RadiogenomicsTransformer")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--device", type=str, default=None, help="Override device (cuda/cpu)"
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Skip training, run evaluation + attention analysis only",
    )
    parser.add_argument(
        "--ckpt", type=str, default=None, help="Checkpoint path for eval_only mode"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Device override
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
        raise ValueError(
            "--eval_only uses a single checkpoint and cannot be combined with "
            f"training.kfold={n_folds}. Set kfold: 1 for eval-only runs."
        )

    # ── Pipeline mode banner ─────────────────────────────────────────────────
    icfg_cfg = cfg.get("imaging", {})
    mcfg_check = cfg.get("model", {})
    _img_en = icfg_cfg.get("enabled", False)
    _use_enc = mcfg_check.get("use_image_encoder", False)
    if _img_en and _use_enc:
        logger.info(
            "Pipeline mode : TABULAR + CT IMAGE (imaging.enabled=true, use_image_encoder=true)"
        )
    elif _img_en and not _use_enc:
        logger.warning(
            "Pipeline mode : imaging.enabled=true BUT use_image_encoder=false — patches loaded but NOT fed to model"
        )
    elif not _img_en and _use_enc:
        logger.warning(
            "Pipeline mode : use_image_encoder=true BUT imaging.enabled=false — image encoder built but will receive no patches"
        )
    else:
        logger.info(
            "Pipeline mode : TABULAR ONLY (imaging.enabled=false, use_image_encoder=false)"
        )

    # ── Data ──────────────────────────────────────────────────────────────────
    dcfg = cfg["data"]
    logger.info("Loading and preprocessing data...")

    # Change working directory to project root for relative paths in config
    os.chdir(Path(__file__).parent)

    train_frac = dcfg.get("train_frac", 0.70)
    val_frac = dcfg.get("val_frac", 0.15)
    test_frac = dcfg.get("test_frac", 0.15)
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, \
        "train/val/test fractions must sum to 1.0"

    data = load_aligned_data(
        ct_features_path=dcfg["ct_features_path"],
        radiomic_features_path=icfg_cfg["radiomics_csv"],
        rnaseq_path=dcfg["rnaseq_path"],
        patient_id_col=dcfg.get("sample_id_col", "sample_id"),
        n_hvg=dcfg.get("n_hvg", 2000),
    )
    n_samples = len(data["sample_ids"])

    logger.info(
        f"Dataset: {n_samples} samples | "
        f"{len(data['radiomic_names'])} radiomic features | "
        f"{len(data['gene_names'])} target genes"
        f"{data['radiomic_names']} radiomic feature names | "
    )

    # ── Splits ────────────────────────────────────────────────────────────────
    if n_folds > 1:
        logger.info(
            f"Running {n_folds}-fold cross-validation (test fold ≈ 1/{n_folds} of data; "
            f"test_frac={test_frac} is ignored, train:val ratio = {train_frac}:{val_frac})"
        )
        splits = make_kfold_splits(n_samples, n_folds, train_frac, val_frac, seed)
    else:
        splits = [make_single_split(n_samples, train_frac, val_frac, test_frac, seed)]

    # ── Output directory ─────────────────────────────────────────────────────
    ts_int = int(time.time())

    output_dir = Path(cfg["training"].get("output_dir", "outputs")) / f"run_{ts_int}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save a copy of the config used for this run into the output directory
    try:
        cfg_path = Path(args.config)
        dest_cfg = output_dir / cfg_path.name
        if cfg_path.exists():
            shutil.copy2(str(cfg_path), str(dest_cfg))
        else:
            # Fallback: dump the loaded config dict to a file
            with open(dest_cfg, "w") as f:
                yaml.safe_dump(cfg, f)
        logger.info(f"Config saved → {dest_cfg}")
    except Exception as e:
        logger.warning(f"Could not save config to output dir: {e}")

    # ── Optional CT patch map ─────────────────────────────────────────────
    icfg = cfg.get("imaging", {})
    patch_map = None
    if icfg.get("enabled", False):
        patch_cache = icfg.get("patch_cache_dir", "data/ct_patches")
        import glob as _glob
        from pathlib import Path as _Path

        npy_files = _glob.glob(str(_Path(patch_cache) / "R01-*.npy"))
        if npy_files:
            patch_map = {_Path(f).stem: f for f in npy_files}
            # patch_map = shuffle_patch_map(patch_map=patch_map)
            logger.info(
                f"CT patch map loaded: {len(patch_map)} patches from {patch_cache}"
            )
        else:
            logger.warning(
                f"imaging.enabled=true but no .npy patches found in {patch_cache}.\n"
                "Run:  python precompute_patches.py   first."
            )

    # ── Run each fold ─────────────────────────────────────────────────────────
    fold_results = []
    for fold, (idx_train, idx_val, idx_test) in enumerate(splits):
        fold_dir = output_dir / f"fold_{fold}" if n_folds > 1 else output_dir
        if n_folds > 1:
            logger.info(f"{'═' * 20} Fold {fold + 1}/{n_folds} → {fold_dir} {'═' * 20}")

        # Same initial weights / data order in every fold
        set_seed(seed)

        train_ds, val_ds, test_ds, meta = build_split_datasets(
            data,
            idx_train,
            idx_val,
            idx_test,
            radiomic_scaler=dcfg.get("radiomic_scaler", "robust"),
            rnaseq_scaler=dcfg.get("rnaseq_scaler", "standard"),
            patch_map=patch_map,
        )
        # test_ds.patch_map = shuffle_patch_map(patch_map)

        fold_results.append(
            run_fold(
                cfg=cfg,
                args=args,
                train_ds=train_ds,
                val_ds=val_ds,
                test_ds=test_ds,
                meta=meta,
                output_dir=fold_dir,
                device=device,
                seed=seed,
            )
        )

    if n_folds > 1:
        aggregate_folds(fold_results, output_dir)

    logger.info("Done.")


if __name__ == "__main__":
    main()
