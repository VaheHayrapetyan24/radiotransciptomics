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
  2. Preprocesses data (load → HVG → scale → split)
  3. Builds tokenizer + model
  4. Trains with early stopping + checkpointing
  5. Evaluates on test set
  6. Runs full attention analysis and saves reports
"""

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

from postprocess import postprocess
from save_model_metrics import get_per_gene_metrics, save_model_metrics
from utils.losses import RadiogenomicsLoss

# ── Add project root to path ──────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from statsmodels.stats.multitest import multipletests

from models.radiogenomics_transformer import RadiogenomicsTransformer
from utils.attention_analysis import run_attention_analysis
from utils.data_utils import build_dataloaders, load_and_preprocess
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
# Model builder
# ─────────────────────────────────────────────────────────────────────────────


def build_model(
    cfg: dict, feature_names: list, n_genes: int
) -> RadiogenomicsTransformer:
    mcfg = cfg["model"]
    tcfg = cfg["tokenizer"]
    icfg = cfg.get("imaging", {})
    use_img = icfg.get("enabled", False) and mcfg.get("use_image_encoder", False)
    model = RadiogenomicsTransformer(
        feature_names=feature_names,
        feature_groups=tcfg["feature_groups"],
        n_genes=n_genes,
        d_model=mcfg["d_model"],
        nhead=mcfg["nhead"],
        num_encoder_layers=mcfg["num_encoder_layers"],
        num_decoder_layers=mcfg["num_decoder_layers"],
        dim_feedforward=mcfg["dim_feedforward"],
        dropout=mcfg["dropout"],
        activation=mcfg.get("activation", "gelu"),
        pos_encoding=mcfg.get("pos_encoding", "learned"),
        use_image_encoder=use_img,
        encoder_state_path=icfg.get("pretrained_encoder", None),
        patch_size=mcfg.get("patch_size", 32),
    )
    return model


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

    train_ds, val_ds, test_ds, meta = load_and_preprocess(
        ct_features_path=dcfg["ct_features_path"],
        radiomic_features_path=icfg_cfg["radiomics_csv"],
        rnaseq_path=dcfg["rnaseq_path"],
        sample_id_col=dcfg.get("sample_id_col", "sample_id"),
        radiomic_scaler=dcfg.get("radiomic_scaler", "robust"),
        rnaseq_scaler=dcfg.get("rnaseq_scaler", "standard"),
        n_hvg=dcfg.get("n_hvg", 2000),
        use_pca_output=dcfg.get("use_pca_output", False),
        pca_components=dcfg.get("pca_components", 128),
        train_frac=dcfg.get("train_frac", 0.70),
        val_frac=dcfg.get("val_frac", 0.15),
        test_frac=dcfg.get("test_frac", 0.15),
        seed=seed,
    )

    logger.info(
        f"Dataset: {meta['n_samples']} samples | "
        f"{meta['n_radiomic']} radiomic features | "
        f"{meta['n_genes']} target genes"
        f"{meta['radiomic_names']} radiomic feature names | "
    )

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

    # Inject patch_map into datasets (they already know their sample_ids)
    if patch_map:
        for ds in (train_ds, val_ds, test_ds):
            ds.patch_map = patch_map
        # test_ds.patch_map = shuffle_patch_map(patch_map)

        # ── Patch coverage report ─────────────────────────────────────────
        for split_name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
            covered = sum(1 for sid in ds.sample_ids if sid in patch_map)
            total = len(ds.sample_ids)
            logger.info(
                f"CT patch coverage [{split_name:5s}]: {covered}/{total} patients "
                f"({100 * covered / total:.0f}%) will receive image token"
            )
    else:
        logger.info(
            "CT patch coverage: no patches loaded — image encoder will receive zero tensors only"
        )

    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds,
        val_ds,
        test_ds,
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"].get("num_workers", 4),
        seed=seed,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    logger.info("Building model...")
    model = build_model(cfg, meta["radiomic_names"], meta["n_genes"])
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

    # ── Train ─────────────────────────────────────────────────────────────────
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

    test_results = None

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

    with open(output_dir / "test_predictions.csv", "w") as f:
        test_preds_actual_df.to_csv(f, index=False, float_format="%.6f")
        f.close()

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
    postprocess(
        directory=output_dir,
    )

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

    logger.info("Done.")


if __name__ == "__main__":
    main()
