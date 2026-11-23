"""
Main entry point: K-fold training and evaluation of the RadiogenomicsTransformer.

Usage
─────
    uv run python train.py                          # uses configs/config.yaml
    uv run python train.py --config my_config.yaml  # custom config path
    uv run python train.py --device cpu             # override device

Pipeline
  1. Load + validate the config
  2. Experiment setup (utils/experiment.py): data, K-fold splits, CT input, gene
     vocabulary, TCGA axes / clinical offsets, imaging-shuffle control
  3. Per fold: gene selection, imputation and scaling fitted on train; train
       data.val_frac > 0  → validation, best-checkpoint selection, early stopping
       data.val_frac == 0 → fixed number of epochs, final weights are evaluated
  4. Per fold: test predictions, metrics and (decoder head) attention analysis
  5. Pooled out-of-fold significance test and CV summaries
     (utils/evaluation/cross_validation.py); in residual mode also the gain of the
     network over its offset (utils/residual.residual_gain)

Outputs: outputs/run_<timestamp>/ with the config copy, fold_<i>/ per fold,
cv_summary.csv, cv_metrics.txt, cv_per_gene.csv and pooled/.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
import warnings
from pathlib import Path

import pandas as pd
import torch

from models.radiogenomics_transformer import RadiogenomicsTransformer, build_transformer_model
from utils.config import (DEFAULT_CONFIG, load_experiment_config, resolve_device, set_seed,
                          setup_logging)
from utils.data.datasets import RadiogenomicsDataset, build_dataloaders
from utils.evaluation.attention import run_attention_analysis
from utils.evaluation.cross_validation import aggregate_folds, to_expression_scale
from utils.evaluation.metrics import print_and_save_metrics_summary, save_per_gene_and_sample_metrics
from utils.experiment import Experiment, prepare_experiment
from utils.residual import residual_gain
from utils.training.engine import run_epoch
from utils.training.trainer import Trainer, count_trainable_parameters

logger = logging.getLogger("train")
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*does not have a deterministic implementation.*",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the RadiogenomicsTransformer (K-fold CV)")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda/cpu)")
    return parser.parse_args()


def create_run_dir(cfg: dict, config_path: Path) -> Path:
    """outputs/run_<timestamp>/ (or training.output_dir), with a copy of the config."""
    run_dir = Path(cfg["training"].get("output_dir", "outputs")) / f"run_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / config_path.name)
    logger.info(f"Run directory: {run_dir}")
    return run_dir


# ─────────────────────────────────────────────────────────────────────────────
# One fold: train → evaluate on test
# ─────────────────────────────────────────────────────────────────────────────

def save_splits(fold_dir: Path, datasets: dict[str, RadiogenomicsDataset | None]):
    rows = [(sample_id, split) for split, dataset in datasets.items() if dataset is not None
            for sample_id in dataset.sample_ids]
    pd.DataFrame(rows, columns=["sample_id", "split"]).to_csv(fold_dir / "splits.csv", index=False)


def build_fold_model(cfg: dict, meta: dict) -> RadiogenomicsTransformer:
    """The model with its pretrained parts loaded and, for the low-rank head, the fold's axes."""
    model = build_transformer_model(cfg, meta["feature_names"], meta["n_genes"])
    pretrained_info = model.load_pretrained(gene_names=meta["gene_names"])
    if pretrained_info:
        logger.info(f"Pretrained gene decoder loaded: {pretrained_info['n_pretrained_queries']} / "
                    f"{pretrained_info['n_genes']} gene queries initialised from TCGA")
    if model.head == "lowrank":
        model.set_lowrank_axes(meta["lowrank_axes"], meta["lowrank_score_scale"])
        logger.info(f"Low-rank head: {model.axes.shape[0]} fixed gene axes")
    logger.info(f"Model: transformer | trainable params: {count_trainable_parameters(model):,}")
    return model


def train_and_load_checkpoint(model, cfg: dict, train_loader, val_loader, fold_dir: Path,
                              device: str, alignment_weight: float) -> dict:
    """Train, then load the checkpoint to evaluate (best on val, or the final weights).
    With training.two_stage.enabled: stage 1 (alignment, up to the latent bridge) in
    fold_dir/stage1_align, then stage 2 (gene queries, expression loss) in fold_dir/stage2_queries."""
    if (cfg["training"].get("two_stage") or {}).get("enabled", False):
        if alignment_weight <= 0:
            raise ValueError("Two-stage training needs alignment targets: set "
                             "gene_pretraining.checkpoint and alignment_weight > 0")
        model.set_training_stage("align")
        stage1_run = cfg["training"]["two_stage"].get("stage1_from_run")
        if stage1_run:
            load_stage1_checkpoint(model, Path(stage1_run) / fold_dir.name, fold_dir, device)
        else:
            logger.info("Two-stage training — stage 1: alignment loss up to the latent bridge "
                        "(no validation: val patients have no latent targets)")
            _train_stage(model, cfg, train_loader, None, fold_dir / "stage1_align", device,
                         alignment_weight, stage="align")
        model.set_training_stage("queries")
        logger.info(f"Two-stage training — stage 2: gene queries only | trainable params: "
                    f"{count_trainable_parameters(model):,}")
        return _train_stage(model, cfg, train_loader, val_loader, fold_dir / "stage2_queries",
                            device, alignment_weight, stage="queries")
    return _train_stage(model, cfg, train_loader, val_loader, fold_dir, device, alignment_weight)


def load_stage1_checkpoint(model, source_fold_dir: Path, fold_dir: Path, device: str):
    """
    Reuse the stage-1 weights of an earlier two-stage run instead of training stage 1.
    The earlier fold must have the same patient split and the same target genes in the
    same order: stage 1 never changes the gene queries, so the checkpoint's queries must
    equal this model's freshly loaded TCGA queries.
    """
    checkpoint_path = source_fold_dir / "stage1_align" / "checkpoints" / "final_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"No stage-1 checkpoint at {checkpoint_path}")
    if not pd.read_csv(source_fold_dir / "splits.csv").equals(pd.read_csv(fold_dir / "splits.csv")):
        raise ValueError(f"{source_fold_dir} used a different patient split than {fold_dir}")
    state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)["model_state"]
    if not torch.equal(state["gene_queries.weight"], model.gene_queries.weight.detach().cpu()):
        raise ValueError(f"{checkpoint_path} was trained on different target genes")
    model.load_state_dict(state)
    model.to(device)
    logger.info(f"Two-stage training — stage 1 reused from {checkpoint_path}")


def _train_stage(model, cfg: dict, train_loader, val_loader, output_dir: Path, device: str,
                 alignment_weight: float, stage: str = "joint") -> dict:
    trainer = Trainer(model=model, train_loader=train_loader, val_loader=val_loader, cfg=cfg,
                      device=device, output_dir=output_dir, alignment_weight=alignment_weight,
                      stage=stage)
    results = trainer.train()
    checkpoint_path = Path(results["checkpoint"])
    if checkpoint_path.exists():
        checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state"])
        logger.info(f"Loaded {checkpoint_path} (epoch {checkpoint.get('epoch', '?')})")
    else:
        logger.warning("No checkpoint found — evaluating with the current weights")
    model.to(device)
    return {"best_val_score": float(results["best_score"]),
            "epochs_trained": int(results["best_epoch"])}


def save_test_predictions(fold_dir: Path, test_ds: RadiogenomicsDataset, gene_names: list[str],
                          preds, targets):
    """test_predictions.csv (and offset_predictions.csv in residual mode), scaled units."""
    sample_index = pd.Index(test_ds.sample_ids, name="sample_id")
    pd.concat(
        [pd.DataFrame(preds, columns=[f"Pred {gene}" for gene in gene_names]),
         pd.DataFrame(targets, columns=[f"Target {gene}" for gene in gene_names])],
        axis=1,
    ).set_axis(sample_index, axis=0).to_csv(fold_dir / "test_predictions.csv", float_format="%.6f")
    if test_ds.offsets is not None:
        pd.DataFrame(test_ds.offsets.numpy(), columns=[f"Offset {gene}" for gene in gene_names],
                     index=sample_index).to_csv(fold_dir / "offset_predictions.csv", float_format="%.6f")


def run_fold(cfg: dict, train_ds, val_ds, test_ds, meta: dict, fold_dir: Path, device: str,
             seed: int, alignment_weight: float) -> dict:
    """Train one model on (train_ds[, val_ds]) and evaluate it on test_ds."""
    fold_dir.mkdir(parents=True, exist_ok=True)
    save_splits(fold_dir, {"train": train_ds, "val": val_ds, "test": test_ds})

    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"].get("num_workers", 4),
        seed=seed,
        drop_last=cfg["training"].get("drop_last", True),
    )

    model = build_fold_model(cfg, meta)
    train_info = train_and_load_checkpoint(model, cfg, train_loader, val_loader, fold_dir, device,
                                           alignment_weight)

    logger.info("Evaluating on test set...")
    test_epoch = run_epoch(test_loader, model, criterion=None, device=device)
    gene_names = meta["gene_names"]
    save_test_predictions(fold_dir, test_ds, gene_names, test_epoch.preds, test_epoch.targets)
    per_gene_df, test_metrics = save_per_gene_and_sample_metrics(
        fold_dir / "trained_metrics", test_epoch.preds, test_epoch.targets,
        test_ds.sample_ids, gene_names)
    per_gene_df.to_csv(fold_dir / "trained_per_gene.csv", index=False, float_format="%.6f")
    print_and_save_metrics_summary(test_metrics, output_dir=fold_dir, split="test")

    attention_cfg = cfg.get("attention", {}) or {}
    if attention_cfg.get("save_maps", True):
        if model.head == "lowrank":
            logger.info("Attention analysis skipped: the low-rank head has no gene→token attention")
        else:
            logger.info("Running attention interpretability analysis...")
            token_names = list(model.tokenizer.group_names)
            if model.use_image_encoder:
                token_names.append("ct_image")
            run_attention_analysis(
                model=model,
                test_loader=test_loader,
                gene_names=gene_names,
                token_names=token_names,
                per_gene_pearson=test_metrics["per_gene_pearson"],
                output_dir=fold_dir / "attention_maps",
                device=device,
                top_k_radiomic=attention_cfg.get("top_k_radiomic", 10),
                top_k_genes=attention_cfg.get("top_k_genes", 50),
            )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    expression_scaler = meta["expression_scaler"]
    offset_predictions = None
    if test_ds.offsets is not None:
        offset_predictions = to_expression_scale(test_ds.offsets.numpy(), test_epoch.targets,
                                                 expression_scaler, test_ds.sample_ids, gene_names)
    return {
        "test_metrics": test_metrics,
        "per_gene_df": per_gene_df,
        "fold_predictions": to_expression_scale(test_epoch.preds, test_epoch.targets,
                                                expression_scaler, test_ds.sample_ids, gene_names),
        "offset_predictions": offset_predictions,
        **train_info,
    }


def run_folds(experiment: Experiment, run_dir: Path, device: str) -> list[dict]:
    cfg, seed = experiment.cfg, experiment.seed
    n_folds = len(experiment.splits)
    fold_results = []
    for fold, (idx_train, idx_val, idx_test) in enumerate(experiment.splits):
        fold_dir = run_dir / f"fold_{fold}"
        logger.info(f"{'═' * 20} Fold {fold + 1}/{n_folds} → {fold_dir} {'═' * 20}")
        set_seed(seed)  # same initial weights / data order in every fold
        train_ds, val_ds, test_ds, meta = experiment.fold_datasets(idx_train, idx_val, idx_test)
        fold_results.append(run_fold(cfg, train_ds, val_ds, test_ds, meta, fold_dir, device, seed,
                                     experiment.alignment_weight))
    return fold_results


def main():
    setup_logging()
    args = parse_args()
    cfg, config_path = load_experiment_config(args.config)

    device = resolve_device(args.device or cfg["project"].get("device", "cpu"))
    cfg["project"]["device"] = device
    seed = cfg["project"].get("seed", 42)
    set_seed(seed)
    logger.info(f"Device: {device} | Seed: {seed}")

    imaging_cfg = cfg.get("imaging", {}) or {}
    val_frac = cfg["data"].get("val_frac", 0.0)
    logger.info("Pipeline mode: " + ("TABULAR + CT IMAGE" if imaging_cfg.get("enabled") else "TABULAR ONLY"))
    logger.info("Validation: " + (f"on (val_frac={val_frac}) — best checkpoint + early stopping"
                                  if val_frac > 0 else
                                  f"off — training for {cfg['training']['epochs']} epochs"))

    experiment = prepare_experiment(cfg, seed)
    run_dir = create_run_dir(cfg, config_path)
    fold_results = run_folds(experiment, run_dir, device)

    aggregate_folds(fold_results, run_dir, cfg, seed)
    if (cfg.get("residual") or {}).get("enabled", False):
        residual_gain(fold_results, run_dir, cfg, seed)
    logger.info("Done.")


if __name__ == "__main__":
    main()
