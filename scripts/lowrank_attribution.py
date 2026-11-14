#!/usr/bin/env python3
"""
Occlusion attribution for a trained low-rank-head run (model.head: lowrank).

The low-rank head has no gene→token attention. Instead, for every fold and token
group, the group's input features of the TEST patients are replaced by the train-set
mean (for the CNN image token: the train-set mean encoder output) and the model is
re-run. The change it causes is

  Δs  (patients × k)  in the standardised scores
  Δy  = (Δs ⊙ scale) @ W  (patients × genes), exact, because the axes W are fixed

Writes to <run>/attribution/:
  token_axis_effect.csv   mean |Δs| per token × axis         (how much a token moves an axis)
  token_gene_effect.csv   mean |Δy| per token × gene          (how much a token moves a gene)
  token_gain.csv          pooled gain over the offset (expression scale, as in residual_gain.txt)
                          with each token occluded, and the
                          drop against the full model (paired patient bootstrap CI):
                          which tokens carry the predictive gain
  axis_gain.csv           the same with one score set to 0 instead of a token occluded:
                          which TCGA axes carry the gain
  axis_top_genes.csv      top positive / negative gene loadings of each axis (fold 0)
  summary.txt

Usage:
  uv run python -m scripts.lowrank_attribution outputs/run_1794508104
"""
from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from models.radiogenomics_transformer import build_transformer_model
from utils.config import REPO_ROOT, load_config, resolve_device, setup_logging
from utils.data.datasets import RadiogenomicsDataset
from utils.evaluation.cross_validation import pooled_gene_r
from utils.experiment import prepare_experiment

BATCH_SIZE = 16
CNN_TOKEN = "ct_patch_cnn"


def iter_fold_datasets(cfg: dict, seed: int):
    """(fold, train_ds, test_ds, meta) of every fold, built exactly as train.py does
    (without augmentation and alignment targets)."""
    experiment = prepare_experiment(cfg, seed)
    for fold, (idx_train, idx_val, idx_test) in enumerate(experiment.splits):
        train_ds, _, test_ds, meta = experiment.fold_datasets(idx_train, idx_val, idx_test,
                                                              for_training=False)
        yield fold, train_ds, test_ds, meta


def stack(dataset: RadiogenomicsDataset, key: str) -> torch.Tensor | None:
    """One item field of every sample, stacked (None if the dataset has no such field)."""
    if key not in dataset[0]:
        return None
    return torch.stack([dataset[i][key] for i in range(len(dataset))])


@torch.no_grad()
def scores_of(model, features: torch.Tensor, patches: torch.Tensor | None, device: str,
              image_embedding_override: torch.Tensor | None = None) -> torch.Tensor:
    """Standardised scores (n, k), optionally with the CNN image embedding replaced."""
    hook = None
    if image_embedding_override is not None:
        hook = model.image_encoder.register_forward_hook(
            lambda module, inputs, output: image_embedding_override.to(output.device).expand_as(output))
    try:
        batch_scores = []
        for start in range(0, len(features), BATCH_SIZE):
            batch_patches = None if patches is None else patches[start:start + BATCH_SIZE].to(device)
            batch_scores.append(
                model(features[start:start + BATCH_SIZE].to(device), batch_patches)["scores"].cpu())
    finally:
        if hook is not None:
            hook.remove()
    return torch.cat(batch_scores)


@dataclass
class FoldScores:
    """Test-set scores of one fold, with every token occluded in turn."""
    fold: int
    gene_names: list[str]
    sample_ids: list[str]
    tokens: list[str]
    axes: np.ndarray                         # W (k, G)
    score_scale: np.ndarray                  # (k,)
    targets: np.ndarray                      # (n, G), scaled
    offsets: np.ndarray                      # (n, G), scaled (0 without residual mode)
    base_scores: torch.Tensor                # (n, k)
    occluded_scores: dict[str, torch.Tensor]  # token → (n, k)
    to_expression_scale: Callable            # the fold's inverse target scaler

    def to_genes(self, scores: torch.Tensor) -> np.ndarray:
        """Scores → (scaled) gene predictions of the low-rank head."""
        return (scores.numpy() * self.score_scale) @ self.axes


def load_run(run_dir: Path) -> dict:
    config_paths = list(run_dir.glob("*.yaml"))
    if len(config_paths) != 1:
        raise SystemExit(f"expected one config .yaml in {run_dir}, found {len(config_paths)}")
    cfg = load_config(config_paths[0])
    if cfg["model"].get("head", "decoder") != "lowrank":
        raise SystemExit("this run does not use model.head: lowrank")
    return cfg


def saved_residual_gain(run_dir: Path) -> float | None:
    """The gain written to residual_gain.txt by train.py (None if absent)."""
    gain_file = run_dir / "residual_gain.txt"
    if not gain_file.exists():
        return None
    match = re.search(r"gain\s*:\s*([+-][\d.]+)", gain_file.read_text())
    return float(match.group(1)) if match else None


def load_fold_model(cfg: dict, meta: dict, fold_dir: Path, device: str):
    model = build_transformer_model(cfg, meta["feature_names"], meta["n_genes"])
    model.set_lowrank_axes(meta["lowrank_axes"], meta["lowrank_score_scale"])
    checkpoint_dir = fold_dir / cfg["training"].get("checkpoint_dir", "checkpoints")
    checkpoint_path = checkpoint_dir / "best_model.pt"
    if not checkpoint_path.exists():
        checkpoint_path = checkpoint_dir / "final_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def occlusion_scores(model, train_ds, test_features, test_patches, device) -> dict[str, torch.Tensor]:
    """Scores with each token's test inputs replaced by the train mean (the CNN token: by the
    train-mean encoder output)."""
    train_features = train_ds.ct_features
    occluded = {}
    for token, columns in zip(model.tokenizer.group_names, model.tokenizer.group_indices):
        features = test_features.clone()
        features[:, columns] = train_features[:, columns].mean(0)
        occluded[token] = scores_of(model, features, test_patches, device)
    if model.use_image_encoder:
        train_patches = stack(train_ds, "ct_patch")
        with torch.no_grad():
            mean_image_embedding = torch.cat([
                model.image_encoder(train_patches[start:start + BATCH_SIZE].to(device)).cpu()
                for start in range(0, len(train_patches), BATCH_SIZE)]).mean(0, keepdim=True)
        occluded[CNN_TOKEN] = scores_of(model, test_features, test_patches, device,
                                        image_embedding_override=mean_image_embedding)
    return occluded


def collect_fold_scores(cfg: dict, run_dir: Path, seed: int, device: str) -> tuple[list[FoldScores], float]:
    """Scores of every fold, and the largest deviation of the reproduced predictions from
    the saved test_predictions.csv."""
    folds, max_deviation = [], 0.0
    for fold, train_ds, test_ds, meta in iter_fold_datasets(cfg, seed):
        fold_dir = run_dir / f"fold_{fold}"
        model = load_fold_model(cfg, meta, fold_dir, device)

        test_features = stack(test_ds, "ct_features")
        test_patches = stack(test_ds, "ct_patch")
        targets = stack(test_ds, "rnaseq").numpy()
        offsets = stack(test_ds, "offset")
        offsets = np.zeros_like(targets) if offsets is None else offsets.numpy()

        fold_scores = FoldScores(
            fold=fold, gene_names=list(meta["gene_names"]), sample_ids=list(test_ds.sample_ids),
            tokens=list(model.tokenizer.group_names) + ([CNN_TOKEN] if model.use_image_encoder else []),
            axes=model.axes.cpu().numpy(), score_scale=model.score_scale.cpu().numpy(),
            targets=targets, offsets=offsets,
            base_scores=scores_of(model, test_features, test_patches, device),
            occluded_scores=occlusion_scores(model, train_ds, test_features, test_patches, device),
            to_expression_scale=meta["expression_scaler"].inverse_transform,
        )

        # reproduction check against the saved test predictions
        saved = pd.read_csv(fold_dir / "test_predictions.csv", index_col="sample_id")
        saved = saved.loc[test_ds.sample_ids, [f"Pred {gene}" for gene in meta["gene_names"]]].to_numpy()
        reproduced = offsets + fold_scores.to_genes(fold_scores.base_scores)
        max_deviation = max(max_deviation, float(np.abs(reproduced - saved).max()))

        folds.append(fold_scores)
        print(f"fold {fold}: {len(test_ds)} test patients, {len(fold_scores.tokens)} tokens, "
              f"k={fold_scores.axes.shape[0]}")
    return folds, max_deviation


def effect_tables(folds: list[FoldScores], genes: list[str], axis_names: list[str]
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean |Δ standardised score| per token × axis and mean |Δ gene prediction| per token × gene."""
    tokens = folds[0].tokens
    token_axis_effect = pd.DataFrame(0.0, index=tokens, columns=axis_names)
    token_gene_effect = pd.DataFrame(0.0, index=tokens, columns=genes)
    n_patients = sum(len(fold.sample_ids) for fold in folds)
    for fold in folds:
        gene_cols = [fold.gene_names.index(gene) for gene in genes]
        for token in tokens:
            delta_scores = fold.occluded_scores[token] - fold.base_scores
            token_axis_effect.loc[token] += delta_scores.abs().sum(0).numpy() / n_patients
            token_gene_effect.loc[token] += np.abs(fold.to_genes(delta_scores)[:, gene_cols]).sum(0) / n_patients
    return token_axis_effect, token_gene_effect


class GainEvaluator:
    """
    Pooled gain over the offset (expression scale, as in residual_gain.txt) of the full
    model and of variants of it (a function fold → scores), with paired patient bootstraps.
    """

    def __init__(self, folds: list[FoldScores], genes: list[str], n_boot: int, seed: int):
        self.folds, self.genes = folds, genes
        full_preds, offsets, self.targets, self.fold_of = self.pool(lambda fold: fold.base_scores)
        rows_by_fold = [np.flatnonzero(self.fold_of == fold) for fold in np.unique(self.fold_of)]
        rng = np.random.default_rng(seed)
        self.bootstraps = [np.concatenate([rng.choice(rows, len(rows)) for rows in rows_by_fold])
                           for _ in range(n_boot)]
        self.r_offset = self.mean_r(offsets)
        self.r_full_boot = np.array([self.mean_r(full_preds, rows) for rows in self.bootstraps])
        self.gain_full = self.mean_r(full_preds) - self.r_offset

    def pool(self, variant: Callable[[FoldScores], torch.Tensor]):
        """Pooled (preds, offsets, targets, fold_of) on the common genes, expression scale."""
        preds, offsets, targets, fold_of = [], [], [], []
        for fold in self.folds:
            gene_cols = [fold.gene_names.index(gene) for gene in self.genes]
            # undo the fold's target scaling before pooling the folds, as residual_gain does
            preds.append(fold.to_expression_scale(fold.offsets + fold.to_genes(variant(fold)))[:, gene_cols])
            offsets.append(fold.to_expression_scale(fold.offsets)[:, gene_cols])
            targets.append(fold.to_expression_scale(fold.targets)[:, gene_cols])
            fold_of += [fold.fold] * len(fold.sample_ids)
        return np.vstack(preds), np.vstack(offsets), np.vstack(targets), np.asarray(fold_of)

    def mean_r(self, preds: np.ndarray, rows=slice(None)) -> float:
        return pooled_gene_r(preds[rows], self.targets[rows], self.fold_of[rows]).mean()

    def gain_table(self, variants: dict[str, Callable], label: str) -> pd.DataFrame:
        rows = []
        for name, variant in variants.items():
            variant_preds = self.pool(variant)[0]
            gain = self.mean_r(variant_preds) - self.r_offset
            drop_boot = self.r_full_boot - np.array(
                [self.mean_r(variant_preds, boot_rows) for boot_rows in self.bootstraps])
            rows.append({label: name, "gain_without": gain,
                         "drop_vs_full": self.gain_full - gain,
                         "drop_ci_low": np.percentile(drop_boot, 2.5),
                         "drop_ci_high": np.percentile(drop_boot, 97.5)})
        return pd.DataFrame(rows).sort_values("drop_vs_full", ascending=False)


def zero_axis(scores: torch.Tensor, axis: int) -> torch.Tensor:
    zeroed = scores.clone()
    zeroed[:, axis] = 0.0
    return zeroed


def axis_top_genes(folds: list[FoldScores], genes: list[str], axis_names: list[str],
                   n_top: int) -> pd.DataFrame:
    """Top positive / negative gene loadings of each axis (fold 0), and how stable each
    axis is across folds (min |cosine| on the common genes; the sign is arbitrary)."""
    first = folds[0]
    abs_cosines = []
    for fold in folds[1:]:
        axes_first = first.axes[:, [first.gene_names.index(gene) for gene in genes]]
        axes_fold = fold.axes[:, [fold.gene_names.index(gene) for gene in genes]]
        abs_cosines.append(np.abs((axes_first * axes_fold).sum(1) / (
            np.linalg.norm(axes_first, axis=1) * np.linalg.norm(axes_fold, axis=1))))
    min_abs_cosine = np.min(abs_cosines, axis=0)
    rows = []
    for axis, axis_name in enumerate(axis_names):
        order = np.argsort(first.axes[axis])
        rows.append({"axis": axis_name, "min_abs_cos_across_folds": min_abs_cosine[axis],
                     "top_positive": " ".join(first.gene_names[i] for i in order[::-1][:n_top]),
                     "top_negative": " ".join(first.gene_names[i] for i in order[:n_top])})
    return pd.DataFrame(rows)


def summary_text(run_dir: Path, residual: bool, folds: list[FoldScores], genes: list[str],
                 max_deviation: float, gain_full: float, token_gain: pd.DataFrame,
                 axis_gain: pd.DataFrame, token_axis_effect: pd.DataFrame,
                 token_gene_effect: pd.DataFrame, top_genes: pd.DataFrame) -> str:
    n_patients = sum(len(fold.sample_ids) for fold in folds)
    lines = [
        f"Occlusion attribution — {run_dir.name} ({'residual' if residual else 'no offset'}, "
        f"{len(folds)} folds, {n_patients} test patients, {len(genes)} genes, "
        f"k={folds[0].axes.shape[0]})",
        f"reproduction of saved predictions: max |diff| {max_deviation:.1e}",
        f"pooled gain of the full model over the offset: {gain_full:+.4f}",
        "",
        "Tokens, by how much of the gain is lost when the token is occluded (train-mean input):",
        token_gain.to_string(index=False, float_format=lambda value: f"{value:+.4f}"),
        "",
        "Mean |Δ standardised score| per token (top 3 axes):",
    ]
    for token in token_axis_effect.index:
        effect = token_axis_effect.loc[token].sort_values(ascending=False)
        lines.append(f"  {token:24s} total {effect.sum():.3f} | " +
                     ", ".join(f"{axis} {value:.3f}" for axis, value in effect.head(3).items()))
    lines += ["", "Axes, by how much of the gain is lost when the score is set to 0:",
              axis_gain.head(8).to_string(index=False, float_format=lambda value: f"{value:+.4f}"), "",
              "Top-loading genes of those axes (fold 0):"]
    top_genes_by_axis = top_genes.set_index("axis")
    for axis in axis_gain["axis"].head(5):
        row = top_genes_by_axis.loc[axis]
        lines.append(f"  {axis} (min |cos| across folds {row.min_abs_cos_across_folds:.2f})")
        lines.append(f"    + {row.top_positive}")
        lines.append(f"    − {row.top_negative}")
    lines += ["", "Genes most moved by each token (mean |Δ expression|, z-scored units):"]
    for token in token_gene_effect.index:
        effect = token_gene_effect.loc[token].sort_values(ascending=False).head(8)
        lines.append(f"  {token:24s} " + ", ".join(f"{gene} {value:.3f}" for gene, value in effect.items()))
    return "\n".join(lines)


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--top-genes", type=int, default=15)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    cfg = load_run(run_dir)
    os.chdir(REPO_ROOT)   # the run's config paths are relative to the repository root
    device = resolve_device(args.device)
    seed = cfg["project"].get("seed", 42)
    residual = (cfg.get("residual") or {}).get("enabled", False)
    out_dir = run_dir / "attribution"
    out_dir.mkdir(exist_ok=True)

    folds, max_deviation = collect_fold_scores(cfg, run_dir, seed, device)
    print(f"max |reproduced − saved prediction| = {max_deviation:.2e}")
    if max_deviation > 1e-3:
        raise SystemExit("predictions do not reproduce the saved run; stopping")

    genes = [gene for gene in folds[0].gene_names if all(gene in fold.gene_names for fold in folds[1:])]
    axis_names = [f"axis{i + 1}" for i in range(folds[0].axes.shape[0])]

    # ── effect sizes ────────────────────────────────────────────────────────
    token_axis_effect, token_gene_effect = effect_tables(folds, genes, axis_names)
    token_axis_effect.to_csv(out_dir / "token_axis_effect.csv", float_format="%.5f")
    token_gene_effect.to_csv(out_dir / "token_gene_effect.csv", float_format="%.5f")

    # ── which tokens / axes carry the gain ──────────────────────────────────
    gains = GainEvaluator(folds, genes, args.n_boot, seed)
    saved_gain = saved_residual_gain(run_dir)
    if saved_gain is not None and abs(gains.gain_full - saved_gain) > 5e-4:
        raise SystemExit(f"full-model gain {gains.gain_full:+.4f} does not match residual_gain.txt "
                         f"({saved_gain:+.4f}); stopping")
    token_gain = gains.gain_table(
        {token: (lambda fold, token=token: fold.occluded_scores[token]) for token in folds[0].tokens},
        "token")
    token_gain.to_csv(out_dir / "token_gain.csv", index=False, float_format="%.5f")
    axis_gain = gains.gain_table(
        {name: (lambda fold, axis=axis: zero_axis(fold.base_scores, axis))
         for axis, name in enumerate(axis_names)},
        "axis")
    axis_gain.to_csv(out_dir / "axis_gain.csv", index=False, float_format="%.5f")

    # ── what the axes are ───────────────────────────────────────────────────
    top_genes = axis_top_genes(folds, genes, axis_names, args.top_genes)
    top_genes.to_csv(out_dir / "axis_top_genes.csv", index=False, float_format="%.4f")

    text = summary_text(run_dir, residual, folds, genes, max_deviation, gains.gain_full, token_gain,
                        axis_gain, token_axis_effect, token_gene_effect, top_genes)
    (out_dir / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
