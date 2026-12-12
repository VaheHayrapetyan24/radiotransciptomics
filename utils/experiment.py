"""
Experiment setup shared by train.py and scripts/lowrank_attribution.py (and, in part,
scripts/baseline.py and scripts/check_imaging.py): everything between the config and the
per-fold datasets.

``prepare_experiment(cfg, seed)``
  1. loads and aligns the tabular data, makes the K-fold splits
  2. loads the CT input: patch files for the CNN encoder, or FMCIB features
  3. reads the pretrained gene vocabulary and decides the alignment-loss weight
  4. with residual mode or the low-rank head: TCGA gene axes and the per-fold
     axes/offset function (utils/residual.py)
  5. applies the imaging-shuffle control
and returns an ``Experiment`` whose ``fold_datasets`` builds each fold's datasets.

Note: steps 4 and 2 change ``cfg["tokenizer"]["feature_groups"]`` in place (clinical
groups disabled for ``residual.network_inputs: imaging`` or not listed in
``residual.network_groups``, the FMCIB group appended),
because the model is built from those groups.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from models.gene_decoder import compute_latent_targets
from utils.config import foundation_features_path, uses_fmcib_features
from utils.data.controls import shuffle_imaging
from utils.data.datasets import build_split_datasets, random_flip_rot90
from utils.data.fmcib import FMCIB_GROUP, add_fmcib_components, fmcib_names, load_fmcib_features
from utils.data.loading import load_aligned_data
from utils.data.splits import Split, make_kfold_splits
from utils.data.tcga import TCGAAxes
from utils.residual import feature_idx, make_fold_axes_fn

logger = logging.getLogger(__name__)


def load_tabular_data(cfg: dict) -> dict:
    """``load_aligned_data`` with the paths and options of ``cfg``."""
    data_cfg, imaging_cfg = cfg["data"], cfg.get("imaging", {}) or {}
    return load_aligned_data(
        ct_features_path=data_cfg["ct_features_path"],
        radiomic_features_path=imaging_cfg["radiomics_csv"],
        rnaseq_path=data_cfg["rnaseq_path"],
        patient_id_col=data_cfg.get("sample_id_col", "Case ID"),
        log_base=data_cfg.get("rnaseq_log_base", 10),
    )


def make_splits(cfg: dict, n_samples: int, seed: int) -> list[Split]:
    data_cfg = cfg["data"]
    return make_kfold_splits(n_samples, int(cfg["training"]["kfold"]),
                             data_cfg.get("train_frac", 0.85), data_cfg.get("val_frac", 0.0), seed)


def load_patch_map(imaging_cfg: dict) -> dict[str, str]:
    """{patient_id: .npy path} of the precomputed CT patches."""
    patch_dir = Path(imaging_cfg["patch_cache_dir"])
    patch_map = {path.stem: str(path) for path in sorted(patch_dir.glob("R01-*.npy"))}
    if not patch_map:
        raise FileNotFoundError(f"imaging.enabled=true but no patches in {patch_dir}. "
                                "Run scripts/preprocessing/precompute_patches.py first.")
    return patch_map


def pretrained_vocabulary(cfg: dict) -> list[str] | None:
    """Gene vocabulary of the gene_pretraining checkpoint (None without a checkpoint)."""
    checkpoint = (cfg.get("gene_pretraining") or {}).get("checkpoint")
    if not checkpoint:
        return None
    return torch.load(checkpoint, map_location="cpu", weights_only=False)["vocab"]


def alignment_loss_weight(cfg: dict) -> float:
    """
    Weight of the latent alignment loss. Its targets are RNA-encoder latents of the FULL
    expression; in residual mode the network should only add what the offset misses, so
    there the loss is off unless residual.alignment_weight turns it on. The low-rank head
    has no decoder latents to align.
    """
    pretrain_cfg = cfg.get("gene_pretraining") or {}
    residual_cfg = cfg.get("residual") or {}
    if not pretrain_cfg.get("checkpoint") or cfg["model"].get("head", "decoder") == "lowrank":
        return 0.0
    if residual_cfg.get("enabled", False):
        weight = float(residual_cfg.get("alignment_weight", 0.0))
        if weight == 0 and pretrain_cfg.get("alignment_weight", 0.0) > 0:
            logger.warning("Residual mode: the alignment loss is OFF "
                           f"(gene_pretraining.alignment_weight={pretrain_cfg['alignment_weight']} "
                           "is ignored; set residual.alignment_weight to use it)")
        return weight
    return float(pretrain_cfg.get("alignment_weight", 0.0))


@dataclass
class Experiment:
    cfg: dict
    seed: int
    data: dict                       # see utils/data/loading.load_aligned_data (+ "fmcib")
    splits: list[Split]
    patch_map: dict[str, str] | None
    candidate_genes: set | None      # genes the per-fold selection may pick from
    fold_axes_fn: Callable[[dict], dict] | None
    alignment_weight: float
    n_fmcib_components: int | None   # None when the CT does not enter as FMCIB / CT-FM features;
                                     # 0: all features, no PCA

    def fold_datasets(self, idx_train: np.ndarray, idx_val: np.ndarray, idx_test: np.ndarray,
                      for_training: bool = True):
        """
        (train_ds, val_ds, test_ds, meta) of one fold. ``for_training`` adds the patch
        augmentation (imaging.augment_ct_patches) and the alignment-loss targets.
        """
        data_cfg, imaging_cfg = self.cfg["data"], self.cfg.get("imaging", {}) or {}
        checkpoint = (self.cfg.get("gene_pretraining") or {}).get("checkpoint")

        train_latents = None
        if for_training and checkpoint and self.alignment_weight > 0:
            train_latents, n_present, vocab_size = compute_latent_targets(
                checkpoint, self.data["expression"], self.data["gene_names"], idx_train)
            logger.info(f"Alignment targets: RNA-encoder latents {train_latents.shape[1:]} for "
                        f"{len(idx_train)} train patients ({n_present}/{vocab_size} vocab genes "
                        f"present)")

        # the z-score (and PCA) of the FMCIB / CT-FM features is fitted on this fold's train patients
        fold_data = (add_fmcib_components(self.data, idx_train, self.n_fmcib_components)
                     if self.n_fmcib_components is not None else self.data)

        augment = for_training and imaging_cfg.get("augment_ct_patches", False)
        return build_split_datasets(
            fold_data, idx_train, idx_val, idx_test,
            radiomic_scaler=data_cfg.get("radiomic_scaler", "robust"),
            rnaseq_scaler=data_cfg.get("rnaseq_scaler", "standard"),
            n_hvg=data_cfg.get("n_hvg", 2000),
            cancer_gene_list_path=data_cfg.get("cancer_gene_list"),
            min_detected_frac=data_cfg.get("min_detected_frac", 0.0),
            patch_map=self.patch_map,
            train_transform=random_flip_rot90 if augment else None,
            candidate_genes=self.candidate_genes,
            train_latents=train_latents,
            fold_axes_fn=self.fold_axes_fn,
        )


def prepare_experiment(cfg: dict, seed: int) -> Experiment:
    data_cfg = cfg["data"]
    imaging_cfg = cfg.get("imaging", {}) or {}
    pretrain_cfg = cfg.get("gene_pretraining") or {}
    residual_cfg = cfg.get("residual") or {}
    residual_enabled = residual_cfg.get("enabled", False)
    lowrank_head = cfg["model"].get("head", "decoder") == "lowrank"

    # ── Data and splits ───────────────────────────────────────────────────────
    data = load_tabular_data(cfg)
    logger.info(f"Dataset: {len(data['sample_ids'])} samples | {len(data['feature_names'])} "
                f"features | {len(data['gene_names'])} genes before selection")
    logger.info(f"{cfg['training']['kfold']}-fold cross-validation (test_frac ignored; train:val = "
                f"{data_cfg.get('train_frac', 0.85)}:{data_cfg.get('val_frac', 0.0)})")
    splits = make_splits(cfg, len(data["sample_ids"]), seed)

    # ── CT input: patches for the CNN encoder, or precomputed foundation-model ──
    # ── features (FMCIB or CT-FM; both go through the same per-fold PCA)       ──
    patch_map = None
    use_fmcib = uses_fmcib_features(cfg)
    if use_fmcib:
        features_path = foundation_features_path(cfg)
        data["fmcib"] = load_fmcib_features(features_path, data["sample_ids"])
        logger.info(f"{imaging_cfg['encoder'].upper()} features: {data['fmcib'].shape[1]} per "
                    f"patient from {features_path} → "
                    + (f"{int(imaging_cfg.get('fmcib_pca', 16))} principal components per fold "
                       "(fitted on train)" if int(imaging_cfg.get('fmcib_pca', 16)) > 0 else
                       "all of them, z-scored per fold, no PCA"))
    elif imaging_cfg.get("enabled", False):
        patch_map = load_patch_map(imaging_cfg)
        logger.info(f"CT patch map: {len(patch_map)} patches from {imaging_cfg['patch_cache_dir']}")

    # ── Pretrained gene decoder (TCGA) ────────────────────────────────────────
    alignment_weight = alignment_loss_weight(cfg)
    candidate_genes = None
    vocabulary = pretrained_vocabulary(cfg)
    if vocabulary is not None:
        logger.info(f"Gene pretraining: {pretrain_cfg['checkpoint']} | vocabulary {len(vocabulary)} "
                    "genes | "
                    + ("decoder not used (low-rank head)" if lowrank_head else
                       f"alignment_weight={alignment_weight} | "
                       f"freeze_decoder={pretrain_cfg.get('freeze_decoder', False)}"))
        if pretrain_cfg.get("restrict_hvg_to_vocab", True):
            candidate_genes = set(vocabulary)

    # ── Gene axes and clinical-residual offsets ───────────────────────────────
    # clinical columns, read before any group is disabled below
    # (with residual.offset_groups: the offset's columns, so the shuffle control leaves the
    # offset's inputs paired and scrambles only what the network alone sees)
    offset_groups = residual_cfg.get("offset_groups") if residual_enabled else None
    clinical_cols = ((feature_idx(cfg, data["feature_names"], "tokenizer", include_groups=offset_groups)
                      if offset_groups else feature_idx(cfg, data["feature_names"], "clinical"))
                     if residual_enabled or imaging_cfg.get("shuffle_control", False) else None)
    fold_axes_fn = None
    if residual_enabled or lowrank_head:
        tcga = TCGAAxes(residual_cfg["tcga_path"], data_cfg.get("rnaseq_log_base", 10))
        # the TCGA axes need every selected gene to exist in TCGA
        candidate_genes = (set(tcga.genes) if candidate_genes is None
                           else candidate_genes & set(tcga.genes))
        fold_axes_fn = make_fold_axes_fn(cfg, data, tcga, seed)
    if residual_enabled:
        network_groups = residual_cfg.get("network_groups")
        if network_groups:
            # explicit list of the token groups the network sees (FMCIB is added below)
            for group in cfg["tokenizer"]["feature_groups"]:
                group["enabled"] = group.get("enabled", True) and group["name"] in network_groups
            logger.info(f"Residual network inputs: groups {network_groups}")
        elif residual_cfg.get("network_inputs", "all") == "imaging":
            # the offset already uses the clinical columns; the network sees imaging only
            for group in cfg["tokenizer"]["feature_groups"]:
                if group["name"].startswith("clinical_"):
                    group["enabled"] = False
            logger.info("Residual network inputs: imaging only (clinical_* token groups disabled)")
        logger.info(f"Clinical-residual model ON: offset from "
                    f"'{residual_cfg.get('offset_groups') or residual_cfg.get('feature_set', 'clinical')}'"
                    f" features, network predicts "
                    f"the residual")

    if imaging_cfg.get("shuffle_control", False):
        imaging_cols = np.setdiff1d(np.arange(len(data["feature_names"])), clinical_cols)
        patch_map = shuffle_imaging(data, patch_map, imaging_cols, seed)

    n_fmcib_components = None
    if use_fmcib:
        # The FMCIB components become one more token group ("ct_fmcib"). Added last, so the
        # feature sets above (clinical / imaging columns) are not affected.
        n_fmcib_components = int(imaging_cfg.get("fmcib_pca", 16))
        keywords = (fmcib_names(n_fmcib_components) if n_fmcib_components > 0
                    else fmcib_names(data["fmcib"].shape[1], raw=True))
        cfg["tokenizer"]["feature_groups"].append(
            {"name": FMCIB_GROUP, "enabled": True, "keywords": keywords})

    return Experiment(cfg=cfg, seed=seed, data=data, splits=splits, patch_map=patch_map,
                      candidate_genes=candidate_genes, fold_axes_fn=fold_axes_fn,
                      alignment_weight=alignment_weight, n_fmcib_components=n_fmcib_components)
