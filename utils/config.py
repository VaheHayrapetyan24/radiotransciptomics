"""
Config loading and validation, seeding, device and logging setup shared by train.py
and the scripts in scripts/.

All relative paths in a config (data/..., pretrained_models/..., outputs) are relative
to the repository root: ``load_experiment_config`` changes into it.
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/config.yaml"


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def set_seed(seed: int, deterministic: bool = True):
    """Seed python, numpy and torch; ``deterministic`` also turns on deterministic cuDNN/cuBLAS."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(requested: str | None) -> str:
    """``requested`` ('cuda' / 'cpu' / None = cuda if available), falling back to CPU."""
    device = requested or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"
    return device


def load_config(path: str | Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_experiment_config(path: str | Path) -> tuple[dict, Path]:
    """
    Load and validate the config at ``path`` (relative to the current directory), then
    change into the repository root so the config's relative paths resolve.
    Returns (config, absolute config path).
    """
    config_path = Path(path).resolve()
    cfg = load_config(config_path)
    os.chdir(REPO_ROOT)
    validate_config(cfg)
    return cfg, config_path


def uses_cnn_image_token(cfg: dict) -> bool:
    """True when the CT enters as a patch through CTImageEncoder (imaging.encoder: cnn).
    With imaging.encoder: fmcib or ctfm it enters as precomputed features in a tokenizer group."""
    imaging_cfg = cfg.get("imaging", {}) or {}
    return bool(imaging_cfg.get("enabled", False)) and imaging_cfg.get("encoder", "cnn") == "cnn"


FOUNDATION_ENCODERS = ("fmcib", "ctfm")   # precomputed foundation-model features


def uses_fmcib_features(cfg: dict) -> bool:
    """True when the CT enters as precomputed foundation-model features (FMCIB or CT-FM),
    reduced per fold to PCA components in the "ct_fmcib" token group."""
    imaging_cfg = cfg.get("imaging", {}) or {}
    return (bool(imaging_cfg.get("enabled", False))
            and imaging_cfg.get("encoder", "cnn") in FOUNDATION_ENCODERS)


def foundation_features_path(cfg: dict) -> str:
    """imaging.fmcib_features or imaging.ctfm_features, by imaging.encoder."""
    imaging_cfg = cfg.get("imaging", {}) or {}
    return imaging_cfg.get(f"{imaging_cfg.get('encoder', 'cnn')}_features", "")


def validate_config(cfg: dict):
    data_cfg = cfg["data"]
    split_fracs = (data_cfg.get("train_frac", 0.85), data_cfg.get("val_frac", 0.0),
                   data_cfg.get("test_frac", 0.15))
    if any(frac < 0 for frac in split_fracs) or abs(sum(split_fracs) - 1.0) > 1e-6:
        raise ValueError(f"data.train_frac/val_frac/test_frac must be >= 0 and sum to 1, "
                         f"got {split_fracs}")

    model_cfg = cfg["model"]
    if model_cfg["d_model"] % model_cfg["nhead"]:
        raise ValueError("model.d_model must be divisible by model.nhead")
    head = model_cfg.get("head", "decoder")
    if head not in ("decoder", "lowrank"):
        raise ValueError(f"model.head must be 'decoder' or 'lowrank', got '{head}'")
    if cfg["tokenizer"].get("projection", "mlp") not in ("mlp", "linear", "static"):
        raise ValueError("tokenizer.projection must be 'mlp', 'linear' or 'static'")

    imaging_cfg = cfg.get("imaging", {}) or {}
    encoder = imaging_cfg.get("encoder", "cnn")
    if encoder not in ("cnn",) + FOUNDATION_ENCODERS:
        raise ValueError("imaging.encoder must be 'cnn', 'fmcib' or 'ctfm'")
    if int(imaging_cfg.get("fmcib_pca", 16)) < 0:
        raise ValueError("imaging.fmcib_pca must be >= 0 (0: all features, no PCA)")
    if uses_fmcib_features(cfg) and not Path(foundation_features_path(cfg)).exists():
        raise FileNotFoundError(f"imaging.{encoder}_features not found: "
                                f"{foundation_features_path(cfg) or '(not set)'} "
                                f"(run scripts/preprocessing/precompute_{encoder}.py first)")

    if int(cfg["training"].get("kfold", 5)) < 2:
        raise ValueError("training.kfold must be >= 2 (K-fold cross-validation)")

    pretrain_cfg = cfg.get("gene_pretraining") or {}
    if pretrain_cfg.get("checkpoint") and not Path(pretrain_cfg["checkpoint"]).exists():
        raise FileNotFoundError(f"gene_pretraining.checkpoint not found: {pretrain_cfg['checkpoint']} "
                                "(run scripts/pretrain_gene_decoder.py first)")

    residual_cfg = cfg.get("residual") or {}
    if residual_cfg.get("enabled", False) and residual_cfg.get("network_inputs", "all") not in ("all", "imaging"):
        raise ValueError("residual.network_inputs must be 'all' or 'imaging'")
    if residual_cfg.get("axes", "tcga") not in ("tcga", "gse"):
        raise ValueError("residual.axes must be 'tcga' or 'gse'")
    groups_by_name = {group["name"]: group for group in cfg["tokenizer"]["feature_groups"]}
    for key in ("offset_groups", "network_groups"):
        names = residual_cfg.get(key)
        if names is None:
            continue
        if not isinstance(names, list) or not names:
            raise ValueError(f"residual.{key} must be a non-empty list of tokenizer group names")
        bad = [name for name in names
               if name not in groups_by_name or not groups_by_name[name].get("enabled", True)]
        if bad:
            raise ValueError(f"residual.{key}: {bad} are not enabled tokenizer groups")
    # the TCGA gene axes are used by the clinical offset and by the low-rank head
    if residual_cfg.get("enabled", False) or head == "lowrank":
        if not Path(residual_cfg.get("tcga_path", "")).exists():
            raise FileNotFoundError(f"residual.tcga_path not found: {residual_cfg.get('tcga_path')} "
                                    "(run scripts/preprocessing/prepare_tcga_rnaseq.py first)")
