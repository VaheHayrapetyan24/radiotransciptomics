"""
Torch datasets and data loaders for one fold.

``build_split_datasets`` runs the per-fold preprocessing (utils/data/preprocessing.py)
and wraps the result in RadiogenomicsDataset objects; ``build_dataloaders`` makes the
loaders. Loading and aligning the raw data is in utils/data/loading.py, the k-fold
splits in utils/data/splits.py.
"""

from __future__ import annotations

import logging
import random
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from utils.data.preprocessing import preprocess_split

logger = logging.getLogger(__name__)

PatchTransform = Callable[[torch.Tensor], torch.Tensor]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────────────────────────────────────

class RadiogenomicsDataset(Dataset):
    """
    Paired (features [+ CT patch], expression) samples.

    Parameters
    ----------
    features       : (N, F) scaled feature matrix
    expression     : (N, G) scaled expression
    sample_ids     : the N patient IDs
    patch_map      : {patient_id: .npy path}; if given, every sample must have a patch
    transform      : optional train-time augmentation of the patch tensor
    latent_targets : optional (N, K, d) RNA-encoder latents (alignment loss, train only)
    offsets        : optional (N, G) fixed predictions the model output is added to
                     (clinical-residual model, utils/residual.clinical_offsets)
    """

    def __init__(
        self,
        features: np.ndarray,
        expression: np.ndarray,
        sample_ids: list[str],
        patch_map: dict[str, str] | None = None,
        transform: PatchTransform | None = None,
        latent_targets: np.ndarray | None = None,
        offsets: np.ndarray | None = None,
    ):
        self.offsets = None if offsets is None else torch.as_tensor(offsets, dtype=torch.float32)
        self.latent_targets = (None if latent_targets is None
                               else torch.as_tensor(latent_targets, dtype=torch.float32))
        self.ct_features = torch.as_tensor(features, dtype=torch.float32)
        self.rnaseq = torch.as_tensor(expression, dtype=torch.float32)
        self.sample_ids = list(sample_ids)
        self.patch_map = patch_map or {}
        self.transform = transform

        self.patch_shape = None
        if self.patch_map:
            missing = [sid for sid in self.sample_ids if sid not in self.patch_map]
            if missing:
                raise ValueError(f"No CT patch for {len(missing)} patients: {missing}")
            self.patch_shape = np.load(self.patch_map[self.sample_ids[0]], mmap_mode="r").shape

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        patient_id = self.sample_ids[idx]
        item = {
            "ct_features": self.ct_features[idx],   # (F,)
            "rnaseq": self.rnaseq[idx],             # (G,)
            "sample_id": patient_id,
        }
        if self.latent_targets is not None:
            item["rna_latent"] = self.latent_targets[idx]   # (K, d)
        if self.offsets is not None:
            item["offset"] = self.offsets[idx]              # (G,)
        if self.patch_map:
            patch = torch.from_numpy(np.load(self.patch_map[patient_id]).astype(np.float32))
            if patch.shape != self.patch_shape:
                raise ValueError(
                    f"Patch for {patient_id} has shape {tuple(patch.shape)}, expected "
                    f"{self.patch_shape}. Re-run scripts/preprocessing/precompute_patches.py "
                    "with a clean cache.")
            if self.transform is not None:
                patch = self.transform(patch)
            item["ct_patch"] = patch                # (C, P, P, P)
        return item


def random_flip_rot90(patch: torch.Tensor) -> torch.Tensor:
    """Random flips along each spatial axis + a random 90° rotation in a random plane.
    patch: (C, P, P, P)."""
    flip_dims = [dim for dim in (1, 2, 3) if torch.rand(1).item() < 0.5]
    if flip_dims:
        patch = torch.flip(patch, dims=flip_dims)
    n_rot90 = int(torch.randint(0, 4, (1,)))
    plane = [(1, 2), (1, 3), (2, 3)][int(torch.randint(0, 3, (1,)))]
    return torch.rot90(patch, k=n_rot90, dims=plane).contiguous()


def build_split_datasets(
    data: dict,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
    radiomic_scaler: str = "robust",
    rnaseq_scaler: str = "standard",
    n_hvg: int = 2000,
    cancer_gene_list_path: str | None = None,
    min_detected_frac: float = 0.0,
    patch_map: dict[str, str] | None = None,
    train_transform: PatchTransform | None = None,
    candidate_genes: set | None = None,
    train_latents: np.ndarray | None = None,
    fold_axes_fn: Callable[[dict], dict] | None = None,
) -> tuple[RadiogenomicsDataset, RadiogenomicsDataset | None, RadiogenomicsDataset, dict]:
    """
    Fit the preprocessing on the train indices and build (train_ds, val_ds, test_ds, meta).

    ``val_ds`` is None when ``idx_val`` is empty. ``train_latents`` (rows in ``idx_train``
    order) go to the train dataset only. ``fold_axes_fn(split)`` (utils/residual.py)
    receives the preprocess_split result and returns a dict with any of:
      "train" | "val" | "test" : (N, G) offsets or None (clinical-residual model)
      "axes", "score_scale"    : (k, G) gene axes and (k,) score std for the low-rank head,
                                 passed on as meta["lowrank_axes"] / meta["lowrank_score_scale"]
    """
    logger.info(f"Split: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")
    split = preprocess_split(data, idx_train, idx_val, idx_test, radiomic_scaler, rnaseq_scaler,
                             n_hvg, cancer_gene_list_path, min_detected_frac, candidate_genes)
    fold_axes = fold_axes_fn(split) if fold_axes_fn is not None else {}

    def make_dataset(name: str, idx: np.ndarray, transform=None, latents=None):
        if split[f"features_{name}"] is None:
            return None
        return RadiogenomicsDataset(
            split[f"features_{name}"], split[f"expression_{name}"],
            [data["sample_ids"][i] for i in idx],
            patch_map=patch_map, transform=transform, latent_targets=latents,
            offsets=fold_axes.get(name),
        )

    meta = {
        "gene_names": split["gene_names"],
        "feature_names": data["feature_names"],
        "expression_scaler": split["expression_scaler"],
        "n_genes": len(split["gene_names"]),
        "lowrank_axes": fold_axes.get("axes"),
        "lowrank_score_scale": fold_axes.get("score_scale"),
    }
    return (make_dataset("train", idx_train, train_transform, train_latents),
            make_dataset("val", idx_val), make_dataset("test", idx_test), meta)


def seed_worker(worker_id: int):   # DataLoader worker_init_fn signature
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(
    train_ds: RadiogenomicsDataset,
    val_ds: RadiogenomicsDataset | None,
    test_ds: RadiogenomicsDataset,
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
    drop_last: bool = True,
) -> tuple[DataLoader, DataLoader | None, DataLoader]:
    """
    The train loader shuffles. ``drop_last=True`` drops its last incomplete batch (the
    per-gene Pearson loss is computed across the batch); ``drop_last=False`` keeps that
    batch when it holds at least half a batch. ``val_loader`` is None if ``val_ds`` is.
    """

    def make_loader(dataset, shuffle: bool, generator_offset: int):
        if dataset is None:
            return None
        remainder = len(dataset) % batch_size
        drop_last_batch = shuffle and (drop_last or 0 < remainder < max(2, batch_size // 2))
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last_batch,
            num_workers=num_workers, pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed + generator_offset),
        )

    return make_loader(train_ds, True, 0), make_loader(val_ds, False, 1), make_loader(test_ds, False, 2)
