"""Single pass over a DataLoader — training (when an optimizer is given) or evaluation."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from utils.losses import RadiogenomicsLoss


@dataclass
class EpochResults:
    preds_np: np.ndarray
    targets_np: np.ndarray
    avg_loss: float
    avg_mse: float
    avg_pearson: float


def run_epoch(
    loader: DataLoader,
    model: nn.Module,
    criterion: RadiogenomicsLoss,
    device: str = "cuda",
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_clip: float | None = None,
    progress=None,
) -> EpochResults:
    """
    Train for one epoch if ``optimizer`` is given, otherwise evaluate under
    ``torch.inference_mode``. Losses are averaged over samples (not batches).
    ``progress`` is an optional callback(loss_dict) called after every batch.
    """
    train = optimizer is not None
    model.train(train)

    sums = {"loss": 0.0, "mse_loss": 0.0, "pearson_loss": 0.0}
    n_seen = 0
    all_preds, all_targets = [], []

    ctx = contextlib.nullcontext() if train else torch.inference_mode()
    with ctx:
        for batch in loader:
            ct = batch["ct_features"].to(device, non_blocking=True)
            rna = batch["rnaseq"].to(device, non_blocking=True)
            patch = batch.get("ct_patch")
            if patch is not None:
                patch = patch.to(device, non_blocking=True)

            lat_t = batch.get("rna_latent")
            if lat_t is not None:
                lat_t = lat_t.to(device, non_blocking=True)

            out = model(ct_features=ct, ct_patch=patch)
            preds = out["predictions"]
            offset = batch.get("offset")
            if offset is not None:          # clinical-residual model: network predicts the residual
                preds = preds + offset.to(device, non_blocking=True)
            loss_dict = criterion(preds, rna, out.get("latents"), lat_t)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss_dict["loss"].backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            bs = rna.size(0)
            n_seen += bs
            for k in sums:
                sums[k] += loss_dict[k].item() * bs

            all_preds.append(preds.detach().float().cpu().numpy())
            all_targets.append(rna.cpu().numpy())

            if progress is not None:
                progress(loss_dict)

    n_seen = max(n_seen, 1)
    return EpochResults(
        preds_np=np.vstack(all_preds),
        targets_np=np.vstack(all_targets),
        avg_loss=sums["loss"] / n_seen,
        avg_mse=sums["mse_loss"] / n_seen,
        avg_pearson=sums["pearson_loss"] / n_seen,
    )
