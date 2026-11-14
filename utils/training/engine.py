"""Single pass over a DataLoader — training (when an optimizer is given) or evaluation."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from utils.training.losses import RadiogenomicsLoss


@dataclass
class EpochResults:
    preds: np.ndarray     # (N, G), offset added in residual mode
    targets: np.ndarray   # (N, G)
    avg_loss: float       # NaN when run without a loss


def run_epoch(
    loader: DataLoader,
    model: nn.Module,
    criterion: RadiogenomicsLoss | None,
    device: str = "cuda",
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_clip: float | None = None,
    progress=None,
) -> EpochResults:
    """
    Train for one epoch if ``optimizer`` is given, otherwise evaluate under
    ``torch.inference_mode``. ``criterion=None`` only collects predictions (evaluation).
    The loss is averaged over samples (not batches). ``progress`` is an optional
    callback(loss_dict) called after every batch.
    """
    training = optimizer is not None
    if training and criterion is None:
        raise ValueError("training needs a criterion")
    model.train(training)

    loss_sum = 0.0
    n_seen = 0
    all_preds, all_targets = [], []

    grad_context = contextlib.nullcontext() if training else torch.inference_mode()
    with grad_context:
        for batch in loader:
            ct_features = batch["ct_features"].to(device, non_blocking=True)
            targets = batch["rnaseq"].to(device, non_blocking=True)
            patch = batch.get("ct_patch")
            if patch is not None:
                patch = patch.to(device, non_blocking=True)
            latent_targets = batch.get("rna_latent")
            if latent_targets is not None:
                latent_targets = latent_targets.to(device, non_blocking=True)

            model_out = model(ct_features=ct_features, ct_patch=patch)
            preds = model_out["predictions"]
            offset = batch.get("offset")
            if offset is not None:          # clinical-residual model: network predicts the residual
                preds = preds + offset.to(device, non_blocking=True)

            if criterion is not None:
                loss_dict = criterion(preds, targets, model_out.get("latents"), latent_targets)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss_dict["loss"].backward()
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                loss_sum += loss_dict["loss"].item() * targets.size(0)
                if progress is not None:
                    progress(loss_dict)

            n_seen += targets.size(0)
            all_preds.append(preds.detach().float().cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    return EpochResults(
        preds=np.vstack(all_preds),
        targets=np.vstack(all_targets),
        avg_loss=loss_sum / max(n_seen, 1) if criterion is not None else float("nan"),
    )
