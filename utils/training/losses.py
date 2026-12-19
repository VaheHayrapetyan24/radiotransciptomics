"""
Combined loss for expression prediction (inputs are (B, G)):

  L = mse_weight          * MSE
    + pearson_weight      * (1 - mean per-sample Pearson r)   (across genes: profile shape)
    + pearson_gene_weight * (1 - mean per-gene Pearson r)     (across the batch: ranking of patients)
    + variance_weight     * mean(relu(std_target - std_pred))  (per sample, anti-collapse)
    + r2_weight           * (1 - mean per-gene R²)            (across the batch, see r2_loss)
    + alignment_weight    * MSE(CT latents, RNA-encoder latents)  (only with a pretrained
                            gene decoder and only on batches that carry latent targets)

Pearson r is the cosine similarity of mean-centred vectors.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pearson_loss(preds: torch.Tensor, targets: torch.Tensor, dim: int,
                 eps: float = 1e-8) -> torch.Tensor:
    """1 - mean Pearson r, computed along ``dim``
    (dim=-1: per sample across genes; dim=0: per gene across the batch)."""
    r = F.cosine_similarity(
        preds - preds.mean(dim=dim, keepdim=True),
        targets - targets.mean(dim=dim, keepdim=True),
        dim=dim,
        eps=eps,
    )
    return (1.0 - r).mean()


def r2_loss(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1 - mean per-gene R² across the batch = mean over genes of SS_res / SS_tot, with
    SS_tot from the batch's own per-gene mean (as utils.evaluation.metrics.r2_per_gene,
    unclipped so every gene keeps a gradient). Targets are z-scored per gene on the train
    set, so an R² with a fixed (train-set) denominator would just be 1 - MSE."""
    ss_res = ((targets - preds) ** 2).sum(dim=0)
    ss_tot = ((targets - targets.mean(dim=0, keepdim=True)) ** 2).sum(dim=0)
    return (ss_res / (ss_tot + eps)).mean()


def variance_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Penalises per-sample predictions that are flatter (across genes) than the target."""
    return F.relu(targets.std(dim=-1) - preds.std(dim=-1)).mean()


class RadiogenomicsLoss(nn.Module):
    def __init__(self, mse_weight: float = 1.0, pearson_weight: float = 0.5,
                 pearson_gene_weight: float = 0.5, variance_weight: float = 0.5,
                 alignment_weight: float = 0.0, r2_weight: float = 0.0):
        super().__init__()
        self.r2_weight = r2_weight
        self.mse_weight = mse_weight
        self.pearson_weight = pearson_weight
        self.pearson_gene_weight = pearson_gene_weight
        self.variance_weight = variance_weight
        self.alignment_weight = alignment_weight

    @classmethod
    def from_config(cls, loss_cfg: dict | None,
                    alignment_weight: float = 0.0) -> "RadiogenomicsLoss":
        loss_cfg = loss_cfg or {}
        return cls(
            mse_weight=loss_cfg.get("mse_weight", 1.0),
            pearson_weight=loss_cfg.get("pearson_weight", 0.5),
            pearson_gene_weight=loss_cfg.get("pearson_gene_weight", 0.5),
            variance_weight=loss_cfg.get("variance_weight", 0.5),
            r2_weight=loss_cfg.get("r2_weight", 0.0),
            alignment_weight=alignment_weight,
        )

    def forward(self, preds: torch.Tensor, targets: torch.Tensor,
                latents: torch.Tensor | None = None,
                latent_targets: torch.Tensor | None = None) -> dict:
        terms = {
            "mse_loss": F.mse_loss(preds, targets),
            "pearson_loss": pearson_loss(preds, targets, dim=-1),
            "pearson_gene_loss": pearson_loss(preds, targets, dim=0),
            "variance_loss": variance_loss(preds, targets),
            "r2_loss": r2_loss(preds, targets),
        }
        total = (
            self.mse_weight * terms["mse_loss"]
            + self.pearson_weight * terms["pearson_loss"]
            + self.pearson_gene_weight * terms["pearson_gene_loss"]
            + self.variance_weight * terms["variance_loss"]
            + self.r2_weight * terms["r2_loss"]
        )
        if latents is not None and latent_targets is not None:
            terms["alignment_loss"] = F.mse_loss(latents, latent_targets)
            if self.alignment_weight:
                total = total + self.alignment_weight * terms["alignment_loss"]
        return {"loss": total, **{name: term.detach() for name, term in terms.items()}}
