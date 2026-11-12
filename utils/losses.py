"""
losses.py
─────────────────────────────────────────────────────────────────────────────
Combined loss for cross-modal transcriptomic prediction (inputs are (B, G)):

  L = mse_w          * MSE
    + pearson_w      * (1 - mean per-sample Pearson r)   (across genes: profile shape)
    + pearson_gene_w * (1 - mean per-gene Pearson r)     (across the batch: ranking of patients)
    + variance_w     * mean(relu(std_target - std_pred))  (per sample, anti-collapse)
    + alignment_w    * MSE(CT latents, RNA-encoder latents)  (only with a pretrained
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


def variance_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Penalises per-sample predictions that are flatter (across genes) than the target."""
    return F.relu(targets.std(dim=-1) - preds.std(dim=-1)).mean()


class RadiogenomicsLoss(nn.Module):
    def __init__(self, mse_weight: float = 1.0, pearson_weight: float = 1.0,
                 pearson_gene_weight: float = 1.0, variance_weight: float = 0.5,
                 alignment_weight: float = 0.0):
        super().__init__()
        self.mse_w = mse_weight
        self.pearson_w = pearson_weight
        self.pearson_gene_w = pearson_gene_weight
        self.variance_w = variance_weight
        self.alignment_w = alignment_weight

    @classmethod
    def from_config(cls, loss_cfg: dict | None,
                    alignment_weight: float = 0.0) -> "RadiogenomicsLoss":
        loss_cfg = loss_cfg or {}
        return cls(
            mse_weight=loss_cfg.get("mse_weight", 1.0),
            pearson_weight=loss_cfg.get("pearson_weight", 0.5),
            pearson_gene_weight=loss_cfg.get("pearson_gene_weight", 0.5),
            variance_weight=loss_cfg.get("variance_weight", 0.5),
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
        }
        total = (
            self.mse_w * terms["mse_loss"]
            + self.pearson_w * terms["pearson_loss"]
            + self.pearson_gene_w * terms["pearson_gene_loss"]
            + self.variance_w * terms["variance_loss"]
        )
        if latents is not None and latent_targets is not None:
            terms["alignment_loss"] = F.mse_loss(latents, latent_targets)
            if self.alignment_w:
                total = total + self.alignment_w * terms["alignment_loss"]
        return {"loss": total, **{k: v.detach() for k, v in terms.items()}}
