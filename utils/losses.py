"""
losses.py
─────────────────────────────────────────────────────────────────────────────
Combined loss for cross-modal transcriptomic prediction.

Two terms:
  1. MSE  — standard reconstruction loss (per-gene, per-sample)
  2. Pearson Correlation Loss — encourages correct relative gene ordering
     within a sample (captures the expression profile shape, not just scale)

Combined: L = mse_w * MSE + pearson_w * (1 - mean_Pearson)

Differentiable Pearson correlation per-sample (over genes):
    r(y, ŷ) = cov(y, ŷ) / (std(y) * std(ŷ) + eps)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PearsonCorrelationLoss(nn.Module):
    """
    1 - mean Pearson correlation, computed per sample across gene dimension.
    Minimizing this maximises per-sample correlation between predicted and
    true expression profiles.

    Input shapes: (B, G)
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Centre each sample
        preds_m   = preds   - preds.mean(dim=-1, keepdim=True)
        targets_m = targets - targets.mean(dim=-1, keepdim=True)

        # Pearson r per sample
        num   = (preds_m * targets_m).sum(dim=-1)
        denom = (
            preds_m.pow(2).sum(dim=-1).sqrt() *
            targets_m.pow(2).sum(dim=-1).sqrt()
        ) + self.eps

        r = num / denom                    # (B,)
        return (1.0 - r).mean()            # scalar




class PearsonPerGeneCorrelationLoss(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Centre each sample
        preds_m   = preds   - preds.mean(dim=0, keepdim=True)
        targets_m = targets - targets.mean(dim=0, keepdim=True)

        # Pearson r per sample
        num   = (preds_m * targets_m).sum(dim=0)
        denom = (
            preds_m.pow(2).sum(dim=0).sqrt() *
            targets_m.pow(2).sum(dim=0).sqrt()
        ) + self.eps

        r = num / denom                    # (B,)
        return (1.0 - r).mean()            # scalar


class VarianceRegularizationLoss(nn.Module):
    """
    Penalizes constant predictions per-sample (across genes).
    L = mean(relu(target_std_per_sample - pred_std_per_sample))
    This prevents the model from predicting the same value for all genes
    within a sample. Operates on dim=-1 (gene axis).

    Note: per-gene collapse (same value across patients for one gene) is a
    separate phenomenon handled implicitly by the Pearson loss — adding an
    explicit per-gene term (dim=0) was found to hurt overall performance by
    adding gradient noise to the 99%+ of genes that are not collapsed.
    """
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pred_std   = preds.std(dim=-1)           # (B,) std across genes per sample
        target_std = targets.std(dim=-1)         # (B,)
        deficit = F.relu(target_std - pred_std)  # only positive when too flat
        return deficit.mean()


class RadiogenomicsLoss(nn.Module):
    """
    Combined MSE + Pearson + variance regularization loss.

    Parameters
    ----------
    mse_weight      : weight for MSE term
    pearson_weight  : weight for Pearson correlation term (higher = more profile shape focus)
    variance_weight : weight for variance regularization (prevents constant-output collapse)
    """

    def __init__(self, mse_weight: float = 1.0, pearson_weight: float = 1.0,
                 pearson_gene_weight: float = 1.0, 
                 variance_weight: float = 0.5):
        super().__init__()
        self.mse_w      = mse_weight
        self.pearson_w  = pearson_weight
        self.pearson_gene_w = pearson_gene_weight
        self.variance_w = variance_weight
        self.mse        = nn.MSELoss()
        self.pearson    = PearsonCorrelationLoss()
        self.pearson_gene = PearsonPerGeneCorrelationLoss()
        self.variance   = VarianceRegularizationLoss()

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict:
        mse_loss      = self.mse(preds, targets)
        pearson_loss  = self.pearson(preds, targets)
        pearson_gene_loss = self.pearson_gene(preds, targets)
        variance_loss = self.variance(preds, targets)
        total = (
            self.mse_w     * mse_loss
            + self.pearson_w  * pearson_loss
            + self.pearson_gene_w * pearson_gene_loss
            + self.variance_w * variance_loss
        )
        return {
            "loss":          total,
            "mse_loss":      mse_loss.detach(),
            "pearson_loss":  pearson_loss.detach(),
            "pearson_gene_loss": pearson_gene_loss.detach(), 
            "variance_loss": variance_loss.detach(),
        }
