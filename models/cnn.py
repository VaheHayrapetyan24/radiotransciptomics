"""Image-only baseline: CTImageEncoder → MLP → one value per gene."""

from __future__ import annotations

import torch
from torch import nn

from models.image_encoder import CTImageEncoder


class Cnn(nn.Module):
    def __init__(
        self,
        n_genes: int,
        patch_size: int,
        d_model: int,
        dropout: float = 0.1,
        image_encoder_state_path: str | None = None,
        freeze_image_encoder: bool = False,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.d_model = d_model
        self.use_image_encoder = True
        self.image_encoder_state_path = image_encoder_state_path
        self.freeze_image_encoder = freeze_image_encoder
        self.image_encoder = CTImageEncoder(
            in_channels=2,   # ch0 = HU-windowed CT, ch1 = binary mask
            d_model=d_model,
            patch_size=patch_size,
            dropout=dropout,
        )
        if freeze_image_encoder:
            self.image_encoder.requires_grad_(False)

        self.output_layer = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_genes),
        )

    def load_pretrained(self):
        if self.image_encoder_state_path:
            state = torch.load(self.image_encoder_state_path, map_location="cpu",
                               weights_only=True)
            self.image_encoder.load_state_dict(state)

    def train(self, mode: bool = True):
        """Keep a frozen image encoder in eval mode (fixed BN statistics, no dropout)."""
        super().train(mode)
        if self.freeze_image_encoder:
            self.image_encoder.eval()
        return self

    def forward(self, ct_patch: torch.Tensor, ct_features: torch.Tensor | None = None,
                return_attention: bool = False) -> dict[str, torch.Tensor]:
        if return_attention:
            raise ValueError("The CNN model has no attention maps")
        return {"predictions": self.output_layer(self.image_encoder(ct_patch))}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_cnn_model(cfg: dict, n_genes: int) -> Cnn:
    icfg = cfg.get("imaging", {})
    return Cnn(
        n_genes=n_genes,
        patch_size=icfg.get("patch_size", 64),
        d_model=cfg["model"]["d_model"],
        dropout=cfg["model"]["dropout"],
        image_encoder_state_path=icfg.get("pretrained_encoder"),
        freeze_image_encoder=cfg["training"].get("freeze_image_encoder", False),
    )
