

import torch
from torch import nn

from models.image_encoder import CTImageEncoder


class Cnn(nn.Module):
    """
    d_model
    """
    def __init__(
        self, 
        n_genes: int,
        patch_size: int,
        d_model: int,
        device: str = 'cuda',
        dropout: float = 0.1,
        image_encoder_state_path: str | None = None,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.d_model = d_model
        self.device = device

        self.image_encoder_state_path = image_encoder_state_path
        self.image_encoder = CTImageEncoder(
            in_channels=2,   # ch0 = HU-windowed CT, ch1 = binary mask
            d_model=d_model,
            patch_size=patch_size,
            dropout=dropout,
        )

        # using the same output head
        self.output_layer = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_genes),
        )

    def load_pretrained(self):
        if self.image_encoder_state_path is not None:
            self.image_encoder.load_state_dict(torch.load(self.image_encoder_state_path, map_location="cpu")) # type: ignore

    def forward(
            self,
            ct_patch: torch.Tensor,
            ct_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B = ct_patch.size(0)

        img_pred = self.image_encoder(ct_patch)

        # gene_ids = torch.arange(self.n_genes, device=self.device)
        # gene_ids = gene_ids.unsqueeze(0).expand(B, -1)
        out = {}
        out["predictions"] = self.output_layer(img_pred)

        # print(out)
        # print(out["predictions"].shape)

        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)






def build_cnn_model(
    cfg: dict, n_genes: int
) -> Cnn:
    mcfg = cfg["model"]
    icfg = cfg.get("imaging", {})
    device = cfg["project"].get("device", "cuda")
    model = Cnn(
        n_genes=n_genes,
        patch_size=mcfg.get("patch_size", 32),
        d_model=mcfg["d_model"],
        device = device,
        dropout=mcfg["dropout"],
        image_encoder_state_path=icfg.get("pretrained_encoder", None),
    )
    return model
        
    