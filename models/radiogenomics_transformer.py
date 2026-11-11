"""
radiogenomics_transformer.py
─────────────────────────────────────────────────────────────────────────────
RadiogenomicsTransformer — Cross-Modal Encoder-Decoder

  CT feature vector (B, F_ct)   [+ optional CT patch (B, 2, D, H, W)]
         │
  RadiomicTokenizer             groups features into T tokens (B, T, d_model)
  [+ CTImageEncoder token]      optional image token appended  (B, T+1, d_model)
         │
  Transformer encoder           N pre-LN layers → memory
         │
  Transformer decoder           M pre-LN layers; G learnable gene queries
                                self-attend, then cross-attend to the memory
         │
  Output head                   shared MLP → one scalar per gene (B, G)

Cross-attention maps (B, G, T[+1]) per decoder layer, averaged over heads, are
returned with ``return_attention=True`` for interpretability.
"""

from __future__ import annotations

import torch
from torch import nn

from models.image_encoder import CTImageEncoder
from utils.tokenizer import RadiomicTokenizer


class DecoderLayerWithAttention(nn.Module):
    """
    Pre-LN Transformer decoder layer (same layout as the encoder's
    ``norm_first=True``) that also returns the head-averaged cross-attention
    weights. ``nn.TransformerDecoderLayer`` does not expose them.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns (B, G, d_model) and, if ``need_weights``, (B, G, T) cross-attention."""
        x = self.norm1(tgt)
        tgt = tgt + self.drop1(self.self_attn(x, x, x, need_weights=False)[0])

        x = self.norm2(tgt)
        attn_out, attn_w = self.cross_attn(
            x, memory, memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        tgt = tgt + self.drop2(attn_out)

        tgt = tgt + self.drop3(self.ff(self.norm3(tgt)))
        return tgt, attn_w


class RadiogenomicsTransformer(nn.Module):
    """
    Attention-driven cross-modal translation: CT features (+ CT patch) → RNA-Seq.

    Parameters
    ----------
    feature_names, feature_groups : passed to RadiomicTokenizer
    n_genes                       : number of target genes
    d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward,
    dropout, activation           : Transformer hyper-parameters
    pos_encoding                  : 'learned' | 'sinusoidal' | 'none'
    use_image_encoder             : append a CT image token from CTImageEncoder
    image_encoder_state_path      : pretrained encoder weights (loaded by load_pretrained)
    freeze_image_encoder          : keep the encoder fixed (no grads, BN/dropout in eval)
    """

    def __init__(
        self,
        feature_names: list[str],
        feature_groups: list[dict],
        n_genes: int,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        activation: str = "gelu",
        pos_encoding: str = "learned",
        image_encoder_state_path: str | None = None,
        use_image_encoder: bool = False,
        freeze_image_encoder: bool = False,
        patch_size: int = 64,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_genes = n_genes

        self.tokenizer = RadiomicTokenizer(
            feature_names=feature_names,
            feature_groups=feature_groups,
            d_model=d_model,
            pos_encoding=pos_encoding,
            dropout=dropout,
        )
        self.n_tokens = self.tokenizer.n_tokens

        self.use_image_encoder = use_image_encoder
        self.image_encoder_state_path = image_encoder_state_path
        self.freeze_image_encoder = use_image_encoder and freeze_image_encoder
        if use_image_encoder:
            self.image_encoder = CTImageEncoder(
                in_channels=2,   # ch0 = HU-windowed CT, ch1 = binary mask
                d_model=d_model,
                patch_size=patch_size,
                dropout=dropout,
            )
            self.image_pos_emb = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.image_pos_emb, std=0.02)
        else:
            self.image_encoder = None
            self.image_pos_emb = None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        # One learnable query per target gene
        self.gene_queries = nn.Embedding(n_genes, d_model)
        nn.init.normal_(self.gene_queries.weight, std=0.02)

        self.decoder_layers = nn.ModuleList([
            DecoderLayerWithAttention(d_model, nhead, dim_feedforward, dropout, activation)
            for _ in range(num_decoder_layers)
        ])
        self.decoder_norm = nn.LayerNorm(d_model)

        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        for m in self.output_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        if self.freeze_image_encoder:
            self.image_encoder.requires_grad_(False)

    # ── Pretrained image encoder ─────────────────────────────────────────────

    def load_pretrained(self):
        if self.use_image_encoder and self.image_encoder_state_path:
            state = torch.load(self.image_encoder_state_path, map_location="cpu",
                               weights_only=True)
            self.image_encoder.load_state_dict(state)

    def train(self, mode: bool = True):
        """Keep a frozen image encoder in eval mode (fixed BN statistics, no dropout)."""
        super().train(mode)
        if self.freeze_image_encoder:
            self.image_encoder.eval()
        return self

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(
        self,
        ct_features: torch.Tensor,
        ct_patch: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        ct_features : (B, F_ct) scaled feature vector
        ct_patch    : (B, 2, D, H, W) — ch0 HU-windowed CT in [0, 1], ch1 mask
        Returns {'predictions': (B, G)} and, with return_attention,
        'cross_attention': (B, G, T[+1], n_dec_layers) averaged over heads.
        """
        B = ct_features.size(0)
        tokens = self.tokenizer(ct_features)                          # (B, T, d)

        if self.use_image_encoder:
            if ct_patch is None:
                raise ValueError("use_image_encoder=True but no ct_patch was given")
            img_tok = self.image_encoder(ct_patch).unsqueeze(1) + self.image_pos_emb
            tokens = torch.cat([tokens, img_tok], dim=1)              # (B, T+1, d)

        memory = self.encoder(tokens)

        tgt = self.gene_queries.weight.unsqueeze(0).expand(B, -1, -1)  # (B, G, d)
        attn_maps = []
        for layer in self.decoder_layers:
            tgt, w = layer(tgt, memory, need_weights=return_attention)
            if return_attention:
                attn_maps.append(w)

        preds = self.output_head(self.decoder_norm(tgt)).squeeze(-1)  # (B, G)
        out = {"predictions": preds}
        if return_attention:
            out["cross_attention"] = torch.stack(attn_maps, dim=-1)
        return out

    def predict(self, ct_features: torch.Tensor,
                ct_patch: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward(ct_features, ct_patch=ct_patch)["predictions"]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_transformer_model(
    cfg: dict, feature_names: list, n_genes: int
) -> RadiogenomicsTransformer:
    mcfg = cfg["model"]
    icfg = cfg.get("imaging", {})
    return RadiogenomicsTransformer(
        feature_names=feature_names,
        feature_groups=cfg["tokenizer"]["feature_groups"],
        n_genes=n_genes,
        d_model=mcfg["d_model"],
        nhead=mcfg["nhead"],
        num_encoder_layers=mcfg["num_encoder_layers"],
        num_decoder_layers=mcfg["num_decoder_layers"],
        dim_feedforward=mcfg["dim_feedforward"],
        dropout=mcfg["dropout"],
        activation=mcfg.get("activation", "gelu"),
        pos_encoding=mcfg.get("pos_encoding", "learned"),
        use_image_encoder=icfg.get("enabled", False),
        image_encoder_state_path=icfg.get("pretrained_encoder"),
        freeze_image_encoder=cfg["training"].get("freeze_image_encoder", False),
        patch_size=icfg.get("patch_size", 64),
    )
