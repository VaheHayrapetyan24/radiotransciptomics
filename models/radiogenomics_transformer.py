"""
radiogenomics_transformer.py
─────────────────────────────────────────────────────────────────────────────
RadiogenomicsTransformer — Cross-Modal Encoder-Decoder

Architecture overview
─────────────────────

  CT Radiomic Vector (B, F_ct)   [+ optional CT patch (B,1,D,H,W)]
         │
  ┌──────▼───────┐
  │  Radiomic    │   Groups radiomic features into T semantic tokens,
  │  Tokenizer   │   projects each to d_model via GroupProjection + PE
  └──────┬───────┘
         │ (B, T, d_model)
  ┌──────▼───────────────┐
  │  Transformer Encoder │   N stacked encoder layers (self-attention + FFN)
  │  (N layers, nhead)   │   Produces contextual radiomic memory
  └──────┬───────────────┘
         │ memory (B, T, d_model)
  ┌──────▼──────────────────────────────────────────────────────────────────┐
  │  Transformer Decoder (M layers, nhead)                                  │
  │  ┌──────────────────────────────────────────────────────────────────┐   │
  │  │ Gene Query Tokens (G, d_model) — learnable, one per target gene  │   │
  │  │ Self-attention across gene tokens                                 │   │
  │  │ Cross-attention to radiomic memory  ← interpretable alignment    │   │
  │  │ FFN                                                               │   │
  │  └──────────────────────────────────────────────────────────────────┘   │
  └──────┬───────────────────────────────────────────────────────────────────┘
         │ (B, G, d_model)
  ┌──────▼──────────────┐
  │  Output Head        │   Linear → scalar expression value per gene
  └──────┬──────────────┘
         │ (B, G)        = predicted RNA-Seq expression vector
         ▼

Cross-attention maps: decoder layer l, head h → (B, G, T) attention weight matrix
  → gene g attending strongly to radiomic token t means feature group t
    drives predicted expression of gene g.
"""

from __future__ import annotations

import torch
from torch import nn

from models.image_encoder import CTImageEncoder
from utils.tokenizer import RadiomicTokenizer

# ─────────────────────────────────────────────────────────────────────────────
# Custom Transformer Decoder Layer with attention storage
# ─────────────────────────────────────────────────────────────────────────────

class DecoderLayerWithAttention(nn.Module):
    """
    Standard Transformer decoder layer extended to return and optionally store
    cross-attention weights for interpretability analysis.

    Unlike nn.TransformerDecoderLayer with batch_first=True, this module
    explicitly captures cross-attention weights.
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
        self.self_attn  = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                                 batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                                 batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm1   = nn.LayerNorm(d_model)
        self.norm2   = nn.LayerNorm(d_model)
        self.norm3   = nn.LayerNorm(d_model)
        self.drop1   = nn.Dropout(dropout)
        self.drop2   = nn.Dropout(dropout)
        self.drop3   = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            out       : (B, G, d_model)
            cross_attn_w : (B, G, T) — averaged across heads
        """
        # Self-attention over gene query tokens
        tgt2, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask,
                                  need_weights=False)
        tgt = self.norm1(tgt + self.drop1(tgt2))

        # Cross-attention: gene queries attend to radiomic encoder memory
        tgt2, cross_attn_w = self.cross_attn(
            tgt, memory, memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=True,
            average_attn_weights=True,   # average over heads → (B, G, T)
        )
        tgt = self.norm2(tgt + self.drop2(tgt2))

        # Feed-forward
        tgt = self.norm3(tgt + self.drop3(self.ff(tgt)))

        return tgt, cross_attn_w          # (B, G, d_model), (B, G, T)


# ─────────────────────────────────────────────────────────────────────────────
# Transformer Encoder (standard, no custom modification needed)
# ─────────────────────────────────────────────────────────────────────────────

class RadiomicEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        activation: str = "gelu",
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,   # Pre-LN for training stability
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # src: (B, T, d_model) → (B, T, d_model)
        return self.encoder(src)


# ─────────────────────────────────────────────────────────────────────────────
# Main Model
# ─────────────────────────────────────────────────────────────────────────────

class RadiogenomicsTransformer(nn.Module):
    """
    Attention-driven cross-modal translation: CT radiomic features → RNA-Seq.

    Parameters
    ----------
    feature_names   : list of radiomic feature names (ordered, matches data columns)
    feature_groups  : list of dicts from config tokenizer.feature_groups
    n_genes         : number of target genes (output dimension)
    d_model         : Transformer hidden dimension
    nhead           : number of attention heads
    num_encoder_layers
    num_decoder_layers
    dim_feedforward
    dropout
    activation
    pos_encoding    : 'learned' or 'sinusoidal'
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
        patch_size: int = 32,
    ):
        super().__init__()

        self.d_model = d_model
        self.n_genes = n_genes

        # ── Radiomic Tokenizer ─────────────────────────────────────────────────
        self.tokenizer = RadiomicTokenizer(
            feature_names=feature_names,
            feature_groups=feature_groups,
            d_model=d_model,
            pos_encoding=pos_encoding,
            dropout=dropout,
        )
        self.n_tokens = self.tokenizer.n_tokens

        # ── Optional CT Image Encoder ───────────────────────────────────
        self.use_image_encoder = use_image_encoder
        self.image_encoder_state_path = image_encoder_state_path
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

        # ── Encoder ────────────────────────────────────────────────────────────
        self.encoder = RadiomicEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
        )

        # ── Gene Query Embeddings ──────────────────────────────────────────────
        # One learnable embedding per target gene — these become the decoder
        # query tokens. At inference, each gene "asks" the encoder memory
        # which radiomic features are relevant to its predicted expression.
        self.gene_queries = nn.Embedding(n_genes, d_model)

        # ── Decoder ────────────────────────────────────────────────────────────
        self.decoder_layers = nn.ModuleList([
            DecoderLayerWithAttention(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
            )
            for _ in range(num_decoder_layers)
        ])
        self.decoder_norm = nn.LayerNorm(d_model)

        # ── Output Head ────────────────────────────────────────────────────────
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

        self._init_weights()

       

        #     sd = torch.load("pretrained_models/pretrained_encoder.pt", map_location="cpu")
        #     m_sd = self.image_encoder.state_dict()
        #     for k, v in sd.items():
        #         if v.ndim == 2:  # linear / embedding weights
        #             print(k, torch.equal(v, m_sd[k].cpu()))

    def load_pretrained(self):
        if self.use_image_encoder and self.image_encoder_state_path != None:
            print("aaaaaaaaaaaaaaaaaaaaaaaa")
            self.image_encoder.load_state_dict(torch.load(self.image_encoder_state_path, map_location="cpu")) # type: ignore



    def _init_weights(self):
        """Xavier uniform for linear layers, normal for embeddings."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def forward(
        self,
        ct_features: torch.Tensor,
        ct_patch: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Dimensions
        ----------
        B - Batch
        G - num genes

        Parameters
        ----------
        ct_features     : (B, F_ct) — scaled radiomic feature vector
        ct_patch        : (B, 2, D, H, W) — 2-channel patch (optional, float32)
                          channel 0 = HU-windowed CT crop  [0, 1]
                          channel 1 = binary mask {0, 1}   (or all-ones if no mask)
        return_attention: if True, attach cross-attention maps to output

        Returns
        -------
        dict with:
            'predictions'    : (B, G)         — predicted expression values
            'cross_attention': (B, G, T, n_dec_layers) — if return_attention=True
                               averaged over heads per layer
        """
        B = ct_features.size(0)

        # ── Tokenize ───────────────────────────────────────────────────────────
        token_seq = self.tokenizer(ct_features)     # (B, T, d_model)

        # ── Optionally append CT image token ───────────────────────────────
        if self.use_image_encoder and ct_patch is not None:
            img_tok = self.image_encoder(ct_patch)            # (B, d_model)
            img_tok = img_tok.unsqueeze(1) + self.image_pos_emb  # (B, 1, d_model)
            token_seq = torch.cat([token_seq, img_tok], dim=1)   # (B, T+1, d_model)

        # ── Encode ────────────────────────────────────────────────────────────
        memory = self.encoder(token_seq)             # (B, T[+1], d_model)

        # ── Gene query tokens ─────────────────────────────────────────────────
        gene_ids = torch.arange(self.n_genes, device=ct_features.device)
        tgt = self.gene_queries(gene_ids)            # (G, d_model)
        tgt = tgt.unsqueeze(0).expand(B, -1, -1)    # (B, G, d_model)

        # ── Decode with cross-attention ────────────────────────────────────────
        all_cross_attn = []
        for layer in self.decoder_layers:
            tgt, cross_attn_w = layer(tgt, memory)      # (B,G,d_model), (B,G,T)
            if return_attention:
                all_cross_attn.append(cross_attn_w)

        tgt = self.decoder_norm(tgt)                 # (B, G, d_model)

        # ── Output projection ─────────────────────────────────────────────────
        preds = self.output_head(tgt).squeeze(-1)    # (B, G)

        out = {"predictions": preds}

        if return_attention:
            # Stack across decoder layers: (B, G, T, n_layers)
            out["cross_attention"] = torch.stack(all_cross_attn, dim=-1)

        return out

    def predict(self, ct_features: torch.Tensor,
                ct_patch: torch.Tensor | None = None) -> torch.Tensor:
        """Convenience method — returns raw predictions (B, G)."""
        return self.forward(ct_features, ct_patch=ct_patch)["predictions"]

    def get_attention_maps(self, ct_features: torch.Tensor,
                           ct_patch: torch.Tensor | None = None) -> torch.Tensor:
        """Returns cross-attention maps (B, G, T[+1], n_layers)."""
        with torch.no_grad():
            return self.forward(ct_features, ct_patch=ct_patch,
                                return_attention=True)["cross_attention"]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        n = self.count_parameters()
        return (
            f"RadiogenomicsTransformer("
            f"n_radiomic_tokens={self.n_tokens}, "
            f"n_genes={self.n_genes}, "
            f"d_model={self.d_model}, "
            f"params={n:,})"
        )




def build_transformer_model(
    cfg: dict, feature_names: list, n_genes: int
) -> RadiogenomicsTransformer:
    mcfg = cfg["model"]
    tcfg = cfg["tokenizer"]
    icfg = cfg.get("imaging", {})
    use_img = icfg.get("enabled", False) and mcfg.get("use_image_encoder", False)
    model = RadiogenomicsTransformer(
        feature_names=feature_names,
        feature_groups=tcfg["feature_groups"],
        n_genes=n_genes,
        d_model=mcfg["d_model"],
        nhead=mcfg["nhead"],
        num_encoder_layers=mcfg["num_encoder_layers"],
        num_decoder_layers=mcfg["num_decoder_layers"],
        dim_feedforward=mcfg["dim_feedforward"],
        dropout=mcfg["dropout"],
        activation=mcfg.get("activation", "gelu"),
        pos_encoding=mcfg.get("pos_encoding", "learned"),
        use_image_encoder=use_img,
        image_encoder_state_path=icfg.get("pretrained_encoder", None),
        patch_size=mcfg.get("patch_size", 32),
    )
    return model