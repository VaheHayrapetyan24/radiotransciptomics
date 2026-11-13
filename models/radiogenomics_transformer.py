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

Gene-decoder pretraining (gene_pretraining.checkpoint, see FEATURES.md): a
LatentBridge (K learned queries) is inserted between the encoder memory and the
decoder, so the decoder reads K latent tokens as it did during TCGA pretraining.
The bridge's latents are returned as ``latents`` for the alignment loss, and the
attention maps are composed (gene→latent @ latent→token) so they stay (B, G, T[+1]).

Low-rank head (model.head: lowrank): the gene decoder is replaced by
  mean-pooled memory → LayerNorm → Dropout → Linear(d, k) → standardised scores s
  predictions = (s ⊙ score_scale) @ axes
``axes`` (k, G) are fixed gene axes (the TCGA/GSE PCA axes of the clinical offset)
and ``score_scale`` (k,) is the train-set std of the target's scores on them; both
are set per fold by ``set_lowrank_axes``. This is the non-linear counterpart of the
``tcga_pca`` baseline. It has no gene queries, decoder or cross-attention maps.

Residual gate (model.residual_gate, decoder head, clinical-residual mode): the
output is multiplied by a per-gene gate initialised to 0, so offset + network
starts exactly at the clinical offset. With the low-rank head the score layer is
zero-initialised in residual mode, which has the same effect.

Mixer ablations (model.mixer, low-rank head only; default 'transformer'):
  'none' : no encoder layer — token projections → mean over tokens → low-rank head
           (same as model.num_encoder_layers: 0)
  'mlp'  : no tokens — the enabled groups' feature columns, concatenated →
           Linear(F, model.mlp_hidden) → GELU → Dropout → Linear(·, d_model) → low-rank head
"""

from __future__ import annotations

import torch
from torch import nn

from models.gene_decoder import (  # noqa: F401  (DecoderLayerWithAttention re-exported)
    DecoderLayerWithAttention, LatentBridge, decode_genes, make_decoder_parts)
from models.image_encoder import CTImageEncoder
from utils.tokenizer import RadiomicTokenizer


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
    head                          : 'decoder' (gene queries + decoder) | 'lowrank'
    n_components                  : number of gene axes of the low-rank head
    residual                      : the output is added to a fixed offset (clinical-residual model)
    residual_gate                 : per-gene zero-initialised gate on the decoder output
                                    (only with ``residual``)
    tokenizer_projection          : 'mlp' | 'linear' group projection of the tokenizer
    image_encoder_dim             : output width of the (pretrained) image encoder; None = d_model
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
        gene_decoder_state_path: str | None = None,
        n_latents: int = 0,
        freeze_decoder: bool = False,
        head: str = "decoder",
        n_components: int = 20,
        residual: bool = False,
        residual_gate: bool = False,
        tokenizer_projection: str = "mlp",
        image_encoder_dim: int | None = None,
        mixer: str = "transformer",
        mlp_hidden: int = 256,
    ):
        super().__init__()
        if head not in ("decoder", "lowrank"):
            raise ValueError(f"model.head must be 'decoder' or 'lowrank', got '{head}'")
        if mixer == "transformer" and num_encoder_layers == 0:
            mixer = "none"
        if mixer not in ("transformer", "none", "mlp"):
            raise ValueError(f"model.mixer must be 'transformer', 'none' or 'mlp', got '{mixer}'")
        if mixer != "transformer" and (head != "lowrank" or use_image_encoder):
            raise ValueError("model.mixer 'none' / 'mlp' needs model.head: lowrank and no CNN image token")
        self.mixer = mixer
        self.d_model = d_model
        self.n_genes = n_genes
        self.head = head

        self.tokenizer = RadiomicTokenizer(
            feature_names=feature_names,
            feature_groups=feature_groups,
            d_model=d_model,
            pos_encoding=pos_encoding,
            dropout=dropout,
            projection=tokenizer_projection,
        )
        self.n_tokens = self.tokenizer.n_tokens

        self.use_image_encoder = use_image_encoder
        self.image_encoder_state_path = image_encoder_state_path
        self.freeze_image_encoder = use_image_encoder and freeze_image_encoder
        self.image_adapter = None
        if use_image_encoder:
            # The encoder keeps the output width it was pretrained with; a trainable
            # adapter maps it to d_model when the two differ.
            enc_dim = image_encoder_dim or d_model
            self.image_encoder = CTImageEncoder(
                in_channels=2,   # ch0 = HU-windowed CT, ch1 = binary mask
                d_model=enc_dim,
                patch_size=patch_size,
                dropout=dropout,
            )
            if enc_dim != d_model:
                self.image_adapter = nn.Sequential(nn.Linear(enc_dim, d_model),
                                                   nn.LayerNorm(d_model))
            self.image_pos_emb = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.image_pos_emb, std=0.02)
        else:
            self.image_encoder = None
            self.image_pos_emb = None

        self.mlp = None
        if mixer == "mlp":
            # same input columns as the tokens, concatenated; the tokenizer is not used
            self.register_buffer("mlp_idx", torch.tensor(
                sorted(i for idx in self.tokenizer.group_indices for i in idx), dtype=torch.long))
            self.mlp = nn.Sequential(nn.Linear(len(self.mlp_idx), mlp_hidden), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(mlp_hidden, d_model))
            self.tokenizer = None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = (nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        ) if mixer == "transformer" else None)

        self.residual_gate = None
        if head == "lowrank":
            # Standardised scores on k fixed gene axes (see set_lowrank_axes)
            self.score_head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout),
                                            nn.Linear(d_model, n_components))
            score_layer = self.score_head[-1]
            if residual:  # offset + 0 at the start: begin exactly at the clinical model
                nn.init.zeros_(score_layer.weight)
            else:
                nn.init.xavier_uniform_(score_layer.weight)
            nn.init.zeros_(score_layer.bias)
            self.register_buffer("axes", torch.zeros(n_components, n_genes))
            self.register_buffer("score_scale", torch.ones(n_components))
            self.gene_queries = self.decoder_layers = None
            self.decoder_norm = self.output_head = None
            self.gene_decoder_state_path = None
            self.latent_bridge = None
            self.freeze_decoder = False
        else:
            # One learnable query per target gene + decoder layers + head. Same
            # attribute names as models.gene_decoder.GeneDecoder (TCGA pretraining).
            (self.gene_queries, self.decoder_layers,
             self.decoder_norm, self.output_head) = make_decoder_parts(
                n_genes, d_model, nhead, num_decoder_layers, dim_feedforward, dropout, activation)

            # Optional bridge into the pretrained decoder's K-token latent space
            self.gene_decoder_state_path = gene_decoder_state_path
            self.latent_bridge = (LatentBridge(d_model, nhead, n_latents, dim_feedforward, dropout)
                                  if n_latents > 0 else None)
            self.freeze_decoder = freeze_decoder and gene_decoder_state_path is not None
            if residual and residual_gate:
                self.residual_gate = nn.Parameter(torch.zeros(n_genes))

        if self.freeze_image_encoder:
            self.image_encoder.requires_grad_(False)
        if self.freeze_decoder:
            # gene_queries stay trainable: genes outside the TCGA vocabulary need to learn theirs
            for mod in self.frozen_decoder_modules():
                mod.requires_grad_(False)

    def frozen_decoder_modules(self) -> list[nn.Module]:
        if self.head == "lowrank":
            return []
        return [self.decoder_layers, self.decoder_norm, self.output_head]

    def decoder_parameters(self) -> list[nn.Parameter]:
        """Gene-side parameters (own learning rate when a pretrained decoder is loaded)."""
        if self.head == "lowrank":
            return []
        mods = [self.gene_queries, *self.frozen_decoder_modules()]
        return [p for m in mods for p in m.parameters()]

    def gate_parameters(self) -> list[nn.Parameter]:
        """The residual gate. It gets its own, higher learning rate
        (training.gate_learning_rate): a single scalar per gene that starts at 0
        would barely move at the base rate within a fixed number of steps."""
        return [self.residual_gate] if self.residual_gate is not None else []

    # ── Low-rank head ────────────────────────────────────────────────────────

    @torch.no_grad()
    def set_lowrank_axes(self, axes, score_scale) -> None:
        """
        axes        : (k, G) fixed orthonormal gene axes, in the order of the target genes
        score_scale : (k,) train-set std of the target's scores on those axes
                      (of target − offset in residual mode)
        Both are buffers, so they are saved with the checkpoint.
        """
        axes = torch.as_tensor(axes, dtype=torch.float32)
        scale = torch.as_tensor(score_scale, dtype=torch.float32)
        if axes.shape != self.axes.shape:
            raise ValueError(f"Low-rank axes have shape {tuple(axes.shape)}, expected "
                             f"{tuple(self.axes.shape)} (residual.pca_components × n_genes)")
        self.axes.copy_(axes)
        self.score_scale.copy_(scale.clamp_min(1e-6))

    # ── Pretrained gene decoder ──────────────────────────────────────────────

    def load_gene_decoder(self, gene_names: list[str]) -> dict:
        """
        Load decoder layers, norm and head from the TCGA checkpoint, and copy the
        gene-query row of every target gene that is in the pretraining vocabulary
        (matched by gene symbol). Genes outside it keep their random init.
        """
        ckpt = torch.load(self.gene_decoder_state_path, map_location="cpu", weights_only=False)
        arch = ckpt["arch"]
        mine = {"d_model": self.d_model,
                "nhead": self.decoder_layers[0].self_attn.num_heads,
                "num_decoder_layers": len(self.decoder_layers),
                "dim_feedforward": self.decoder_layers[0].ff[0].out_features,
                "n_latents": self.latent_bridge.latents.size(1) if self.latent_bridge else 0}
        bad = {k: (arch[k], v) for k, v in mine.items() if arch[k] != v}
        if bad:
            raise ValueError(f"Gene-decoder checkpoint does not match the model "
                             f"(checkpoint, model): {bad}. Re-run pretrain_gene_decoder.py "
                             f"with the current config.")

        state = ckpt["gene_decoder"]
        for name in ("decoder_layers", "decoder_norm", "output_head"):
            sub = {k[len(name) + 1:]: v for k, v in state.items() if k.startswith(name + ".")}
            getattr(self, name).load_state_dict(sub)

        vocab_idx = {g: i for i, g in enumerate(ckpt["vocab"])}
        src = state["gene_queries.weight"]
        hits = [(i, vocab_idx[g]) for i, g in enumerate(gene_names) if g in vocab_idx]
        with torch.no_grad():
            for i, j in hits:
                self.gene_queries.weight[i] = src[j]
        return {"n_genes": len(gene_names), "n_pretrained_queries": len(hits)}

    # ── Pretrained image encoder ─────────────────────────────────────────────

    def load_pretrained(self, gene_names: list[str] | None = None) -> dict:
        info = {}
        if self.use_image_encoder and self.image_encoder_state_path:
            state = torch.load(self.image_encoder_state_path, map_location="cpu",
                               weights_only=True)
            self.image_encoder.load_state_dict(state)
        if self.gene_decoder_state_path:
            if gene_names is None:
                raise ValueError("Loading a pretrained gene decoder needs the target gene names")
            info = self.load_gene_decoder(gene_names)
        return info

    def train(self, mode: bool = True):
        """Keep frozen parts in eval mode (fixed BN statistics, no dropout)."""
        super().train(mode)
        if self.freeze_image_encoder:
            self.image_encoder.eval()
        if self.freeze_decoder:
            for mod in self.frozen_decoder_modules():
                mod.eval()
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
        Returns {'predictions': (B, G)}, 'latents': (B, K, d) when a LatentBridge
        is used, and, with return_attention, 'cross_attention':
        (B, G, T[+1], n_dec_layers) averaged over heads.
        Low-rank head: {'predictions': (B, G), 'scores': (B, k)}; no attention maps.
        """
        if self.mixer != "transformer":   # ablations: no attention between tokens
            if self.mixer == "mlp":
                pooled = self.mlp(ct_features[:, self.mlp_idx])       # (B, d)
            else:
                pooled = self.tokenizer(ct_features).mean(dim=1)      # (B, d)
            if return_attention:
                raise ValueError("The low-rank head has no gene→token cross-attention maps")
            scores = self.score_head(pooled)
            return {"scores": scores,
                    "predictions": (scores * self.score_scale) @ self.axes}

        tokens = self.tokenizer(ct_features)                          # (B, T, d)

        if self.use_image_encoder:
            if ct_patch is None:
                raise ValueError("use_image_encoder=True but no ct_patch was given")
            img = self.image_encoder(ct_patch)
            if self.image_adapter is not None:
                img = self.image_adapter(img)
            img_tok = img.unsqueeze(1) + self.image_pos_emb
            tokens = torch.cat([tokens, img_tok], dim=1)              # (B, T+1, d)

        memory = self.encoder(tokens)
        out = {}
        if self.head == "lowrank":
            if return_attention:
                raise ValueError("The low-rank head has no gene→token cross-attention maps")
            scores = self.score_head(memory.mean(dim=1))              # (B, k), standardised
            out["scores"] = scores
            out["predictions"] = (scores * self.score_scale) @ self.axes   # (B, G)
            return out

        bridge_w = None
        if self.latent_bridge is not None:
            memory, bridge_w = self.latent_bridge(memory, return_attention)  # (B, K, d)
            out["latents"] = memory

        preds, attn_maps = decode_genes(self.gene_queries, self.decoder_layers,
                                        self.decoder_norm, self.output_head,
                                        memory, return_attention=return_attention)
        if self.residual_gate is not None:
            preds = preds * self.residual_gate
        out["predictions"] = preds                                    # (B, G)
        if return_attention:
            if bridge_w is not None:  # gene→latent @ latent→token = gene→token
                attn_maps = [w @ bridge_w for w in attn_maps]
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
    gcfg = cfg.get("gene_pretraining", {}) or {}
    rcfg = cfg.get("residual", {}) or {}
    head = mcfg.get("head", "decoder")
    # the low-rank head has no decoder: the checkpoint then only defines the gene vocabulary
    gene_ckpt = gcfg.get("checkpoint") if head == "decoder" else None
    n_latents = 0
    if gene_ckpt:
        n_latents = int(torch.load(gene_ckpt, map_location="cpu",
                                   weights_only=False)["arch"]["n_latents"])
    use_cnn = uses_cnn_image_token(cfg)
    image_encoder_dim = None
    if use_cnn and icfg.get("pretrained_encoder"):
        # output width the encoder was pretrained with (may differ from model.d_model)
        state = torch.load(icfg["pretrained_encoder"], map_location="cpu", weights_only=True)
        image_encoder_dim = int(state["proj.weight"].shape[0])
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
        use_image_encoder=use_cnn,
        image_encoder_dim=image_encoder_dim,
        image_encoder_state_path=icfg.get("pretrained_encoder"),
        freeze_image_encoder=cfg["training"].get("freeze_image_encoder", False),
        patch_size=icfg.get("patch_size", 64),
        gene_decoder_state_path=gene_ckpt,
        n_latents=n_latents,
        freeze_decoder=gcfg.get("freeze_decoder", False),
        head=head,
        n_components=int(rcfg.get("pca_components", 20)),
        residual=bool(rcfg.get("enabled", False)),
        residual_gate=bool(mcfg.get("residual_gate", False)),
        tokenizer_projection=cfg["tokenizer"].get("projection", "mlp"),
        mixer=mcfg.get("mixer", "transformer"),
        mlp_hidden=int(mcfg.get("mlp_hidden", 256)),
    )


def uses_cnn_image_token(cfg: dict) -> bool:
    """True when the CT enters as a patch through CTImageEncoder (imaging.encoder: cnn).
    With imaging.encoder: fmcib it enters as precomputed features in a tokenizer group."""
    icfg = cfg.get("imaging", {}) or {}
    return bool(icfg.get("enabled", False)) and icfg.get("encoder", "cnn") == "cnn"
