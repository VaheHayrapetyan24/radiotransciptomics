"""
RadiogenomicsTransformer — cross-modal encoder-decoder

  feature vector (B, F)         [+ optional CT patch (B, 2, D, H, W)]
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
``axes`` (k, G) are fixed gene axes (the TCGA PCA axes of the clinical offset)
and ``score_scale`` (k,) is the train-set std of the target's scores on them; both
are set per fold by ``set_lowrank_axes``. This is the non-linear counterpart of the
``tcga_pca`` baseline. It has no gene queries, decoder or cross-attention maps.

Residual gate (model.residual_gate, decoder head, clinical-residual mode): the
output is multiplied by a per-gene gate initialised to 0, so offset + network
starts exactly at the clinical offset. With the low-rank head the score layer is
zero-initialised in residual mode, which has the same effect.

Mixer ablations (model.mixer; default 'transformer'):
  'none' : no encoder layer (same as model.num_encoder_layers: 0).
           Low-rank head: token projections → mean over tokens → low-rank head.
           Decoder head: the tokens [+ image token] go straight to the latent bridge
           (or, without one, to the decoder as its memory).
  'mlp'  : low-rank head only. No tokens — the enabled groups' feature columns, concatenated →
           Linear(F, model.mlp_hidden) → GELU → Dropout → Linear(·, d_model) → low-rank head
"""

from __future__ import annotations

import logging

import torch
from torch import nn

from models.gene_decoder import LatentBridge, decode_genes, make_decoder_parts
from models.image_encoder import CTImageEncoder
from models.tokenizer import RadiomicTokenizer
from utils.config import uses_cnn_image_token

logger = logging.getLogger(__name__)


class RadiogenomicsTransformer(nn.Module):
    """
    Attention-driven cross-modal translation: features (+ CT patch) → expression.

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
    bridge_feedforward            : keep the FFN block of the latent bridge (False: cross-attention only)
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
        bridge_feedforward: bool = True,
    ):
        super().__init__()
        if head not in ("decoder", "lowrank"):
            raise ValueError(f"model.head must be 'decoder' or 'lowrank', got '{head}'")
        if mixer == "transformer" and num_encoder_layers == 0:
            mixer = "none"
        if mixer not in ("transformer", "none", "mlp"):
            raise ValueError(f"model.mixer must be 'transformer', 'none' or 'mlp', got '{mixer}'")
        # decoder head + mixer 'none': no encoder, the tokens go straight to the latent bridge
        # (or the decoder); the low-rank head pools them instead, without an image token
        if mixer == "mlp" and (head != "lowrank" or use_image_encoder):
            raise ValueError("model.mixer 'mlp' needs model.head: lowrank and no CNN image token")
        if mixer == "none" and head == "lowrank" and use_image_encoder:
            raise ValueError("model.mixer 'none' with the low-rank head needs no CNN image token")
        self.mixer = mixer
        self.d_model = d_model
        self.head = head

        self.tokenizer = RadiomicTokenizer(
            feature_names=feature_names,
            feature_groups=feature_groups,
            d_model=d_model,
            pos_encoding=pos_encoding,
            dropout=dropout,
            projection=tokenizer_projection,
        )

        self.use_image_encoder = use_image_encoder
        self.image_encoder_state_path = image_encoder_state_path
        self.freeze_image_encoder = use_image_encoder and freeze_image_encoder
        self.image_adapter = None
        if use_image_encoder:
            # The encoder keeps the output width it was pretrained with; a trainable
            # adapter maps it to d_model when the two differ.
            image_encoder_dim = image_encoder_dim or d_model
            self.image_encoder = CTImageEncoder(
                in_channels=2,   # ch0 = HU-windowed CT, ch1 = binary mask
                d_model=image_encoder_dim,
                dropout=dropout,
            )
            if image_encoder_dim != d_model:
                self.image_adapter = nn.Sequential(nn.Linear(image_encoder_dim, d_model),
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
            self.latent_bridge = (LatentBridge(d_model, nhead, n_latents, dim_feedforward, dropout,
                                               feedforward=bridge_feedforward)
                                  if n_latents > 0 else None)
            self.freeze_decoder = freeze_decoder and gene_decoder_state_path is not None
            if residual and residual_gate:
                self.residual_gate = nn.Parameter(torch.zeros(n_genes))

        if self.freeze_image_encoder:
            self.image_encoder.requires_grad_(False)
        if self.freeze_decoder:
            # gene_queries stay trainable: genes outside the TCGA vocabulary need to learn theirs
            for module in self.pretrained_decoder_modules():
                module.requires_grad_(False)

    def pretrained_decoder_modules(self) -> list[nn.Module]:
        """The decoder parts loaded from the TCGA checkpoint (frozen with freeze_decoder)."""
        if self.head == "lowrank":
            return []
        return [self.decoder_layers, self.decoder_norm, self.output_head]

    def decoder_parameters(self) -> list[nn.Parameter]:
        """Gene-side parameters (own learning rate when a pretrained decoder is loaded)."""
        if self.head == "lowrank":
            return []
        modules = [self.gene_queries, *self.pretrained_decoder_modules()]
        return [param for module in modules for param in module.parameters()]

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
        checkpoint = torch.load(self.gene_decoder_state_path, map_location="cpu", weights_only=False)
        checkpoint_arch = checkpoint["arch"]
        model_arch = {"d_model": self.d_model,
                      "nhead": self.decoder_layers[0].self_attn.num_heads,
                      "num_decoder_layers": len(self.decoder_layers),
                      "dim_feedforward": self.decoder_layers[0].ff[0].out_features,
                      "n_latents": self.latent_bridge.latents.size(1) if self.latent_bridge else 0}
        arch_mismatches = {key: (checkpoint_arch[key], value) for key, value in model_arch.items()
                           if checkpoint_arch[key] != value}
        if arch_mismatches:
            raise ValueError(f"Gene-decoder checkpoint does not match the model "
                             f"(checkpoint, model): {arch_mismatches}. Re-run "
                             f"scripts/pretrain_gene_decoder.py with the current config.")

        state = checkpoint["gene_decoder"]
        for module_name in ("decoder_layers", "decoder_norm", "output_head"):
            prefix = module_name + "."
            module_state = {key[len(prefix):]: value for key, value in state.items()
                            if key.startswith(prefix)}
            getattr(self, module_name).load_state_dict(module_state)

        vocab_pos = {gene: pos for pos, gene in enumerate(checkpoint["vocab"])}
        pretrained_queries = state["gene_queries.weight"]
        vocab_matches = [(gene_pos, vocab_pos[gene]) for gene_pos, gene in enumerate(gene_names)
                         if gene in vocab_pos]
        with torch.no_grad():
            for gene_pos, pretrained_pos in vocab_matches:
                self.gene_queries.weight[gene_pos] = pretrained_queries[pretrained_pos]
        return {"n_genes": len(gene_names), "n_pretrained_queries": len(vocab_matches)}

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

    def set_training_stage(self, stage: str) -> None:
        """
        Two-stage training (training.two_stage):
          "align"   : gene queries frozen; everything up to the latent bridge trains
                      (except parts frozen by config) on the alignment loss
          "queries" : everything frozen except the gene queries; the whole network runs
                      in eval mode (no dropout, fixed BN) so the latents are deterministic
        """
        if self.head == "lowrank" or self.latent_bridge is None:
            raise ValueError("Two-stage training needs head: decoder with a latent bridge")
        if stage == "align":
            # The alignment loss acts on the bridge output, upstream of the whole gene side,
            # so nothing there gets a gradient. Freeze it so AdamW's decoupled weight decay
            # does not shrink it either. Two-stage training therefore always keeps the
            # pretrained decoder fixed, whatever gene_pretraining.freeze_decoder says.
            if not self.freeze_decoder:
                logger.warning("Two-stage training keeps the pretrained decoder frozen: "
                               "gene_pretraining.freeze_decoder: false and "
                               "decoder_learning_rate are ignored")
            self.gene_queries.requires_grad_(False)
            for module in self.pretrained_decoder_modules():
                module.requires_grad_(False)
            if self.residual_gate is not None:
                self.residual_gate.requires_grad_(False)
            self.queries_only = False
        elif stage == "queries":
            self.requires_grad_(False)
            self.gene_queries.requires_grad_(True)
            self.queries_only = True
        else:
            raise ValueError(f"Unknown training stage: {stage}")

    def train(self, mode: bool = True):
        """Keep frozen parts in eval mode (fixed BN statistics, no dropout)."""
        if getattr(self, "queries_only", False):
            # only the gene queries (an embedding table) train: no part needs train mode
            return super().train(False)
        super().train(mode)
        if self.freeze_image_encoder:
            self.image_encoder.eval()
        if self.freeze_decoder:
            for module in self.pretrained_decoder_modules():
                module.eval()
        return self

    def _lowrank_output(self, pooled: torch.Tensor, return_attention: bool) -> dict[str, torch.Tensor]:
        """Low-rank head: standardised scores (B, k) → predictions (B, G) on the fixed axes."""
        if return_attention:
            raise ValueError("The low-rank head has no gene→token cross-attention maps")
        scores = self.score_head(pooled)
        return {"scores": scores, "predictions": (scores * self.score_scale) @ self.axes}

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(
        self,
        ct_features: torch.Tensor,
        ct_patch: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        ct_features : (B, F) scaled feature vector
        ct_patch    : (B, 2, D, H, W) — ch0 HU-windowed CT in [0, 1], ch1 mask
        Returns {'predictions': (B, G)}, 'latents': (B, K, d) when a LatentBridge
        is used, and, with return_attention, 'cross_attention':
        (B, G, T[+1], n_dec_layers) averaged over heads.
        Low-rank head: {'predictions': (B, G), 'scores': (B, k)}; no attention maps.
        """
        if self.mixer == "mlp":       # ablation: no tokens
            return self._lowrank_output(self.mlp(ct_features[:, self.mlp_idx]), return_attention)
        if self.mixer == "none" and self.head == "lowrank":   # ablation: tokens without attention
            return self._lowrank_output(self.tokenizer(ct_features).mean(dim=1), return_attention)

        tokens = self.tokenizer(ct_features)                          # (B, T, d)

        if self.use_image_encoder:
            if ct_patch is None:
                raise ValueError("use_image_encoder=True but no ct_patch was given")
            image_embedding = self.image_encoder(ct_patch)
            if self.image_adapter is not None:
                image_embedding = self.image_adapter(image_embedding)
            image_token = image_embedding.unsqueeze(1) + self.image_pos_emb
            tokens = torch.cat([tokens, image_token], dim=1)          # (B, T+1, d)

        memory = self.encoder(tokens) if self.encoder is not None else tokens   # mixer 'none'
        if self.head == "lowrank":
            return self._lowrank_output(memory.mean(dim=1), return_attention)

        output = {}
        latent_to_token_attention = None
        if self.latent_bridge is not None:
            memory, latent_to_token_attention = self.latent_bridge(memory, return_attention)  # (B, K, d)
            output["latents"] = memory

        preds, attention_maps = decode_genes(self.gene_queries, self.decoder_layers,
                                             self.decoder_norm, self.output_head,
                                             memory, return_attention=return_attention)
        if self.residual_gate is not None:
            preds = preds * self.residual_gate
        output["predictions"] = preds                                 # (B, G)
        if return_attention:
            if latent_to_token_attention is not None:   # gene→latent @ latent→token = gene→token
                attention_maps = [gene_to_latent @ latent_to_token_attention
                                  for gene_to_latent in attention_maps]
            output["cross_attention"] = torch.stack(attention_maps, dim=-1)
        return output


def build_transformer_model(cfg: dict, feature_names: list[str], n_genes: int) -> RadiogenomicsTransformer:
    model_cfg = cfg["model"]
    imaging_cfg = cfg.get("imaging", {}) or {}
    pretrain_cfg = cfg.get("gene_pretraining", {}) or {}
    residual_cfg = cfg.get("residual", {}) or {}
    head = model_cfg.get("head", "decoder")
    # the low-rank head has no decoder: the checkpoint then only defines the gene vocabulary
    gene_checkpoint = pretrain_cfg.get("checkpoint") if head == "decoder" else None
    n_latents = 0
    if gene_checkpoint:
        n_latents = int(torch.load(gene_checkpoint, map_location="cpu",
                                   weights_only=False)["arch"]["n_latents"])
    use_cnn = uses_cnn_image_token(cfg)
    image_encoder_dim = None
    if use_cnn and imaging_cfg.get("pretrained_encoder"):
        # output width the encoder was pretrained with (may differ from model.d_model)
        state = torch.load(imaging_cfg["pretrained_encoder"], map_location="cpu", weights_only=True)
        image_encoder_dim = int(state["proj.weight"].shape[0])
    return RadiogenomicsTransformer(
        feature_names=feature_names,
        feature_groups=cfg["tokenizer"]["feature_groups"],
        n_genes=n_genes,
        d_model=model_cfg["d_model"],
        nhead=model_cfg["nhead"],
        num_encoder_layers=model_cfg["num_encoder_layers"],
        num_decoder_layers=model_cfg["num_decoder_layers"],
        dim_feedforward=model_cfg["dim_feedforward"],
        dropout=model_cfg["dropout"],
        activation=model_cfg.get("activation", "gelu"),
        pos_encoding=model_cfg.get("pos_encoding", "learned"),
        use_image_encoder=use_cnn,
        image_encoder_dim=image_encoder_dim,
        image_encoder_state_path=imaging_cfg.get("pretrained_encoder"),
        freeze_image_encoder=cfg["training"].get("freeze_image_encoder", False),
        gene_decoder_state_path=gene_checkpoint,
        n_latents=n_latents,
        freeze_decoder=pretrain_cfg.get("freeze_decoder", False),
        head=head,
        n_components=int(residual_cfg.get("pca_components", 20)),
        residual=bool(residual_cfg.get("enabled", False)),
        residual_gate=bool(model_cfg.get("residual_gate", False)),
        tokenizer_projection=cfg["tokenizer"].get("projection", "mlp"),
        mixer=model_cfg.get("mixer", "transformer"),
        mlp_hidden=int(model_cfg.get("mlp_hidden", 256)),
        bridge_feedforward=bool(model_cfg.get("bridge_feedforward", True)),
    )
