"""
gene_decoder.py
─────────────────────────────────────────────────────────────────────────────
The gene side of the RadiogenomicsTransformer, as standalone modules so it can
be pretrained on external RNA-seq (TCGA) and then loaded into the full model.
See FEATURES.md.

  DecoderLayerWithAttention  pre-LN decoder layer that returns cross-attention
  decode_genes               gene queries → decoder layers → norm → head
  GeneDecoder                the four decoder parts under the SAME attribute
                             names as in RadiogenomicsTransformer
                             (gene_queries, decoder_layers, decoder_norm,
                             output_head), so state_dict keys match 1:1
  RNAEncoder                 (masked) expression vector → K latent tokens;
                             only used in pretraining and to make the
                             alignment targets
  LatentBridge               K learned queries cross-attend to the CT memory
                             → K latent tokens in the same space as RNAEncoder
"""

from __future__ import annotations

import torch
from torch import nn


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


def make_decoder_parts(n_genes: int, d_model: int, nhead: int, num_decoder_layers: int,
                       dim_feedforward: int, dropout: float, activation: str):
    """(gene_queries, decoder_layers, decoder_norm, output_head), initialised."""
    gene_queries = nn.Embedding(n_genes, d_model)
    nn.init.normal_(gene_queries.weight, std=0.02)
    decoder_layers = nn.ModuleList([
        DecoderLayerWithAttention(d_model, nhead, dim_feedforward, dropout, activation)
        for _ in range(num_decoder_layers)
    ])
    decoder_norm = nn.LayerNorm(d_model)
    output_head = nn.Sequential(
        nn.Linear(d_model, d_model // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_model // 2, 1),
    )
    for m in output_head.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return gene_queries, decoder_layers, decoder_norm, output_head


def decode_genes(gene_queries: nn.Embedding, decoder_layers: nn.ModuleList,
                 decoder_norm: nn.LayerNorm, output_head: nn.Module,
                 memory: torch.Tensor, gene_idx: torch.Tensor | None = None,
                 return_attention: bool = False):
    """
    memory   : (B, T, d)
    gene_idx : optional (G',) subset of query rows (pretraining samples genes);
               the decoder has no positional encoding over genes, so any subset
               is valid.
    Returns predictions (B, G') and a list of per-layer (B, G', T) attention maps.
    """
    q = gene_queries.weight if gene_idx is None else gene_queries(gene_idx)
    tgt = q.unsqueeze(0).expand(memory.size(0), -1, -1)
    attn_maps = []
    for layer in decoder_layers:
        tgt, w = layer(tgt, memory, need_weights=return_attention)
        if return_attention:
            attn_maps.append(w)
    return output_head(decoder_norm(tgt)).squeeze(-1), attn_maps


class GeneDecoder(nn.Module):
    """Standalone gene decoder; keys match RadiogenomicsTransformer's decoder parts."""

    def __init__(self, n_genes: int, d_model: int, nhead: int, num_decoder_layers: int,
                 dim_feedforward: int, dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()
        (self.gene_queries, self.decoder_layers,
         self.decoder_norm, self.output_head) = make_decoder_parts(
            n_genes, d_model, nhead, num_decoder_layers, dim_feedforward, dropout, activation)

    def forward(self, memory: torch.Tensor, gene_idx: torch.Tensor | None = None) -> torch.Tensor:
        return decode_genes(self.gene_queries, self.decoder_layers, self.decoder_norm,
                            self.output_head, memory, gene_idx)[0]


class RNAEncoder(nn.Module):
    """
    Expression vector over the pretraining vocabulary → K latent tokens.

    Input is [x * keep, keep] so the encoder knows which genes were masked
    (masked-autoencoder style). Output tokens are LayerNorm-ed, which also gives
    the alignment loss a fixed scale.
    """

    def __init__(self, n_genes: int, d_model: int, n_latents: int = 8,
                 hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.n_latents, self.d_model = n_latents, d_model
        self.net = nn.Sequential(
            nn.Linear(2 * n_genes, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_latents * d_model),
        )
        self.latent_pos = nn.Parameter(torch.zeros(1, n_latents, d_model))
        nn.init.trunc_normal_(self.latent_pos, std=0.02)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        if keep is None:
            keep = torch.ones_like(x)
        keep = keep.to(x.dtype)
        h = self.net(torch.cat([x * keep, keep], dim=-1))
        h = h.view(x.size(0), self.n_latents, self.d_model) + self.latent_pos
        return self.norm(h)


class LatentBridge(nn.Module):
    """
    Perceiver-style read-out: K learned latent queries cross-attend to the CT
    memory (radiomic tokens [+ image token]) and become the decoder memory.
    Trained to land in the RNAEncoder latent space via the alignment loss.
    """

    def __init__(self, d_model: int, nhead: int, n_latents: int = 8,
                 dim_feedforward: int = 512, dropout: float = 0.1):
        super().__init__()
        self.latents = nn.Parameter(torch.zeros(1, n_latents, d_model))
        nn.init.trunc_normal_(self.latents, std=0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, memory: torch.Tensor, return_attention: bool = False):
        """Returns (B, K, d) latents and, if requested, (B, K, T) attention (else None)."""
        q = self.latents.expand(memory.size(0), -1, -1)
        kv = self.norm_kv(memory)
        a, w = self.cross_attn(self.norm_q(q), kv, kv, need_weights=return_attention,
                               average_attn_weights=True)
        x = q + a
        x = x + self.ff(self.norm_ff(x))
        return self.norm_out(x), w


# ─────────────────────────────────────────────────────────────────────────────
# Alignment targets for fine-tuning
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_latent_targets(ckpt_path: str, rna_arr, gene_names: list[str],
                           idx_train) -> tuple:
    """
    Frozen pretrained RNAEncoder applied to the TRAIN patients' expression
    (log scale, NA→0, as loaded by utils.data_utils) → (n_train, K, d) targets
    for the alignment loss. Each vocabulary gene is standardised with the train
    patients' mean/std (same per-dataset z-scoring as in TCGA pretraining).
    Vocabulary genes missing from ``gene_names`` are fed as masked (flag 0).
    Test/val patients' RNA is never touched.
    Returns (latents, n_vocab_genes_present, vocab_size).
    """
    import numpy as np

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch, vocab = ckpt["arch"], ckpt["vocab"]
    col = {g: i for i, g in enumerate(gene_names)}
    present = np.array([g in col for g in vocab])
    x = np.zeros((len(idx_train), len(vocab)), dtype=np.float64)
    src = [col[g] for g in vocab if g in col]
    x[:, present] = rna_arr[np.ix_(idx_train, src)]
    mu, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    x = np.where(present, (x - mu) / np.maximum(sd, 1e-6), 0.0)

    enc = RNAEncoder(len(vocab), arch["d_model"], arch["n_latents"], arch["encoder_hidden"])
    enc.load_state_dict(ckpt["rna_encoder"])
    enc.eval()
    keep = torch.tensor(np.broadcast_to(present, x.shape).copy(), dtype=torch.float32)
    lat = enc(torch.tensor(x, dtype=torch.float32), keep)
    return lat.numpy(), int(present.sum()), len(vocab)
