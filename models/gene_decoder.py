"""
The gene side of the RadiogenomicsTransformer, as standalone modules so it can
be pretrained on external RNA-seq (TCGA, scripts/pretrain_gene_decoder.py) and then
loaded into the full model. See FEATURES.md.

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
  compute_latent_targets     frozen RNAEncoder latents of the train patients
                             (targets of the alignment loss)
"""

from __future__ import annotations

import numpy as np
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
        normed_tgt = self.norm1(tgt)
        tgt = tgt + self.drop1(self.self_attn(normed_tgt, normed_tgt, normed_tgt, need_weights=False)[0])

        normed_tgt = self.norm2(tgt)
        cross_attn_out, cross_attn_weights = self.cross_attn(
            normed_tgt, memory, memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        tgt = tgt + self.drop2(cross_attn_out)

        tgt = tgt + self.drop3(self.ff(self.norm3(tgt)))
        return tgt, cross_attn_weights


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
    for module in output_head.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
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
    query_embeddings = gene_queries.weight if gene_idx is None else gene_queries(gene_idx)
    tgt = query_embeddings.unsqueeze(0).expand(memory.size(0), -1, -1)
    attention_maps = []
    for layer in decoder_layers:
        tgt, cross_attn_weights = layer(tgt, memory, need_weights=return_attention)
        if return_attention:
            attention_maps.append(cross_attn_weights)
    return output_head(decoder_norm(tgt)).squeeze(-1), attention_maps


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

    def forward(self, expression: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        if keep is None:
            keep = torch.ones_like(expression)
        keep = keep.to(expression.dtype)
        latents = self.net(torch.cat([expression * keep, keep], dim=-1))
        latents = latents.view(expression.size(0), self.n_latents, self.d_model) + self.latent_pos
        return self.norm(latents)


class LatentBridge(nn.Module):
    """
    Perceiver-style read-out: K learned latent queries cross-attend to the CT
    memory (radiomic tokens [+ image token]) and become the decoder memory.
    Trained to land in the RNAEncoder latent space via the alignment loss.
    feedforward=False drops the FFN block: cross-attention only (model.bridge_feedforward).
    """

    def __init__(self, d_model: int, nhead: int, n_latents: int = 8,
                 dim_feedforward: int = 512, dropout: float = 0.1, feedforward: bool = True):
        super().__init__()
        self.latents = nn.Parameter(torch.zeros(1, n_latents, d_model))
        nn.init.trunc_normal_(self.latents, std=0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_ff = self.ff = None
        if feedforward:
            self.norm_ff = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(
                nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(dim_feedforward, d_model),
            )
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, memory: torch.Tensor, return_attention: bool = False):
        """Returns (B, K, d) latents and, if requested, (B, K, T) attention (else None)."""
        queries = self.latents.expand(memory.size(0), -1, -1)
        normed_memory = self.norm_kv(memory)
        attn_out, attn_weights = self.cross_attn(self.norm_q(queries), normed_memory, normed_memory,
                                                 need_weights=return_attention,
                                                 average_attn_weights=True)
        latents = queries + attn_out
        if self.ff is not None:
            latents = latents + self.ff(self.norm_ff(latents))
        return self.norm_out(latents), attn_weights


# ─────────────────────────────────────────────────────────────────────────────
# Alignment targets for fine-tuning
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_latent_targets(checkpoint_path: str, expression: np.ndarray, gene_names: list[str],
                           idx_train: np.ndarray) -> tuple[np.ndarray, int, int]:
    """
    Frozen pretrained RNAEncoder applied to the TRAIN patients' expression
    (log scale, NA→0, as loaded by utils/data/loading.py) → (n_train, K, d) targets
    for the alignment loss. Each vocabulary gene is standardised with the train
    patients' mean/std (same per-dataset z-scoring as in TCGA pretraining).
    Vocabulary genes missing from ``gene_names`` are fed as masked (flag 0).
    Test/val patients' RNA is never touched.
    Returns (latents, n_vocab_genes_present, vocab_size).
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    arch, vocab = checkpoint["arch"], checkpoint["vocab"]
    gene_to_col = {gene: col for col, gene in enumerate(gene_names)}
    present = np.array([gene in gene_to_col for gene in vocab])
    vocab_expression = np.zeros((len(idx_train), len(vocab)), dtype=np.float64)
    source_cols = [gene_to_col[gene] for gene in vocab if gene in gene_to_col]
    vocab_expression[:, present] = expression[np.ix_(idx_train, source_cols)]
    train_mean = vocab_expression.mean(axis=0)
    train_std = vocab_expression.std(axis=0, ddof=1)
    vocab_expression = np.where(present, (vocab_expression - train_mean) / np.maximum(train_std, 1e-6), 0.0)

    rna_encoder = RNAEncoder(len(vocab), arch["d_model"], arch["n_latents"], arch["encoder_hidden"])
    rna_encoder.load_state_dict(checkpoint["rna_encoder"])
    rna_encoder.eval()
    keep = torch.tensor(np.broadcast_to(present, vocab_expression.shape).copy(), dtype=torch.float32)
    latents = rna_encoder(torch.tensor(vocab_expression, dtype=torch.float32), keep)
    return latents.numpy(), int(present.sum()), len(vocab)
