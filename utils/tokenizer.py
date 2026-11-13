"""
tokenizer.py
─────────────────────────────────────────────────────────────────────────────
Radiomic Feature Tokenizer

Converts a flat radiomic feature vector into a sequence of group-level tokens,
each corresponding to a semantic/functional category (first_order, shape, GLCM,
GLRLM, GLSZM, semantic_morphology).

Architecture:
    Input: (B, F_ct)   — flat scaled radiomic vector
    Output: (B, T, d_model) — sequence of T token embeddings

Each group is projected from its raw features into a shared d_model embedding
space via a learnable linear layer + layer norm. Positional embeddings (learned
or sinusoidal) are added to give the Transformer encoder a sense of token order.

The tokenizer is the bridge between the classical radiomics domain and the
Transformer input format.
"""

from __future__ import annotations

import logging
import math

import torch
from torch import nn

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Sinusoidal Positional Encoding
# ─────────────────────────────────────────────────────────────────────────────

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)           # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────────────────────────────────────
# Group projection module
# ─────────────────────────────────────────────────────────────────────────────

class GroupProjection(nn.Module):
    """Projects a variable-length group of raw features into d_model dims.

    kind = "mlp"    : Linear → GELU → Dropout → Linear → LayerNorm
    kind = "linear" : Linear → LayerNorm (far fewer parameters; for ~100 training patients)
    """

    def __init__(self, in_features: int, d_model: int, dropout: float = 0.1,
                 kind: str = "mlp"):
        super().__init__()
        if kind == "mlp":
            self.proj = nn.Sequential(
                nn.Linear(in_features, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
        elif kind == "linear":
            self.proj = nn.Sequential(nn.Linear(in_features, d_model), nn.LayerNorm(d_model))
        else:
            raise ValueError(f"tokenizer.projection must be 'mlp' or 'linear', got '{kind}'")
        for m in self.proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_features) → (B, d_model)
        return self.proj(x)


# ─────────────────────────────────────────────────────────────────────────────
# Radiomic Feature Tokenizer
# ─────────────────────────────────────────────────────────────────────────────

class RadiomicTokenizer(nn.Module):
    """
    Groups radiomic features by semantic class and projects each group to a
    shared d_model dimension, producing a sequence of token embeddings.

    Parameters
    ----------
    feature_names  : list of str — names of columns in the radiomic vector (in order)
    feature_groups : list of dicts — each dict has 'name' and 'keywords' keys
                     (loaded from config.yaml tokenizer.feature_groups)
    d_model        : int — Transformer hidden dimension
    pos_encoding   : str — 'learned', 'sinusoidal' or 'none' (each group already has
                     its own projection, so position information is optional)
    dropout        : float
    projection     : str — 'mlp' or 'linear' (see GroupProjection)
    """

    def __init__(
        self,
        feature_names: list[str],
        feature_groups: list[dict],
        d_model: int = 256,
        pos_encoding: str = "learned",
        dropout: float = 0.1,
        projection: str = "mlp",
    ):
        super().__init__()
        self.d_model = d_model
        self.feature_names = feature_names
        self.feature_groups = feature_groups

        # ── Assign each feature to a group ────────────────────────────────────
        self.group_indices, self.group_names = self._assign_groups(
            feature_names, feature_groups
        )
        self.n_tokens = len(self.group_indices)


        # ── One projection module per group ───────────────────────────────────
        self.projections = nn.ModuleList([
            GroupProjection(len(indices), d_model, dropout, kind=projection)
            for indices in self.group_indices
        ])

        # ── Positional encoding ───────────────────────────────────────────────
        if pos_encoding not in ("learned", "sinusoidal", "none"):
            raise ValueError(f"Unknown pos_encoding '{pos_encoding}'")
        self.pos_encoding = pos_encoding
        if pos_encoding == "learned":
            self.pos_embed = nn.Embedding(self.n_tokens, d_model)
            nn.init.normal_(self.pos_embed.weight, std=0.02)
        elif pos_encoding == "sinusoidal":
            self.pos_embed = SinusoidalPositionalEncoding(d_model, max_len=max(64, self.n_tokens))
        else:
            self.pos_embed = None

        self.dropout = nn.Dropout(dropout)

    # ── Group assignment ──────────────────────────────────────────────────────

    def _assign_groups(
        self,
        feature_names: list[str],
        feature_groups: list[dict],
    ) -> tuple[list[list[int]], list[str]]:
        """
        Assigns column indices to groups based on keyword matching.
        The last group (semantic_morphology / catch-all) receives any unmatched features.
        Returns:
            group_indices : list of lists of int
            group_names   : list of str
        """
        n_groups = len(feature_groups)
        assigned = [False] * len(feature_names)
        group_idx: list[list[int]] = [[] for _ in range(n_groups)]

        default_group_idx = next(
            (idx for idx, group in enumerate(feature_groups) if group.get("is_default", False)),
            -1,
        )

        # Match all groups except the default/catch-all group.
        for g_idx, group in enumerate(feature_groups):
            if g_idx == default_group_idx:
                continue
            keywords = group.get("keywords", [])
            group_enabled = group.get("enabled", True)
            for f_idx, fname in enumerate(feature_names):
                if assigned[f_idx]:
                    continue
                if any(kw.lower() == fname.lower() for kw in keywords):
                    assigned[f_idx] = True
                    if group_enabled:
                        group_idx[g_idx].append(f_idx)

        # Catch-all: the group flagged with is_default=True gets everything remaining.
        if default_group_idx >= 0 and feature_groups[default_group_idx].get("enabled", True):
            for f_idx, is_assigned in enumerate(assigned):
                if is_assigned:
                    continue
                group_idx[default_group_idx].append(f_idx)
        # Warn about configured features that are not in the data
        lower_names = {f.lower() for f in feature_names}
        for group in feature_groups:
            if group.get("enabled", True):
                missing = [k for k in group.get("keywords", []) if k.lower() not in lower_names]
                if missing:
                    logger.warning(f"Tokenizer group '{group['name']}': features not found "
                                   f"in data: {missing}")

        # Remove empty groups
        non_empty = [(idx, grp["name"]) for idx, grp in zip(group_idx, feature_groups)
                     if len(idx) > 0]
        final_indices = [item[0] for item in non_empty]
        final_names   = [item[1] for item in non_empty]

        return final_indices, final_names

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, F_ct) — flat radiomic feature vector (pre-scaled)
        Returns: (B, T, d_model) — sequence of token embeddings
        """
        token_seq = torch.stack(
            [proj(x[:, idx]) for idx, proj in zip(self.group_indices, self.projections)],
            dim=1,
        )                                          # (B, T, d_model)

        if self.pos_encoding == "learned":
            token_seq = token_seq + self.pos_embed.weight.unsqueeze(0)
        elif self.pos_encoding == "sinusoidal":
            token_seq = self.pos_embed(token_seq)
        return self.dropout(token_seq)             # (B, T, d_model)

    def get_group_info(self) -> list[dict]:
        """Returns group metadata for interpretability reporting."""
        return [
            {
                "name": name,
                "n_features": len(indices),
                "feature_names": [self.feature_names[i] for i in indices],
            }
            for name, indices in zip(self.group_names, self.group_indices)
        ]
