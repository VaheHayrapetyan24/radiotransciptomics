"""
Radiomic feature tokenizer.

Turns the flat feature vector of a patient (CT semantic, clinical, PyRadiomics and,
optionally, FMCIB columns) into a sequence of tokens, one per enabled feature group of
``tokenizer.feature_groups`` in the config.

    input  : (B, n_features)       scaled feature vector
    output : (B, n_tokens, d_model)

Each group has its own projection into d_model; positional embeddings (learned,
sinusoidal or none) are added on top.
"""

from __future__ import annotations

import logging
import math

import torch
from torch import nn

logger = logging.getLogger(__name__)


def assign_feature_groups(feature_names: list[str], feature_groups: list[dict]
                          ) -> tuple[list[list[int]], list[str]]:
    """
    Assign feature columns to groups by exact (case-insensitive) keyword match.

    A feature belongs to the first group that lists it, even if that group is disabled
    (it is then dropped). The group flagged ``is_default: true`` collects every feature
    no other group claimed. Disabled and empty groups are left out of the result.

    Returns (column indices per group, group names).
    """
    claimed = [False] * len(feature_names)
    members_per_group: list[list[int]] = [[] for _ in feature_groups]
    default_group_pos = next(
        (pos for pos, group in enumerate(feature_groups) if group.get("is_default", False)), -1)

    for group_pos, group in enumerate(feature_groups):
        if group_pos == default_group_pos:
            continue
        keywords = {keyword.lower() for keyword in group.get("keywords", [])}
        group_enabled = group.get("enabled", True)
        for feature_pos, feature_name in enumerate(feature_names):
            if not claimed[feature_pos] and feature_name.lower() in keywords:
                claimed[feature_pos] = True
                if group_enabled:
                    members_per_group[group_pos].append(feature_pos)

    if default_group_pos >= 0 and feature_groups[default_group_pos].get("enabled", True):
        members_per_group[default_group_pos] = [
            pos for pos, is_claimed in enumerate(claimed) if not is_claimed]

    lowercase_names = {name.lower() for name in feature_names}
    for group in feature_groups:
        if group.get("enabled", True):
            missing = [kw for kw in group.get("keywords", []) if kw.lower() not in lowercase_names]
            if missing:
                logger.warning(f"Tokenizer group '{group['name']}': features not found "
                               f"in data: {missing}")

    non_empty = [(members, group["name"])
                 for members, group in zip(members_per_group, feature_groups) if members]
    return [members for members, _ in non_empty], [name for _, name in non_empty]


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", encoding.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.pe[:, :tokens.size(1), :]


class GroupProjection(nn.Module):
    """Projects the features of one group into d_model.

    kind = "mlp"    : Linear → GELU → Dropout → Linear → LayerNorm
    kind = "linear" : Linear → LayerNorm (far fewer parameters; for ~100 training patients)
    kind = "static" : no parameters. The group's features are copied into their own slot of
                      d_model (coordinates offset .. offset+n-1), followed by a constant 1 at
                      offset+n. Groups get disjoint slots, so the shared K/V projections
                      downstream can still weight every group separately; the constant keeps
                      the size of the feature vector after a per-token LayerNorm.
    """

    def __init__(self, in_features: int, d_model: int, dropout: float = 0.1, kind: str = "mlp",
                 offset: int = 0):
        super().__init__()
        self.kind = kind
        if kind == "static":
            if offset + in_features + 1 > d_model:
                raise ValueError(f"Static projection: slot {offset}..{offset + in_features} "
                                 f"does not fit in d_model = {d_model}")
            weight = torch.zeros(d_model, in_features)
            weight[offset + torch.arange(in_features), torch.arange(in_features)] = 1.0
            bias = torch.zeros(d_model)
            bias[offset + in_features] = 1.0
            self.register_buffer("weight", weight)
            self.register_buffer("bias", bias)
            self.proj = None
            return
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
            raise ValueError(f"tokenizer.projection must be 'mlp', 'linear' or 'static', got '{kind}'")
        for layer in self.proj:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, group_features: torch.Tensor) -> torch.Tensor:
        if self.kind == "static":
            return nn.functional.linear(group_features, self.weight, self.bias)
        return self.proj(group_features)   # (B, in_features) → (B, d_model)


class RadiomicTokenizer(nn.Module):
    """
    Parameters
    ----------
    feature_names  : names of the columns of the feature vector, in order
    feature_groups : ``tokenizer.feature_groups`` from the config
    d_model        : token dimension
    pos_encoding   : 'learned', 'sinusoidal' or 'none' (each group already has its own
                     projection, so position information is optional)
    dropout        : dropout of the projections and of the token sequence
    projection     : 'mlp', 'linear' or 'static' (see GroupProjection)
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
        self.feature_names = feature_names
        self.group_indices, self.group_names = assign_feature_groups(feature_names, feature_groups)
        self.n_tokens = len(self.group_indices)

        # static: each group's slot is its features + one constant coordinate
        slot_widths = [len(indices) + 1 for indices in self.group_indices]
        slot_offsets = [sum(slot_widths[:pos]) for pos in range(len(slot_widths))]
        if projection == "static" and sum(slot_widths) > d_model:
            raise ValueError(f"tokenizer.projection static needs d_model ≥ {sum(slot_widths)} "
                             f"(features + one constant per group), got {d_model}")
        self.projections = nn.ModuleList([
            GroupProjection(len(indices), d_model, dropout, kind=projection, offset=offset)
            for indices, offset in zip(self.group_indices, slot_offsets)
        ])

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

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: (B, n_features) → tokens: (B, n_tokens, d_model)"""
        tokens = torch.stack(
            [proj(features[:, indices]) for indices, proj in zip(self.group_indices, self.projections)],
            dim=1,
        )
        if self.pos_encoding == "learned":
            tokens = tokens + self.pos_embed.weight.unsqueeze(0)
        elif self.pos_encoding == "sinusoidal":
            tokens = self.pos_embed(tokens)
        return self.dropout(tokens)
