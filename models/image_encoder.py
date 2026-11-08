"""
image_encoder.py
─────────────────────────────────────────────────────────────────────────────
Lightweight 3D CNN encoder that converts a 2-channel CT tumor patch into a
single d_model-dimensional token for the Transformer encoder.

  Input:  (B, 2, D, H, W)  — 2-channel patch, values in [0, 1]
            channel 0: HU-windowed CT crop resized to patch_size³
            channel 1: binary segmentation mask (tumor = 1, background = 0)
                       or all-ones if no mask was available for this patient
  Output: (B, d_model)     — image token, same dim as other encoder tokens

Architecture (3D ResNet-style):
  Conv3D(2→16) → BN → ReLU → MaxPool
  ResBlock(16→32, stride 2)
  ResBlock(32→64, stride 2)
  AdaptiveAvgPool3D(1) → Flatten → Dropout → Linear(64, d_model)

The only change from the 1-channel version: in_channels 1 → 2.
All downstream shapes are identical.

Parameter count: ~180K — very small, won't dominate GPU memory.

The image token is then inserted into the encoder token sequence in
RadiogenomicsTransformer alongside clinical and semantic tokens.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3D(nn.Module):
    """
    3D residual block: two 3×3×3 convolutions with a skip connection.
    If in_channels != out_channels or stride != 1, the skip path uses a
    1×1×1 conv to match dimensions.
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        stride:       int = 1,
    ):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3,
                               stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm3d(out_channels)

        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.skip(x)
        return F.relu(out, inplace=True)


class CTImageEncoder(nn.Module):
    """
    Lightweight 3D CNN encoder for 2-channel CT + mask tumor patches.

    Parameters
    ----------
    in_channels : int   — 2 (channel 0 = CT, channel 1 = mask)
    d_model     : int   — output token dimension (must match Transformer d_model)
    patch_size  : int   — cubic patch side length (default 64)
    dropout     : float — dropout before the final projection

    Forward:
        x : (B, 2, D, H, W) float32 tensor
        → (B, d_model) image token
    """

    def __init__(
        self,
        in_channels: int   = 2,
        d_model:     int   = 128,
        patch_size:  int   = 64,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.patch_size = patch_size

        # ── Stem ──────────────────────────────────────────────────────────────
        # (B,2,64,64,64)
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),   # /2 → (B,16,32,32,32)
        )

        # ── Residual blocks ───────────────────────────────────────────────────
        self.layer1 = ResBlock3D(16, 32, stride=2)   # → (B,32,8,8,8)
        self.layer2 = ResBlock3D(32, 64, stride=2)   # → (B,64,4,4,4)
        self.layer3 = ResBlock3D(64, 128, stride=2)   # → (B,128,2,2,2)
        self.layer4 = ResBlock3D(128, 256, stride=2)   # → (B,128,2,2,2)


        # ── Global average pooling + projection ───────────────────────────────
        # self.pool    = nn.AdaptiveAvgPool3d(1)        # → (B,128,1,1,1)
        # self.dropout = nn.Dropout(dropout)
        # self.proj    = nn.Linear(128, d_model)

        # self.norm    = nn.LayerNorm(d_model)

        # ── Global average pooling + projection ───────────────────────────────
        self.pool    = nn.AdaptiveAvgPool3d(1)        # → (B,64,1,1,1)
        self.dropout = nn.Dropout(dropout)
        self.proj    = nn.Linear(256, d_model)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 2, D, H, W)  — channel 0 = CT, channel 1 = mask
        returns : (B, d_model)
        """
        x = self.stem(x)    # (B, 16, D/2, H/2, W/2)
        x = self.layer1(x)  # (B, 32, D/4, H/4, W/4)
        x = self.layer2(x)  # (B, 64, D/8, H/8, W/8)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)    # (B, 64, 1, 1, 1)
        x = x.flatten(1)    # (B, 64)
        x = self.dropout(x)
        x = self.proj(x)    # (B, d_model)
        # x = self.norm(x)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick sanity check
    enc   = CTImageEncoder(in_channels=2, d_model=256, patch_size=64)
    dummy = torch.zeros(4, 2, 64, 64, 64)
    dummy[:, 0] = torch.rand(4, 64, 64, 64)   # CT channel
    dummy[:, 1] = (torch.rand(4, 64, 64, 64) > 0.8).float()  # sparse mask
    out   = enc(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
    print(f"Parameters: {enc.count_parameters():,}")
