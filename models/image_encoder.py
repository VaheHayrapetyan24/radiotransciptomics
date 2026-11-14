"""
3D CNN encoder that turns a 2-channel CT tumour patch into one d_model-dimensional
token for the Transformer encoder (pretrained by scripts/ssl_pretraining/*).

  Input:  (B, 2, D, H, W)  — values in [0, 1]
            channel 0: HU-windowed CT crop
            channel 1: binary segmentation mask (tumour = 1, background = 0)
  Output: (B, d_model)     — image token

Architecture (3D ResNet-style), shapes for a 64³ patch:
  Conv3D(2→16) → BN → ReLU → MaxPool    (B, 16, 32, 32, 32)
  ResBlock(16→32,   stride 2)           (B, 32, 16, 16, 16)
  ResBlock(32→64,   stride 2)           (B, 64,  8,  8,  8)
  ResBlock(64→128,  stride 2)           (B, 128, 4,  4,  4)
  ResBlock(128→256, stride 2)           (B, 256, 2,  2,  2)
  AdaptiveAvgPool3D(1) → Flatten → Dropout → Linear(256, d_model)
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
    Parameters
    ----------
    in_channels : 2 (channel 0 = CT, channel 1 = mask)
    d_model     : output token dimension
    dropout     : dropout before the final projection
    """

    def __init__(self, in_channels: int = 2, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )
        self.layer1 = ResBlock3D(16, 32, stride=2)
        self.layer2 = ResBlock3D(32, 64, stride=2)
        self.layer3 = ResBlock3D(64, 128, stride=2)
        self.layer4 = ResBlock3D(128, 256, stride=2)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(256, d_model)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm3d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        """patch: (B, 2, D, H, W) → (B, d_model)"""
        x = self.stem(patch)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)    # (B, 256)
        return self.proj(self.dropout(x))
