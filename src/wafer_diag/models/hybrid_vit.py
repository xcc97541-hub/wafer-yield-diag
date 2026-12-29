"""M2: Lightweight Conv-Stem Hybrid CNN-Transformer for long-range wafer patterns."""

from __future__ import annotations

import torch
import torch.nn as nn


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HybridWaferViT(nn.Module):
    """Compact Conv-Stem + Pre-Norm Transformer Encoder (<2.0M params).

    A 3-stage convolutional stem preserves local fine-grained Scratch/Edge cues
    while downsampling ``64x64 -> 8x8`` (64 spatial tokens). A 4-layer Transformer
    then models global wafer-wide dependencies (Edge-Ring closure, Donut rings,
    cross-wafer Scratches) from Layer 1.
    """

    def __init__(
        self,
        in_channels: int = 5,
        num_classes: int = 9,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 384,
        dropout: float = 0.1,
        grid_size: int = 8,
    ) -> None:
        super().__init__()
        # 64 -> 32 -> 16 -> 8
        self.conv_stem = nn.Sequential(
            _ConvBlock(in_channels, 32, stride=2),
            _ConvBlock(32, 64, stride=2),
            _ConvBlock(64, d_model, stride=2),
        )
        n_tokens = grid_size * grid_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens + 1, d_model) * 0.02)
        self.embed_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, num_classes),
        )

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """Expose final conv-stem feature map (8x8) for unified Grad-CAM attribution."""
        return self.conv_stem[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.conv_stem(x)  # (B, d_model, 8, 8)
        bsz, d_model, _, _ = feat_map.shape
        tokens = feat_map.flatten(2).transpose(1, 2)  # (B, 64, d_model)
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls_tok, tokens], dim=1) + self.pos_embed
        seq = self.embed_drop(seq)
        seq = self.encoder(seq)
        seq = self.norm(seq)

        # Combine global [CLS] representation and mean spatial token summary
        cls_out = seq[:, 0]
        mean_out = seq[:, 1:].mean(dim=1)
        return self.head(torch.cat([cls_out, mean_out], dim=1))
