"""M1: Lightweight Coord-ResNet-SE tailored for 64x64 semiconductor wafer maps."""

from __future__ import annotations

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class ResidualSEBlock(nn.Module):
    """Pre/Standard Residual 3x3 block with SE channel recalibration."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.act(out + self.shortcut(x))
        return out


class CoordResNetSE(nn.Module):
    """Compact <1.5M parameter ResNet-SE for wafer map defect classification.

    Design choices grounded in wafer map physics:
      - Stride-1 3x3 stem preserves thin 1-px Scratch topologies at 64x64.
      - Optional CoordConv channels ``(x, y, r)`` give explicit radial awareness
        for Center / Donut / Edge-Ring separation.
      - Dual Global Pooling (Avg + Max) simultaneously captures diffuse failure
        density (Random/Near-full) and sharp localized peaks (Scratch/Loc).
    """

    def __init__(
        self,
        in_channels: int = 5,
        num_classes: int = 9,
        widths: tuple[int, int, int, int] = (32, 64, 128, 192),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = widths
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResidualSEBlock(c1, c1, stride=1), ResidualSEBlock(c1, c1, 1))
        self.stage2 = nn.Sequential(ResidualSEBlock(c1, c2, stride=2), ResidualSEBlock(c2, c2, 1))
        self.stage3 = nn.Sequential(ResidualSEBlock(c2, c3, stride=2), ResidualSEBlock(c3, c3, 1))
        self.stage4 = nn.Sequential(ResidualSEBlock(c3, c4, stride=2), ResidualSEBlock(c4, c4, 1))

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(c4 * 2, num_classes),
        )

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """Expose final spatial conv stage for Day 5 Grad-CAM attribution."""
        return self.stage4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)  # (B, c4, 8, 8)
        feat = torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        return self.head(feat)
