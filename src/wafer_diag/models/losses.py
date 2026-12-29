"""Class-balanced Focal Loss and class-weighting schemes for severe long-tail imbalance."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(
    class_counts: np.ndarray,
    mode: str = "inv_pow",
    beta: float = 0.999,
    power: float = 0.25,
) -> torch.Tensor:
    """Compute normalized per-class weights from training class frequencies.

    Modes:
      - ``none``: uniform weights (all 1.0)
      - ``inv_pow``: ``w_c ∝ N_c^{-power}`` (default ``power=0.25`` gives ~5.6x boost
        at 1000:1 imbalance without collapsing majority-class precision or ECE)
      - ``inv_sqrt``: ``w_c ∝ N_c^{-0.5}``
      - ``effective_num``: Cui et al. (CVPR 2019), ``w_c = (1 - beta) / (1 - beta^N_c)``
    """
    counts = np.asarray(class_counts, dtype=np.float64)
    n_classes = len(counts)
    if mode == "none":
        w = np.ones(n_classes, dtype=np.float64)
    elif mode == "inv_pow":
        w = np.power(np.maximum(counts, 1.0), -float(power))
    elif mode == "inv_sqrt":
        w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    elif mode == "effective_num":
        eff = 1.0 - np.power(beta, np.maximum(counts, 1.0))
        w = (1.0 - beta) / np.maximum(eff, 1e-12)
    else:
        raise ValueError(f"Unsupported class weight mode: {mode}")

    present = counts > 0
    if np.any(present):
        w = w / np.mean(w[present])
    return torch.tensor(w, dtype=torch.float32)


class ClassBalancedFocalLoss(nn.Module):
    """Numerically stable Class-Balanced Focal Loss with optional label smoothing.

    Setting ``gamma=0.0`` and ``alpha=None`` recovers standard CrossEntropyLoss.
    """

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-7, max=1.0)
        focal_factor = (1.0 - pt).pow(self.gamma) if self.gamma > 0.0 else 1.0

        ce = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        loss = focal_factor * ce

        if self.alpha is not None:
            sample_weights = self.alpha.to(logits.device)[targets]
            loss = loss * sample_weights

        return loss.mean()
