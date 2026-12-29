"""Grad-CAM visual attribution and automated Bad Case selection for Day 5 analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from wafer_diag.data.ingest import ID_TO_CLASS
from wafer_diag.data.preprocess import make_coord_channels, wafer_to_dual_channel


class WaferGradCAM:
    """Minimal hook-based Grad-CAM over ``model.gradcam_target_layer``."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        target_layer = model.gradcam_target_layer
        self._h1 = target_layer.register_forward_hook(self._save_act)
        self._h2 = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _module, _inp, output) -> None:
        self._activations = output.detach()

    def _save_grad(self, _module, _grad_inp, grad_out) -> None:
        self._gradients = grad_out[0].detach()

    def compute(self, x: torch.Tensor, target_class: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        score = logits[0, target_class]
        score.backward()
        assert self._activations is not None and self._gradients is not None
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        vmax = float(cam_np.max())
        return cam_np / vmax if vmax > 1e-8 else cam_np

    def close(self) -> None:
        self._h1.remove()
        self._h2.remove()


def select_diverse_bad_cases(
    preds_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    max_cases: int = 12,
) -> pd.DataFrame:
    """Pick high-signal failure modes: high-confidence errors, rare-class misses, small maps."""
    merged = preds_df.merge(
        meta_df[["wafer_id", "lot_name", "wafer_index", "map_h", "map_w", "n_valid_dies", "n_fail_dies", "fail_rate"]],
        on="wafer_id",
        how="left",
    )
    wrong = merged[merged["y_true"] != merged["y_pred"]].copy()
    wrong["true_class"] = wrong["y_true"].map(ID_TO_CLASS)
    wrong["pred_class"] = wrong["y_pred"].map(ID_TO_CLASS)

    selected_ids: list[int] = []
    buckets = [
        # 1. High-confidence systematic defect misclassifications (label noise / pattern ambiguity)
        wrong[(wrong["true_class"] != "none") & (wrong["pred_class"] != "none")].sort_values(
            "confidence", ascending=False
        ),
        # 2. Classic Scratch vs Loc / Edge-Loc confusion
        wrong[wrong["true_class"].isin(["Scratch", "Donut", "Near-full"])].sort_values(
            "confidence", ascending=False
        ),
        # 3. False negatives (missed systematic defect predicted as none)
        wrong[(wrong["true_class"] != "none") & (wrong["pred_class"] == "none")].sort_values(
            "confidence", ascending=False
        ),
        # 4. Small-resolution wafers (min side <= 26)
        wrong[np.minimum(wrong["map_h"], wrong["map_w"]) <= 26].sort_values(
            "confidence", ascending=False
        ),
    ]

    for bucket in buckets:
        for wid in bucket["wafer_id"].tolist():
            if wid not in selected_ids:
                selected_ids.append(int(wid))
            if len(selected_ids) >= max_cases:
                break
        if len(selected_ids) >= max_cases:
            break

    return wrong[wrong["wafer_id"].isin(selected_ids)].head(max_cases).reset_index(drop=True)


def export_bad_case_grid(
    bad_df: pd.DataFrame,
    raw_store: Any,
    model: torch.nn.Module,
    use_coord_channels: bool,
    device: torch.device,
    out_path: str | Path,
    image_size: int = 64,
) -> Path:
    """Render a compact visual grid of Bad Cases with Grad-CAM attribution."""
    n = len(bad_df)
    if n == 0:
        raise ValueError("No bad cases to visualize.")

    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 3.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    coords = make_coord_channels(image_size) if use_coord_channels else None
    cam_engine = WaferGradCAM(model.to(device).eval())

    try:
        for i, row in bad_df.iterrows():
            ax = axes_flat[i]
            raw = raw_store.get_by_wafer_id(int(row["wafer_id"]))
            dual = wafer_to_dual_channel(raw, target_size=image_size)
            inp_np = np.concatenate([dual, coords], axis=0) if coords is not None else dual
            x = torch.from_numpy(inp_np).unsqueeze(0).to(device)
            cam = cam_engine.compute(x, target_class=int(row["y_pred"]))

            # Display fail density channel with Grad-CAM overlay
            ax.imshow(dual[0], cmap="gray", alpha=0.25, vmin=0, vmax=1)
            ax.imshow(dual[1], cmap="Reds", alpha=0.75, vmin=0, vmax=1)
            ax.imshow(cam, cmap="viridis", alpha=0.38, vmin=0, vmax=1)
            ax.set_title(
                f"ID {int(row['wafer_id'])} ({int(row['map_h'])}x{int(row['map_w'])})\n"
                f"T:{row['true_class']} -> P:{row['pred_class']} ({row['confidence']:.2f})",
                fontsize=8.5,
            )
            ax.axis("off")

        for j in range(n, len(axes_flat)):
            axes_flat[j].axis("off")
    finally:
        cam_engine.close()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle("Bad Case Visual Attribution (Fail Density + Predicted-Class Grad-CAM)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
