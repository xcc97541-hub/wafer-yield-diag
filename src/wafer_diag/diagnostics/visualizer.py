"""Publication-grade figure generation for ablations, low-SNR stress, and SQL yield diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wafer_diag.data.ingest import CANONICAL_CLASSES

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def plot_ablation_comparison(
    m0_json: dict[str, Any] | None,
    torch_json: dict[str, Any] | None,
    out_path: str | Path,
) -> Path:
    """Plot Macro-F1 & Defect-8 Macro-F1 across M0, M1 ablations, and M2."""
    labels: list[str] = []
    macro_f1s: list[float] = []
    def8_f1s: list[float] = []

    if m0_json:
        for k in ("m0_grouped_pure_physics", "m0_grouped_with_size_shortcut", "m0_naive_split_leakage_control"):
            if k in m0_json.get("experiments", {}):
                te = m0_json["experiments"][k]["test"]
                short = {
                    "m0_grouped_pure_physics": "M0 LGBM\n(Leak-Free, Physics)",
                    "m0_grouped_with_size_shortcut": "M0 LGBM\n(+dieSize Shortcut)",
                    "m0_naive_split_leakage_control": "M0 LGBM\n(Naive Leak Split)",
                }[k]
                labels.append(short)
                macro_f1s.append(te["macro_f1"])
                def8_f1s.append(te["defect_macro_f1"])

    if torch_json:
        order = [
            ("m1_ablation_plain_ce", "M1 ResNet\n(Plain CE)"),
            ("m1_ablation_no_d4", "M1 ResNet\n(No D4 Aug)"),
            ("m1_ablation_no_coord", "M1 ResNet\n(No CoordConv)"),
            ("m1_coord_resnet_full", "M1 Coord-ResNet\n(Full)"),
            ("m2_hybrid_vit_full", "M2 Hybrid ViT\n(Full)"),
        ]
        for k, short in order:
            if k in torch_json.get("experiments", {}):
                te = torch_json["experiments"][k]["test"]
                labels.append(short)
                macro_f1s.append(te["macro_f1"])
                def8_f1s.append(te["defect_macro_f1"])

    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, macro_f1s, width=w, label="9-Class Macro-F1", color="#2563eb")
    b2 = ax.bar(x + w / 2, def8_f1s, width=w, label="8-Defect Macro-F1 (excl. none)", color="#0d9488")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.01,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.0, min(1.08, max(macro_f1s + def8_f1s, default=0.9) + 0.12))
    ax.set_ylabel("F1 Score")
    ax.set_title("WM-811K Model & Controlled Ablation Comparison (Test Set)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_low_snr_curves(stress_json: dict[str, Any], out_path: str | Path) -> Path:
    """Plot Macro-F1 degradation & ECE calibration drift across 0%..20% random-die noise."""
    levels = sorted(stress_json["levels"].values(), key=lambda d: d["noise_rate"])
    rates = [int(round(d["noise_rate"] * 100)) for d in levels]
    model_names = list(levels[0]["models"].keys()) if levels else []

    pretty = {
        "m0_lgbm_pure_physics": ("M0 LightGBM (Physics/FFT)", "#64748b", "o"),
        "m1_coord_resnet_full": ("M1 Coord-ResNet-SE", "#2563eb", "s"),
        "m2_hybrid_vit_full": ("M2 Hybrid CNN-Transformer", "#dc2626", "^"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for m in model_names:
        label, color, marker = pretty.get(m, (m, None, "o"))
        f1s = [d["models"][m]["macro_f1"] for d in levels]
        eces = [d["models"][m]["ece"] for d in levels]
        axes[0].plot(rates, f1s, marker=marker, linewidth=2.0, label=label, color=color)
        axes[1].plot(rates, eces, marker=marker, linewidth=2.0, label=label, color=color)

    axes[0].set_title("Low-SNR Robustness: 9-Class Macro-F1")
    axes[0].set_xlabel("Injected Random Healthy-Die Fail Noise (%)")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_xticks(rates)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.5)

    axes[1].set_title("Confidence Calibration Drift (ECE, Lower = Better)")
    axes[1].set_xlabel("Injected Random Healthy-Die Fail Noise (%)")
    axes[1].set_ylabel("Expected Calibration Error (ECE)")
    axes[1].set_xticks(rates)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8.5)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_confusion_matrices(
    cm_dict: dict[str, list[list[int]]],
    out_path: str | Path,
) -> Path:
    """Plot side-by-side row-normalized 9x9 confusion matrices."""
    n = len(cm_dict)
    fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 5.2))
    if n == 1:
        axes = [axes]

    for ax, (title, cm_raw) in zip(axes, cm_dict.items()):
        cm = np.asarray(cm_raw, dtype=np.float64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_norm = cm / row_sums
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.set_xticks(range(len(CANONICAL_CLASSES)))
        ax.set_yticks(range(len(CANONICAL_CLASSES)))
        ax.set_xticklabels(CANONICAL_CLASSES, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(CANONICAL_CLASSES, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        for i in range(len(CANONICAL_CLASSES)):
            for j in range(len(CANONICAL_CLASSES)):
                val = cm_norm[i, j]
                if val >= 0.01:
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if val > 0.55 else "black",
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_sql_yield_dashboard(
    tables: dict[str, pd.DataFrame],
    out_path: str | Path,
) -> Path:
    """Plot 3-panel semiconductor Yield Engineering SQL dashboard."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # Panel A: FOUP Slot 1..25 Yield Profile
    foup = tables["03_foup_slot_effect"]
    if len(foup):
        colors = [
            "#dc2626" if z != "INTERIOR (3-23)" else "#2563eb" for z in foup["slot_zone"]
        ]
        axes[0].bar(foup["foup_slot"], foup["yield_delta_pct_pts"], color=colors, alpha=0.85)
        axes[0].axhline(0.0, color="black", linewidth=0.9)
        axes[0].set_title("FOUP Slot (1–25) Yield Delta vs Global Mean")
        axes[0].set_xlabel("FOUP Slot (waferIndex)")
        axes[0].set_ylabel("Yield Delta (percentage points)")
        axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Systematic Excess vs Random Die-Loss Pareto (defect classes)
    pareto = tables["04_systematic_vs_random"]
    pareto_def = pareto[pareto["failure_type"] != "none"].copy()
    if len(pareto_def):
        y_pos = np.arange(len(pareto_def))
        sys_m = pareto_def["est_systematic_excess_lost_dies"] / 1e6
        rnd_m = pareto_def["est_random_lost_dies"] / 1e6
        axes[1].barh(y_pos, sys_m, label="Systematic Excess Loss", color="#dc2626", alpha=0.85)
        axes[1].barh(y_pos, rnd_m, left=sys_m, label="Random Baseline Loss", color="#94a3b8", alpha=0.85)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(pareto_def["failure_type"])
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Lost Dies (Millions)")
        axes[1].set_title("Yield Loss Pareto by Defect Mode")
        axes[1].legend(frameon=False, fontsize=8)
        axes[1].grid(axis="x", alpha=0.25)

    # Panel C: SPC Excursion Severity Distribution
    spc = tables["02_product_drift_spc"]
    if len(spc):
        top_prods = spc["product_grid"].value_counts().head(8)
        axes[2].barh(np.arange(len(top_prods)), top_prods.values, color="#d97706", alpha=0.85)
        axes[2].set_yticks(np.arange(len(top_prods)))
        axes[2].set_yticklabels(top_prods.index)
        axes[2].invert_yaxis()
        axes[2].set_xlabel("SPC Alert Lot Count (<= -2σ)")
        axes[2].set_title("Top Product Reticles by Causal SPC Alerts")
        axes[2].grid(axis="x", alpha=0.25)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
