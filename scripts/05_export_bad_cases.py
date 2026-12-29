#!/usr/bin/env python3
"""Day 5 CLI: Export diverse Bad Cases, confusion pairs, and Grad-CAM attribution grid."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from wafer_diag.data.ingest import ID_TO_CLASS
from wafer_diag.engine.explain import export_bad_case_grid, select_diverse_bad_cases
from wafer_diag.models.coord_resnet import CoordResNetSE
from wafer_diag.models.hybrid_vit import HybridWaferViT
from wafer_diag.utils.io import RaggedWaferStore, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Bad Cases and Grad-CAM attribution grid.")
    parser.add_argument("--meta", type=str, default="data/processed/wafer_meta.parquet")
    parser.add_argument("--raw-labeled-dir", type=str, default="data/processed/raw_labeled")
    parser.add_argument("--arch", type=str, default="coord_resnet", choices=["coord_resnet", "hybrid_vit"])
    parser.add_argument("--ckpt", type=str, default="checkpoints/torch/m1_coord_resnet_full_best.pt")
    parser.add_argument("--preds", type=str, default="data/processed/predictions/m1_coord_resnet_full_test_preds.parquet")
    parser.add_argument("--max-cases", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta_df = pd.read_parquet(args.meta)
    preds_df = pd.read_parquet(args.preds)
    store = RaggedWaferStore(args.raw_labeled_dir, mmap=True)

    # Top confusion pairs across full test set
    wrong = preds_df[preds_df["y_true"] != preds_df["y_pred"]].copy()
    wrong["true_class"] = wrong["y_true"].map(ID_TO_CLASS)
    wrong["pred_class"] = wrong["y_pred"].map(ID_TO_CLASS)
    pair_counts = (
        wrong.groupby(["true_class", "pred_class"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    bad_df = select_diverse_bad_cases(preds_df, meta_df, max_cases=args.max_cases)

    model = (
        CoordResNetSE(in_channels=5, num_classes=9)
        if args.arch == "coord_resnet"
        else HybridWaferViT(in_channels=5, num_classes=9)
    )
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"])

    fig_path = export_bad_case_grid(
        bad_df=bad_df,
        raw_store=store,
        model=model,
        use_coord_channels=True,
        device=device,
        out_path="reports/figures/fig05_bad_cases_gradcam.png",
    )

    payload = {
        "source_model": args.arch,
        "total_test_wafers": int(len(preds_df)),
        "total_errors": int(len(wrong)),
        "error_rate": round(len(wrong) / max(len(preds_df), 1), 5),
        "top_confusion_pairs": pair_counts.head(15).to_dict(orient="records"),
        "selected_cases": bad_df[
            [
                "wafer_id",
                "lot_name",
                "wafer_index",
                "map_h",
                "map_w",
                "n_valid_dies",
                "n_fail_dies",
                "fail_rate",
                "true_class",
                "pred_class",
                "confidence",
            ]
        ].to_dict(orient="records"),
    }
    save_json(payload, "reports/metrics/bad_cases.json")
    print(f"Exported {len(bad_df)} Bad Cases -> reports/metrics/bad_cases.json & {fig_path}")


if __name__ == "__main__":
    main()
