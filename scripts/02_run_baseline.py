#!/usr/bin/env python3
"""Day 2 CLI: Extract physics/spectral features and run M0 LightGBM + Leakage/Shortcut ablations."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from wafer_diag.data.ingest import CANONICAL_CLASSES
from wafer_diag.features.physics_spectral import (
    SIZE_SHORTCUT_FEATURES,
    extract_feature_matrix,
    get_feature_names,
)
from wafer_diag.models.lgbm_baseline import train_and_evaluate_lgbm
from wafer_diag.utils.io import RaggedWaferStore, load_yaml, save_json
from wafer_diag.utils.seed import set_global_seed


def _render_baseline_markdown(summary: dict) -> str:
    runs = summary["experiments"]
    lines = [
        "# Day 2 M0 Baseline (Physics/Spectral Features + LightGBM) & Ablations",
        "",
        f"- Feature extraction elapsed: `{summary['feature_extraction_seconds']:.1f} s` "
        f"(cached: `{summary['used_feature_cache']}`)",
        "",
        "## Headline Comparison (Test Set)",
        "",
        "| Experiment | Split | Feature Set | Macro-F1 | Defect Macro-F1 (8-cls) | Macro PR-AUC | Accuracy | ECE | Infer (ms/wafer) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for exp_name, payload in runs.items():
        te = payload["test"]
        lines.append(
            f"| `{exp_name}` | `{payload['split_col']}` | `{payload['feature_mode']}` ({payload['n_features']}d) | "
            f"**{te['macro_f1']:.4f}** | {te['defect_macro_f1']:.4f} | {te['macro_pr_auc']:.4f} | "
            f"{te['accuracy']:.4f} | {te['ece']:.4f} | {payload['test_infer_ms_per_wafer']:.4f} |"
        )

    primary = runs["m0_grouped_pure_physics"]["test"]["per_class"]
    lines.extend(
        [
            "",
            "## Per-Class Breakdown (`m0_grouped_pure_physics`, Leak-Free Test Set)",
            "",
            "| Class | Support | Precision | Recall | F1 | PR-AUC |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cls in CANONICAL_CLASSES:
        row = primary[cls]
        pr_auc = f"{row['pr_auc']:.4f}" if row["pr_auc"] is not None else "N/A"
        lines.append(
            f"| `{cls}` | {row['support']:,} | {row['precision']:.4f} | {row['recall']:.4f} | "
            f"{row['f1']:.4f} | {pr_auc} |"
        )

    lines.extend(
        [
            "",
            "## Top 12 Features by Gain (`m0_grouped_pure_physics`)",
            "",
            "| Rank | Feature | Gain |",
            "| ---: | :--- | ---: |",
        ]
    )
    for rank, item in enumerate(runs["m0_grouped_pure_physics"]["top_features_by_gain"][:12], 1):
        lines.append(f"| {rank} | `{item['feature']}` | {item['gain']:,.1f} |")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Day 2 physics-spectral LightGBM baseline.")
    parser.add_argument("--config", type=str, default="configs/baseline_lgbm.yaml")
    parser.add_argument("--force-recompute-features", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    set_global_seed(int(cfg["model"]["seed"]))

    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    model_cfg = cfg["model"]
    exp_cfg = cfg["experiments"]
    out_cfg = cfg["outputs"]

    meta_df = pd.read_parquet(data_cfg["meta_parquet"])
    store = RaggedWaferStore(data_cfg["raw_labeled_dir"], mmap=True)
    wafer_ids = np.asarray(store.wafer_ids, dtype=np.int64)

    cache_path = Path(feat_cfg["cache_path"])
    used_cache = False
    t_f0 = time.perf_counter()
    if cache_path.exists() and not args.force_recompute_features:
        print(f"[1/3] Loading cached feature matrix: {cache_path}")
        feat_df = pd.read_parquet(cache_path)
        used_cache = True
    else:
        print(f"[1/3] Extracting physics/spectral/morphology features for {len(store):,} wafers ...")
        feat_df = extract_feature_matrix(
            maps=store,
            wafer_ids=wafer_ids,
            fft_grid_size=int(feat_cfg["fft_grid_size"]),
            include_size_shortcut=True,  # store superset once for clean shortcut ablation
            n_jobs=int(feat_cfg.get("n_jobs", -1)),
            show_progress=True,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        feat_df.to_parquet(cache_path, index=False)
        print(f"Saved feature cache -> {cache_path}")
    feat_seconds = time.perf_counter() - t_f0

    merged = meta_df[
        ["wafer_id", "lot_name", "label_id", "failure_type", "split_grouped", "split_naive"]
    ].merge(feat_df, on="wafer_id", how="inner")

    pure_cols = get_feature_names(include_size_shortcut=False)
    shortcut_cols = pure_cols + list(SIZE_SHORTCUT_FEATURES)

    plan: list[tuple[str, str, str, list[str], bool]] = [
        ("m0_grouped_pure_physics", "split_grouped", "pure_physics", pure_cols, True),
    ]
    if exp_cfg.get("run_size_shortcut_ablation", True):
        plan.append(
            ("m0_grouped_with_size_shortcut", "split_grouped", "physics+dieSize", shortcut_cols, False)
        )
    if exp_cfg.get("run_naive_leakage_ablation", True):
        plan.append(
            ("m0_naive_split_leakage_control", "split_naive", "pure_physics", pure_cols, False)
        )

    results: dict[str, dict] = {}
    pred_dir = Path(out_cfg["predictions_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(out_cfg["checkpoint_dir"])

    print(f"[2/3] Running {len(plan)} LightGBM experiment(s) ...")
    for exp_name, split_col, feat_mode, cols, save_artifacts in plan:
        tr = merged[merged[split_col] == "train"]
        va = merged[merged[split_col] == "val"]
        te = merged[merged[split_col] == "test"]
        print(
            f"  -> {exp_name} ({split_col}, {len(cols)} features): "
            f"train={len(tr):,}, val={len(va):,}, test={len(te):,}"
        )

        _, res, _, te_probs = train_and_evaluate_lgbm(
            X_train=tr[cols],
            y_train=tr["label_id"].to_numpy(dtype=np.int64),
            X_val=va[cols],
            y_val=va["label_id"].to_numpy(dtype=np.int64),
            X_test=te[cols],
            y_test=te["label_id"].to_numpy(dtype=np.int64),
            model_cfg=model_cfg,
            save_model_path=(ckpt_dir / f"{exp_name}.lgb") if save_artifacts else None,
        )
        res["split_col"] = split_col
        res["feature_mode"] = feat_mode
        results[exp_name] = res

        print(
            f"     Test Macro-F1={res['test']['macro_f1']:.4f} | "
            f"Defect-8 Macro-F1={res['test']['defect_macro_f1']:.4f} | "
            f"Acc={res['test']['accuracy']:.4f} | ECE={res['test']['ece']:.4f}"
        )

        if save_artifacts:
            pred_df = pd.DataFrame(
                {
                    "wafer_id": te["wafer_id"].to_numpy(dtype=np.int64),
                    "y_true": te["label_id"].to_numpy(dtype=np.int64),
                    "y_pred": np.argmax(te_probs, axis=1).astype(np.int64),
                    "confidence": np.max(te_probs, axis=1).astype(np.float32),
                }
            )
            for c_idx, cname in enumerate(CANONICAL_CLASSES):
                pred_df[f"prob_{cname}"] = te_probs[:, c_idx].astype(np.float32)
            pred_df.to_parquet(pred_dir / f"{exp_name}_test_preds.parquet", index=False)

    summary = {
        "feature_extraction_seconds": round(feat_seconds, 2),
        "used_feature_cache": used_cache,
        "config": cfg,
        "experiments": results,
    }
    out_json = Path(out_cfg["metrics_dir"]) / "m0_baseline.json"
    save_json(summary, out_json)

    md_path = Path("reports/M0_BASELINE.md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_render_baseline_markdown(summary), encoding="utf-8")
    print(f"\n[3/3] Saved baseline JSON -> {out_json} and Markdown -> {md_path}")


if __name__ == "__main__":
    main()
