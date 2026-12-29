#!/usr/bin/env python3
"""Day 4 CLI: Low-SNR stress benchmark + 5 DuckDB SQL yield diagnostics + core figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wafer_diag.data.ingest import ID_TO_CLASS
from wafer_diag.diagnostics.duck_runner import (
    render_sql_diagnostics_markdown,
    run_duckdb_diagnostics,
    summarize_sql_metrics,
)
from wafer_diag.diagnostics.visualizer import (
    plot_ablation_comparison,
    plot_confusion_matrices,
    plot_low_snr_curves,
    plot_sql_yield_dashboard,
)
from wafer_diag.engine.stress_test import run_low_snr_stress_benchmark
from wafer_diag.utils.io import RaggedWaferStore, save_json


def _render_stress_markdown(stress: dict) -> str:
    levels = sorted(stress["levels"].values(), key=lambda d: d["noise_rate"])
    models = list(levels[0]["models"].keys()) if levels else []
    lines = [
        "# Day 4 Low-SNR Random-Die Noise Stress Test",
        "",
        f"- Test set size (leak-free `split_grouped`): `{stress['n_test_wafers']:,}` wafers",
        "",
        "| Model | 0% Noise Macro-F1 | 5% Noise Macro-F1 | 10% Noise Macro-F1 | 20% Noise Macro-F1 | Drop (0%->20%) | 20% Noise ECE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in models:
        f1_map = {int(round(d["noise_rate"] * 100)): d["models"][m]["macro_f1"] for d in levels}
        ece20 = levels[-1]["models"][m]["ece"]
        f0 = f1_map.get(0, 0.0)
        f5 = f1_map.get(5, 0.0)
        f10 = f1_map.get(10, 0.0)
        f20 = f1_map.get(20, 0.0)
        lines.append(
            f"| `{m}` | {f0:.4f} | {f5:.4f} | {f10:.4f} | {f20:.4f} | {f20 - f0:+.4f} | {ece20:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Day 4 low-SNR stress test and DuckDB SQL diagnostics.")
    parser.add_argument("--meta", type=str, default="data/processed/wafer_meta.parquet")
    parser.add_argument("--raw-labeled-dir", type=str, default="data/processed/raw_labeled")
    parser.add_argument("--sql-dir", type=str, default="sql")
    parser.add_argument("--skip-stress", action="store_true")
    parser.add_argument("--max-stress-wafers", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics_dir = Path("reports/metrics")
    figures_dir = Path("reports/figures")
    sql_csv_dir = Path("reports/sql_outputs")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. DuckDB SQL Yield & Drift Diagnostics across full 811K wafers
    print("[1/3] Running 5 industrial DuckDB SQL diagnostic queries ...")
    # Optional: join best model's predictions if available
    preds_join_path: Path | None = None
    for cand in (
        Path("data/processed/predictions/m1_coord_resnet_full_test_preds.parquet"),
        Path("data/processed/predictions/m2_hybrid_vit_full_test_preds.parquet"),
        Path("data/processed/predictions/m0_grouped_pure_physics_test_preds.parquet"),
    ):
        if cand.exists():
            tmp_df = pd.read_parquet(cand)
            tmp_df["pred_class"] = tmp_df["y_pred"].map(ID_TO_CLASS)
            preds_join_path = Path("data/processed/predictions/_sql_model_preds.parquet")
            tmp_df[["wafer_id", "pred_class", "confidence"]].to_parquet(preds_join_path, index=False)
            break

    tables = run_duckdb_diagnostics(
        meta_parquet=args.meta,
        sql_dir=args.sql_dir,
        out_dir=sql_csv_dir,
        model_preds_parquet=preds_join_path,
    )
    sql_md = render_sql_diagnostics_markdown(tables)
    Path("reports/SQL_YIELD_DIAGNOSTICS.md").write_text(sql_md, encoding="utf-8")
    save_json(summarize_sql_metrics(tables), metrics_dir / "sql_diagnostics_summary.json")
    plot_sql_yield_dashboard(tables, figures_dir / "fig04_sql_yield_diagnostics.png")
    print("Saved SQL diagnostics -> reports/SQL_YIELD_DIAGNOSTICS.md & fig04_sql_yield_diagnostics.png")

    # 2. Low-SNR Controlled Noise Stress Benchmark
    stress_json_path = metrics_dir / "low_snr_stress.json"
    if not args.skip_stress:
        print("[2/3] Running Low-SNR noise stress test (0% / 5% / 10% / 20%) ...")
        meta_df = pd.read_parquet(args.meta)
        store = RaggedWaferStore(args.raw_labeled_dir, mmap=True)
        raw_ids = np.asarray(store.wafer_ids, dtype=np.int64)
        meta_aligned = meta_df.set_index("wafer_id").loc[raw_ids].reset_index()

        test_pos = np.where(meta_aligned["split_grouped"].to_numpy() == "test")[0]
        if args.max_stress_wafers is not None:
            test_pos = test_pos[: args.max_stress_wafers]

        test_raw_maps = [store[int(p)] for p in test_pos]
        test_wids = raw_ids[test_pos]
        y_test = meta_aligned["label_id"].to_numpy(dtype=np.int64)[test_pos]

        stress = run_low_snr_stress_benchmark(
            test_raw_maps=test_raw_maps,
            test_wafer_ids=test_wids,
            y_test=y_test,
            noise_levels=(0.0, 0.05, 0.10, 0.20),
            lgbm_model_path=Path("checkpoints/m0_lgbm/m0_grouped_pure_physics.lgb"),
            torch_models={
                "m1_coord_resnet_full": (
                    "coord_resnet",
                    Path("checkpoints/torch/m1_coord_resnet_full_best.pt"),
                    5,
                ),
                "m2_hybrid_vit_full": (
                    "hybrid_vit",
                    Path("checkpoints/torch/m2_hybrid_vit_full_best.pt"),
                    5,
                ),
            },
        )
        save_json(stress, stress_json_path)
        Path("reports/LOW_SNR_STRESS.md").write_text(_render_stress_markdown(stress), encoding="utf-8")
        plot_low_snr_curves(stress, figures_dir / "fig02_low_snr_degradation.png")
        print("Saved low-SNR stress report & fig02_low_snr_degradation.png")

    # 3. Generate Model Comparison & Confusion Matrix Figures from verified JSON logs
    print("[3/3] Rendering model ablation & confusion matrix figures ...")
    m0_path = metrics_dir / "m0_baseline.json"
    torch_path = metrics_dir / "torch_experiments.json"
    m0_json = json.loads(m0_path.read_text(encoding="utf-8")) if m0_path.exists() else None
    torch_json = json.loads(torch_path.read_text(encoding="utf-8")) if torch_path.exists() else None

    if m0_json or torch_json:
        plot_ablation_comparison(m0_json, torch_json, figures_dir / "fig01_model_ablation_comparison.png")

        cms: dict[str, list[list[int]]] = {}
        if m0_json and "m0_grouped_pure_physics" in m0_json.get("experiments", {}):
            cms["M0 LightGBM (Pure Physics)"] = m0_json["experiments"]["m0_grouped_pure_physics"]["test"]["confusion_matrix"]
        if torch_json and "m1_coord_resnet_full" in torch_json.get("experiments", {}):
            cms["M1 Coord-ResNet-SE (Full)"] = torch_json["experiments"]["m1_coord_resnet_full"]["test"]["confusion_matrix"]
        if torch_json and "m2_hybrid_vit_full" in torch_json.get("experiments", {}):
            cms["M2 Hybrid CNN-Transformer"] = torch_json["experiments"]["m2_hybrid_vit_full"]["test"]["confusion_matrix"]
        if cms:
            plot_confusion_matrices(cms, figures_dir / "fig03_confusion_matrices.png")

    print("Day 4 stress test, SQL diagnostics, and figures complete.")


if __name__ == "__main__":
    main()
