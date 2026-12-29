"""Unit tests validating all 5 industrial DuckDB SQL yield diagnostic queries."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wafer_diag.diagnostics.duck_runner import (
    render_sql_diagnostics_markdown,
    run_duckdb_diagnostics,
    summarize_sql_metrics,
)


def _make_synthetic_meta_for_sql() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    wid = 0

    # 30 chronological lots for product 30x30 (25 wafers each -> 750 wafers)
    # Lot 28 suffers a severe -4 sigma yield excursion with Edge-Ring defects
    for lot_num in range(1, 31):
        is_excursion = lot_num == 28
        for slot in range(1, 26):
            wid += 1
            n_valid = 700
            # Slight top/bottom edge-slot penalty on slots 1 & 25
            base_fail = 0.04 if slot in (1, 25) else 0.02
            if is_excursion:
                fail_rate = float(rng.uniform(0.35, 0.50))
                ftype = "Edge-Ring"
                is_lab = True
                is_def = True
            elif lot_num <= 20:
                fail_rate = float(np.clip(base_fail + rng.normal(0.0, 0.005), 0.0, 0.9))
                ftype = "none" if slot % 5 != 0 else "Scratch"
                is_lab = True
                is_def = ftype != "none"
                if is_def:
                    fail_rate = max(fail_rate, 0.12)
            else:
                # Unlabeled monitoring pool; lot 29 has high fail rate
                fail_rate = 0.45 if lot_num == 29 else float(base_fail + rng.uniform(0.0, 0.01))
                ftype = "unlabeled"
                is_lab = False
                is_def = False

            n_fail = int(round(n_valid * fail_rate))
            n_pass = n_valid - n_fail
            rows.append(
                {
                    "wafer_id": wid,
                    "lot_name": f"lot{lot_num:04d}",
                    "wafer_index": slot,
                    "die_size_reported": float(n_valid),
                    "map_h": 30,
                    "map_w": 30,
                    "n_valid_dies": n_valid,
                    "n_pass_dies": n_pass,
                    "n_fail_dies": n_fail,
                    "has_invalid_vals": False,
                    "die_size_mismatch": False,
                    "wafer_yield": n_pass / n_valid,
                    "fail_rate": n_fail / n_valid,
                    "orig_split": "Training" if is_lab else "Unlabeled",
                    "failure_type": ftype,
                    "label_id": 3 if ftype == "Edge-Ring" else (7 if ftype == "Scratch" else (8 if ftype == "none" else -1)),
                    "is_labeled": is_lab,
                    "is_defect": is_def,
                    "is_degenerate": False,
                    "map_hash": f"h_{wid}",
                }
            )
    return pd.DataFrame(rows)


def test_all_five_duckdb_sql_queries(tmp_path: Path) -> None:
    meta_df = _make_synthetic_meta_for_sql()
    meta_parquet = tmp_path / "wafer_meta.parquet"
    meta_df.to_parquet(meta_parquet, index=False)

    # Also test joining model_preds on unlabeled lot 29
    unlab_ids = meta_df.loc[meta_df["lot_name"] == "lot0029", "wafer_id"].to_numpy()
    preds_df = pd.DataFrame(
        {
            "wafer_id": unlab_ids,
            "pred_class": ["Edge-Ring"] * len(unlab_ids),
            "confidence": [0.92] * len(unlab_ids),
        }
    )
    preds_parquet = tmp_path / "model_preds.parquet"
    preds_df.to_parquet(preds_parquet, index=False)

    repo_root = Path(__file__).resolve().parents[1]
    tables = run_duckdb_diagnostics(
        meta_parquet=meta_parquet,
        sql_dir=repo_root / "sql",
        out_dir=tmp_path / "sql_out",
        model_preds_parquet=preds_parquet,
    )

    # 1. Lot rollup flags excursion lot0028 as CRITICAL
    lot_df = tables["01_lot_yield_summary"]
    assert "lot0028" in set(lot_df.loc[lot_df["alert_tier"] == "CRITICAL", "lot_name"])

    # 2. Causal 20-lot SPC detects lot0028 as <= -3 sigma excursion
    spc_df = tables["02_product_drift_spc"]
    assert "lot0028" in set(spc_df.loc[spc_df["spc_status"] == "SPC_3SIGMA_EXCURSION", "lot_name"])

    # 3. FOUP slot analysis covers all 25 slots
    foup_df = tables["03_foup_slot_effect"]
    assert len(foup_df) == 25
    assert set(foup_df["slot_zone"]) == {"BOTTOM_EDGE (1-2)", "TOP_EDGE (24-25)", "INTERIOR (3-23)"}

    # 4. Systematic vs Random Pareto decomposes Edge-Ring & Scratch excess loss > 0
    pareto_df = tables["04_systematic_vs_random"]
    er_row = pareto_df[pareto_df["failure_type"] == "Edge-Ring"].iloc[0]
    assert float(er_row["est_systematic_excess_lost_dies"]) > 0.0
    none_row = pareto_df[pareto_df["failure_type"] == "none"].iloc[0]
    assert float(none_row["est_systematic_excess_lost_dies"]) == 0.0

    # 5. Unlabeled monitoring flags lot0029 as IMMEDIATE_HOLD
    unlab_df = tables["05_unlabeled_monitoring"]
    assert "lot0029" in set(unlab_df.loc[unlab_df["triage_action"] == "IMMEDIATE_HOLD", "lot_name"])

    # Markdown & summary helpers work cleanly
    md = render_sql_diagnostics_markdown(tables)
    assert "02_product_drift_spc.sql" in md
    metrics = summarize_sql_metrics(tables)
    assert metrics["spc_3sigma_count"] >= 1
    assert metrics["unlabeled_immediate_hold"] >= 1
