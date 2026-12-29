"""DuckDB SQL diagnostic execution engine over full 811K WM-811K wafer metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

SQL_FILES: tuple[tuple[str, str], ...] = (
    ("01_lot_yield_summary", "01_lot_yield_summary.sql"),
    ("02_product_drift_spc", "02_product_drift_spc.sql"),
    ("03_foup_slot_effect", "03_foup_slot_effect.sql"),
    ("04_systematic_vs_random", "04_systematic_vs_random.sql"),
    ("05_unlabeled_monitoring", "05_unlabeled_monitoring.sql"),
)


def run_duckdb_diagnostics(
    meta_parquet: str | Path,
    sql_dir: str | Path,
    out_dir: str | Path,
    model_preds_parquet: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Execute all 5 industrial DuckDB SQL queries and persist CSV outputs."""
    meta_path = Path(meta_parquet).resolve()
    sql_root = Path(sql_dir).resolve()
    csv_out = Path(out_dir)
    csv_out.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    con.execute(
        f"CREATE VIEW wafer_meta AS SELECT * FROM read_parquet('{meta_path.as_posix()}')"
    )

    if model_preds_parquet is not None and Path(model_preds_parquet).exists():
        pred_path = Path(model_preds_parquet).resolve()
        con.execute(
            f"CREATE VIEW model_preds AS SELECT * FROM read_parquet('{pred_path.as_posix()}')"
        )
    else:
        con.execute(
            "CREATE TABLE model_preds (wafer_id BIGINT, pred_class VARCHAR, confidence DOUBLE)"
        )

    tables: dict[str, pd.DataFrame] = {}
    for key, filename in SQL_FILES:
        sql_text = (sql_root / filename).read_text(encoding="utf-8")
        df = con.execute(sql_text).df()
        df.to_csv(csv_out / f"{key}.csv", index=False)
        tables[key] = df

    con.close()
    return tables


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Zero-dependency GitHub-Flavored Markdown table renderer."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for rec in df.itertuples(index=False, name=None):
        cells = []
        for val in rec:
            if val is None or (isinstance(val, float) and pd.isna(val)):
                cells.append("-")
            else:
                cells.append(str(val).replace("|", "\\|"))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def render_sql_diagnostics_markdown(tables: dict[str, pd.DataFrame]) -> str:
    """Render concise Markdown summary of the 5 DuckDB SQL yield diagnostic reports."""
    lines = ["# DuckDB SQL Semiconductor Yield & Drift Diagnostics", ""]

    lot_df = tables["01_lot_yield_summary"]
    n_crit = int((lot_df["alert_tier"] == "CRITICAL").sum()) if len(lot_df) else 0
    n_warn = int((lot_df["alert_tier"] == "WARNING").sum()) if len(lot_df) else 0
    lines.extend(
        [
            "## 1. Lot-Level Yield Rollup (`01_lot_yield_summary.sql`)",
            f"- Top-500 screened high-volume lots (`n_wafers >= 5`): `{n_crit}` CRITICAL, `{n_warn}` WARNING.",
            "",
        ]
    )
    if len(lot_df):
        lines.append(_df_to_markdown(lot_df.head(8)))
        lines.append("")

    spc_df = tables["02_product_drift_spc"]
    n_3sig = int((spc_df["spc_status"] == "SPC_3SIGMA_EXCURSION").sum()) if len(spc_df) else 0
    lines.extend(
        [
            "## 2. Causal 20-Lot Rolling SPC Drift Alerts (`02_product_drift_spc.sql`)",
            f"- Flagged SPC excursions (top 300): `{len(spc_df)}` total, `{n_3sig}` at `<= -3 sigma`.",
            "",
        ]
    )
    if len(spc_df):
        lines.append(_df_to_markdown(spc_df.head(8)))
        lines.append("")

    foup_df = tables["03_foup_slot_effect"]
    lines.extend(
        [
            "## 3. FOUP Slot 1–25 Positional Yield Effect (`03_foup_slot_effect.sql`)",
            "",
        ]
    )
    if len(foup_df):
        zone_summary = (
            foup_df.groupby("slot_zone", as_index=False)
            .agg(
                total_wafers=("n_wafers", "sum"),
                avg_slot_yield=("mean_yield", "mean"),
                avg_sys_defect_rate=("systematic_defect_rate", "mean"),
                avg_edge_ring_rate=("edge_ring_rate", "mean"),
            )
            .round(5)
        )
        lines.append(_df_to_markdown(zone_summary))
        lines.append("")

    pareto_df = tables["04_systematic_vs_random"]
    lines.extend(
        [
            "## 4. Yield Loss Pareto: Systematic Excess vs Random Baseline (`04_systematic_vs_random.sql`)",
            "",
        ]
    )
    if len(pareto_df):
        lines.append(_df_to_markdown(pareto_df))
        lines.append("")

    unlab_df = tables["05_unlabeled_monitoring"]
    n_hold = int((unlab_df["triage_action"] == "IMMEDIATE_HOLD").sum()) if len(unlab_df) else 0
    lines.extend(
        [
            "## 5. Unlabeled Pool Excursion Triage (`05_unlabeled_monitoring.sql`)",
            f"- Flagged unlabeled lots (top 200): `{len(unlab_df)}` total, `{n_hold}` `IMMEDIATE_HOLD`.",
            "",
        ]
    )
    if len(unlab_df):
        lines.append(_df_to_markdown(unlab_df.head(8)))
        lines.append("")

    return "\n".join(lines)


def summarize_sql_metrics(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Extract compact JSON-serializable summary metrics from SQL tables."""
    lot_df = tables["01_lot_yield_summary"]
    spc_df = tables["02_product_drift_spc"]
    foup_df = tables["03_foup_slot_effect"]
    pareto_df = tables["04_systematic_vs_random"]
    unlab_df = tables["05_unlabeled_monitoring"]

    return {
        "lot_summary_rows": int(len(lot_df)),
        "lot_critical_count": int((lot_df["alert_tier"] == "CRITICAL").sum()) if len(lot_df) else 0,
        "spc_alerts_rows": int(len(spc_df)),
        "spc_3sigma_count": (
            int((spc_df["spc_status"] == "SPC_3SIGMA_EXCURSION").sum()) if len(spc_df) else 0
        ),
        "foup_slots_analyzed": int(len(foup_df)),
        "foup_worst_slot": (
            int(foup_df.sort_values("mean_yield").iloc[0]["foup_slot"]) if len(foup_df) else None
        ),
        "foup_best_slot": (
            int(foup_df.sort_values("mean_yield", ascending=False).iloc[0]["foup_slot"])
            if len(foup_df)
            else None
        ),
        "pareto_rows": int(len(pareto_df)),
        "unlabeled_flagged_lots": int(len(unlab_df)),
        "unlabeled_immediate_hold": (
            int((unlab_df["triage_action"] == "IMMEDIATE_HOLD").sum()) if len(unlab_df) else 0
        ),
    }
