#!/usr/bin/env python3
"""Day 1 CLI: Download WM-811K, clean, audit leakage/duplicates, and build splits."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from wafer_diag.data.ingest import (
    CANONICAL_CLASSES,
    clean_and_audit_wm811k,
    download_wm811k,
)
from wafer_diag.data.preprocess import wafer_to_dual_channel
from wafer_diag.data.split import attach_splits_to_meta
from wafer_diag.utils.io import RaggedWaferStore, load_lswmd_pickle, load_yaml, save_json
from wafer_diag.utils.seed import set_global_seed


def _render_audit_markdown(audit: dict, split_report: dict, elapsed_sec: float) -> str:
    cls_counts = audit["class_counts_clean"]
    grp = split_report["split_grouped"]
    naive = split_report["split_naive"]
    orig = audit["orig_split_leakage_audit"]
    dup = audit["duplicate_audit"]

    lines = [
        "# WM-811K Data Integrity & Leakage Audit Report",
        "",
        f"- Pipeline elapsed time: `{elapsed_sec:.1f} s`",
        f"- Total wafers: `{audit['total_wafers']:,}` across `{audit['unique_lots_total']:,}` unique lots",
        f"- Labeled clean wafers: `{audit['labeled_wafers_clean']:,}` "
        f"(systematic defects: `{audit['defect_wafers_clean']:,}`, `none`: `{audit['none_wafers_clean']:,}`)",
        f"- Unlabeled wafers (for SQL yield/drift monitoring): `{audit['unlabeled_wafers']:,}`",
        f"- Degenerate wafers excluded (labeled): `{audit['degenerate_wafers_labeled']:,}` "
        f"(total degenerate: `{audit['degenerate_wafers_total']:,}`)",
        f"- Invalid pixel value wafers: `{audit['invalid_pixel_value_wafers']:,}`",
        f"- `dieSize != n_valid_dies` mismatch wafers: `{audit['die_size_mismatch_wafers']:,}`",
        f"- Unique labeled map resolutions: `{audit['unique_resolutions_labeled']:,}`",
        f"- Imbalance ratio (`none` / rarest defect): `{audit['imbalance_ratio_none_to_rarest']}x`",
        "",
        "## Exact Duplicate & Cross-Lot Leakage Audit",
        "",
        f"- Labeled total exact map-hash duplicates (incl. 100%-yield `none`): `{dup['labeled_total_exact_dups']:,}`",
        f"- Systematic defect exact map-hash duplicates: `{dup['defect_total_exact_dups']:,}`",
        f"- Non-trivial defect (`n_fail >= 3`) cross-lot duplicate hashes: `{dup['defect_nfail_ge3_cross_lot_dup_hashes']:,}` "
        f"(`{dup['defect_nfail_ge3_cross_lot_dup_wafers']:,}` wafers)",
        "",
        "| Split Scheme | Train | Val | Test | Cross-Split Shared Lots | Cross-Split Shared Defect Hashes (`n_fail>=3`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Original `trianTestLabel` | {orig['orig_train_wafers']:,} | - | {orig['orig_test_wafers']:,} | "
        f"{orig['shared_lot_names']:,} | {orig['shared_nontrivial_defect_hashes']:,} |",
        f"| Naive Random Stratified (`split_naive`) | {naive['split_sizes']['train']:,} | {naive['split_sizes']['val']:,} | "
        f"{naive['split_sizes']['test']:,} | {naive['total_lot_leak_pairs']:,} | {naive['total_defect_hash_leak_pairs']:,} |",
        f"| **Leak-Free Lot+Hash Grouped (`split_grouped`)** | **{grp['split_sizes']['train']:,}** | "
        f"**{grp['split_sizes']['val']:,}** | **{grp['split_sizes']['test']:,}** | "
        f"**{grp['total_lot_leak_pairs']:,}** | **{grp['total_defect_hash_leak_pairs']:,}** |",
        "",
        "## Class Distribution (`split_grouped`)",
        "",
        "| Class | Total Clean | Train | Val | Test |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for cls in CANONICAL_CLASSES:
        tr = grp["class_distribution"]["train"][cls]
        va = grp["class_distribution"]["val"][cls]
        te = grp["class_distribution"]["test"][cls]
        lines.append(f"| `{cls}` | {cls_counts[cls]:,} | {tr:,} | {va:,} | {te:,} |")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and audit WM-811K dataset.")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--raw-pkl",
        type=str,
        default=None,
        help="Optional local path to LSWMD.pkl (skips download when provided).",
    )
    parser.add_argument(
        "--skip-precompute-64",
        action="store_true",
        help="Skip precomputing uint8 dual-channel 64x64 tensor cache.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row limit for quick smoke tests (do NOT use for real benchmarks).",
    )
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = load_yaml(args.config)

    seed = int(cfg["split"]["seed"])
    set_global_seed(seed)

    ds_cfg = cfg["dataset"]
    clean_cfg = cfg["cleaning"]
    split_cfg = cfg["split"]
    pre_cfg = cfg["preprocess"]
    rep_cfg = cfg["reports"]

    if args.raw_pkl:
        pkl_path = Path(args.raw_pkl)
    else:
        print(f"[1/5] Downloading WM-811K into {ds_cfg['raw_dir']} ...")
        pkl_path = download_wm811k(
            raw_dir=ds_cfg["raw_dir"],
            hf_repo_id=ds_cfg["hf_repo_id"],
            hf_filename=ds_cfg["hf_filename"],
            kaggle_handle=ds_cfg["kaggle_handle"],
        )
    print(f"[2/5] Loading pickle via PandasCompatUnpickler: {pkl_path}")
    raw_df = load_lswmd_pickle(pkl_path)
    if args.max_rows is not None:
        raw_df = raw_df.iloc[: args.max_rows].copy()

    print(f"[3/5] Cleaning & auditing {len(raw_df):,} wafers ...")
    meta_df, labeled_maps, labeled_wafer_ids, audit = clean_and_audit_wm811k(
        raw_df,
        min_valid_dies=int(clean_cfg["min_valid_dies"]),
        min_side_px=int(clean_cfg["min_side_px"]),
        show_progress=True,
    )

    print("[4/5] Building leak-free Lot+Hash grouped split & naive control split ...")
    meta_df, split_report = attach_splits_to_meta(
        meta_df,
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        seed=seed,
        min_fail_for_hash_grouping=int(split_cfg["min_fail_for_hash_grouping"]),
    )

    proc_dir = Path(ds_cfg["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    meta_path = proc_dir / "wafer_meta.parquet"
    meta_df.to_parquet(meta_path, index=False)

    ragged_dir = proc_dir / "raw_labeled"
    RaggedWaferStore.save(ragged_dir, labeled_wafer_ids, labeled_maps)
    print(f"Saved metadata -> {meta_path} and raw maps -> {ragged_dir}")

    if not args.skip_precompute_64:
        target_size = int(pre_cfg["target_size"])
        out_mmap = proc_dir / f"labeled_2ch_{target_size}_u8.npy"
        n_lab = len(labeled_maps)
        print(f"[5/5] Precomputing ({n_lab:,}, 2, {target_size}, {target_size}) uint8 cache ...")
        buf = np.lib.format.open_memmap(
            out_mmap,
            mode="w+",
            dtype=np.uint8,
            shape=(n_lab, 2, target_size, target_size),
        )
        for i, raw_map in enumerate(tqdm(labeled_maps, desc=f"Resampling {target_size}x{target_size}")):
            dual = wafer_to_dual_channel(raw_map, target_size=target_size)
            buf[i] = np.rint(dual * 255.0).astype(np.uint8)
        buf.flush()
        del buf
        print(f"Saved dual-channel cache -> {out_mmap}")
    else:
        print("[5/5] Skipped 64x64 dual-channel precomputation (--skip-precompute-64).")

    elapsed = time.perf_counter() - t0
    full_report = {
        "elapsed_seconds": round(elapsed, 2),
        "config": cfg,
        "audit": audit,
        "splits": split_report,
    }
    metrics_json = Path(rep_cfg["metrics_dir"]) / "data_audit.json"
    save_json(full_report, metrics_json)

    md_path = Path("reports/DATA_AUDIT.md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_render_audit_markdown(audit, split_report, elapsed), encoding="utf-8")

    print("\n=== Day 1 Audit Complete ===")
    print(f"JSON audit : {metrics_json}")
    print(f"MD summary : {md_path}")
    print(
        f"Leakage check (split_grouped): lot_overlap={split_report['split_grouped']['total_lot_leak_pairs']}, "
        f"defect_hash_overlap={split_report['split_grouped']['total_defect_hash_leak_pairs']}"
    )
    print(
        f"Leakage check (split_naive)  : lot_overlap={split_report['split_naive']['total_lot_leak_pairs']}, "
        f"defect_hash_overlap={split_report['split_naive']['total_defect_hash_leak_pairs']}"
    )


if __name__ == "__main__":
    main()
