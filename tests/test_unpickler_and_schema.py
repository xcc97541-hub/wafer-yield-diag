"""Unit and integration tests for WM-811K ingestion, unpickling, and zero-leakage splits."""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from wafer_diag.data.ingest import (
    CANONICAL_CLASSES,
    clean_and_audit_wm811k,
    extract_nested_str,
    normalize_failure_type,
)
from wafer_diag.data.split import attach_splits_to_meta, verify_split_leakage
from wafer_diag.utils.io import PandasCompatUnpickler, RaggedWaferStore, load_lswmd_pickle


def _make_circular_wafer(h: int, w: int, fail_coords: list[tuple[int, int]]) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    ry, rx = max(h / 2.0, 1.0), max(w / 2.0, 1.0)
    mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
    arr = np.zeros((h, w), dtype=np.uint8)
    arr[mask] = 1
    for r, c in fail_coords:
        if 0 <= r < h and 0 <= c < w and arr[r, c] == 1:
            arr[r, c] = 2
    return arr


def _build_synthetic_wm811k_df() -> pd.DataFrame:
    """Create a realistic miniature WM-811K DataFrame including known real-world quirks."""
    rng = np.random.default_rng(123)
    rows = []

    # Create 5 lots per canonical class so stratified group split can populate train/val/test
    lot_counter = 0
    for cls in CANONICAL_CLASSES:
        for _ in range(5):
            lot_counter += 1
            lot_name = f"lot{lot_counter:04d}"
            for slot in range(1, 5):
                h, w = (26, 26) if cls != "Edge-Ring" else (32, 24)
                if cls == "none":
                    fails = []  # identical 100%-yield maps across distinct lots
                else:
                    pts = rng.integers(3, min(h, w) - 3, size=(6, 2))
                    fails = [(int(r), int(c)) for r, c in pts]
                wmap = _make_circular_wafer(h, w, fails)
                n_valid = int(np.count_nonzero(wmap > 0))
                rows.append(
                    {
                        "waferMap": wmap,
                        "dieSize": float(n_valid),
                        "lotName": lot_name,
                        "waferIndex": float(slot),
                        # WM-811K's real nested 2D ndarray cell format + typo column name
                        "trianTestLabel": np.array(
                            [["Training" if slot <= 3 else "Test"]], dtype=object
                        ),
                        "failureType": np.array([[cls]], dtype=object),
                    }
                )

    # Inject a cross-lot exact duplicate systematic defect map (n_fail >= 3)
    dup_map = _make_circular_wafer(26, 26, [(10, 10), (10, 11), (11, 10), (11, 11)])
    dup_valid = float(np.count_nonzero(dup_map > 0))
    for dup_lot in ("lot_dup_A", "lot_dup_B"):
        rows.append(
            {
                "waferMap": dup_map.copy(),
                "dieSize": dup_valid,
                "lotName": dup_lot,
                "waferIndex": 1.0,
                "trianTestLabel": np.array([["Training" if dup_lot == "lot_dup_A" else "Test"]]),
                "failureType": np.array([["Center"]], dtype=object),
            }
        )

    # Inject unlabeled wafers (empty 0x0 array in failureType, matching real LSWMD.pkl)
    for u in range(5):
        wmap = _make_circular_wafer(25, 25, [(12, 12)])
        rows.append(
            {
                "waferMap": wmap,
                "dieSize": float(np.count_nonzero(wmap > 0) + 7),  # intentional mismatch
                "lotName": f"lot_unlab_{u}",
                "waferIndex": float(u + 1),
                "trianTestLabel": np.empty((0, 0), dtype=object),
                "failureType": np.empty((0, 0), dtype=object),
            }
        )

    # Inject a degenerate tiny wafer (3x3) & invalid pixel value wafer (contains 9)
    rows.append(
        {
            "waferMap": np.ones((3, 3), dtype=np.uint8),
            "dieSize": 9.0,
            "lotName": "lot_degen",
            "waferIndex": 1.0,
            "trianTestLabel": np.array([["Training"]], dtype=object),
            "failureType": np.array([["Scratch"]], dtype=object),
        }
    )
    bad_val_map = _make_circular_wafer(20, 20, [])
    bad_val_map[10, 10] = 9
    rows.append(
        {
            "waferMap": bad_val_map,
            "dieSize": 100.0,
            "lotName": "lot_badval",
            "waferIndex": 2.0,
            "trianTestLabel": np.array([["Training"]], dtype=object),
            "failureType": np.array([["Loc"]], dtype=object),
        }
    )
    return pd.DataFrame(rows)


def test_nested_str_and_canonical_labels() -> None:
    assert extract_nested_str(np.array([["Edge-Ring"]], dtype=object)) == "Edge-Ring"
    assert extract_nested_str(np.empty((0, 0), dtype=float)) == ""
    assert extract_nested_str(b"Scratch") == "Scratch"
    assert normalize_failure_type(np.array([["edge-ring"]], dtype=object)) == "Edge-Ring"
    assert normalize_failure_type(np.array([["Local"]], dtype=object)) == "Loc"
    assert normalize_failure_type(np.empty((0, 0), dtype=object)) == "unlabeled"


def test_compat_unpickler_redirects_legacy_paths() -> None:
    unpickler = PandasCompatUnpickler.__new__(PandasCompatUnpickler)
    assert unpickler.find_class("pandas.indexes.base", "Index") is pd.Index
    assert unpickler.find_class("pandas.core.indexes.numeric", "Int64Index") is pd.Index
    assert unpickler.find_class("pandas", "Float64Index") is pd.Index


def test_clean_audit_and_zero_leakage_split(tmp_path: Path) -> None:
    df = _build_synthetic_wm811k_df()
    pkl_path = tmp_path / "mini_LSWMD.pkl"
    with pkl_path.open("wb") as fh:
        pickle.dump(df, fh)

    loaded = load_lswmd_pickle(pkl_path)
    meta, labeled_maps, labeled_ids, audit = clean_and_audit_wm811k(loaded, show_progress=False)

    assert audit["total_wafers"] == len(df)
    assert audit["degenerate_wafers_labeled"] == 2
    assert audit["invalid_pixel_value_wafers"] == 1
    assert audit["die_size_mismatch_wafers"] >= 5
    assert audit["duplicate_audit"]["defect_nfail_ge3_cross_lot_dup_hashes"] == 1
    assert audit["orig_split_leakage_audit"]["shared_lot_names"] > 0
    assert audit["orig_split_leakage_audit"]["shared_nontrivial_defect_hashes"] == 1
    assert len(labeled_maps) == len(labeled_ids) == audit["labeled_wafers_clean"]

    meta_split, split_report = attach_splits_to_meta(meta, seed=42)
    grp = split_report["split_grouped"]
    naive = split_report["split_naive"]

    # Hard guarantees on split_grouped (zero leakage + balanced 70/15/15 proportions)
    assert grp["total_lot_leak_pairs"] == 0
    assert grp["total_defect_hash_leak_pairs"] == 0
    total_clean = sum(grp["split_sizes"].values())
    assert 0.55 <= grp["split_sizes"]["train"] / total_clean <= 0.82
    assert 0.08 <= grp["split_sizes"]["val"] / total_clean <= 0.25
    assert 0.08 <= grp["split_sizes"]["test"] / total_clean <= 0.25
    for split_name in ("train", "val", "test"):
        for cls in CANONICAL_CLASSES:
            assert grp["class_distribution"][split_name][cls] >= 1

    # Duplicate cross-lot defect maps must land in the exact same split
    dup_rows = meta_split[meta_split["lot_name"].isin(["lot_dup_A", "lot_dup_B"])]
    assert dup_rows["leak_group_id"].nunique() == 1
    assert dup_rows["split_grouped"].nunique() == 1

    # Zero-defect 'none' wafers across distinct lots must NOT collapse into one group
    none_rows = meta_split[meta_split["failure_type"] == "none"]
    assert none_rows["leak_group_id"].nunique() == 5

    # Naive split should indeed exhibit lot leakage on our multi-wafer lots
    assert naive["total_lot_leak_pairs"] > 0

    # Verify RaggedWaferStore round-trip
    store_dir = tmp_path / "raw_labeled"
    RaggedWaferStore.save(store_dir, labeled_ids, labeled_maps)
    store = RaggedWaferStore(store_dir, mmap=True)
    assert len(store) == len(labeled_maps)
    np.testing.assert_array_equal(store[0], labeled_maps[0])
    np.testing.assert_array_equal(store.get_by_wafer_id(int(labeled_ids[-1])), labeled_maps[-1])


def test_cli_prepare_data_end_to_end(tmp_path: Path) -> None:
    """Smoke-test scripts/01_prepare_data.py end-to-end and query Parquet via DuckDB."""
    df = _build_synthetic_wm811k_df()
    pkl_path = tmp_path / "mini_LSWMD.pkl"
    df.to_pickle(pkl_path)

    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(
        f"""
dataset:
  name: "WM-811K-mini"
  hf_repo_id: "unused"
  hf_filename: "mini_LSWMD.pkl"
  kaggle_handle: "unused"
  raw_dir: "{(tmp_path / 'raw').as_posix()}"
  processed_dir: "{(tmp_path / 'processed').as_posix()}"
cleaning:
  min_valid_dies: 1
  min_side_px: 5
split:
  seed: 42
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15
  min_fail_for_hash_grouping: 3
preprocess:
  target_size: 32
reports:
  metrics_dir: "{(tmp_path / 'metrics').as_posix()}"
  figures_dir: "{(tmp_path / 'figures').as_posix()}"
""",
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "01_prepare_data.py"),
            "--config",
            str(cfg_path),
            "--raw-pkl",
            str(pkl_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    parquet_path = tmp_path / "processed" / "wafer_meta.parquet"
    mmap_path = tmp_path / "processed" / "labeled_2ch_32_u8.npy"
    assert parquet_path.exists()
    assert mmap_path.exists()
    assert (tmp_path / "metrics" / "data_audit.json").exists()

    # Verify DuckDB can directly query the generated Parquet
    con = duckdb.connect()
    row_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{parquet_path.as_posix()}')").fetchone()[0]
    assert row_cnt == len(df)

    # Verify split_grouped zero leakage directly from persisted Parquet
    persisted = pd.read_parquet(parquet_path)
    labeled = persisted[persisted["is_labeled"] & (~persisted["is_degenerate"])]
    rep = verify_split_leakage(labeled, "split_grouped")
    assert rep["total_lot_leak_pairs"] == 0
    assert rep["total_defect_hash_leak_pairs"] == 0

    arr = np.load(mmap_path, mmap_mode="r")
    assert arr.shape == (len(labeled), 2, 32, 32)
    assert arr.dtype == np.uint8
