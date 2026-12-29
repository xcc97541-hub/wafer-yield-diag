"""Unit tests for physics/spectral features, unified metrics, and Day 2 M0 baseline CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wafer_diag.data.ingest import CANONICAL_CLASSES, clean_and_audit_wm811k
from wafer_diag.data.split import attach_splits_to_meta
from wafer_diag.engine.evaluate import compute_ece, evaluate_multiclass
from wafer_diag.features.physics_spectral import (
    SIZE_SHORTCUT_FEATURES,
    extract_feature_matrix,
    extract_wafer_features,
    get_feature_names,
)
from wafer_diag.utils.io import RaggedWaferStore


def _base_disk(size: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lin = np.linspace(-1.0, 1.0, size)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    arr = np.zeros((size, size), dtype=np.uint8)
    arr[rr <= 1.0] = 1
    return arr, rr, np.arctan2(yy, xx)


def test_physics_features_finite_and_physically_discriminative() -> None:
    names = get_feature_names(include_size_shortcut=False)
    idx = {n: i for i, n in enumerate(names)}
    assert len(get_feature_names(include_size_shortcut=True)) == len(names) + len(
        SIZE_SHORTCUT_FEATURES
    )

    # 1. Zero-defect 'none' wafer
    w_none, rr, _ = _base_disk(40)
    f_none = extract_wafer_features(w_none, include_size_shortcut=False)
    assert f_none.shape == (len(names),)
    assert np.all(np.isfinite(f_none))
    assert f_none[idx["fail_rate"]] == 0.0

    # 2. Center defect
    w_center, rr, _ = _base_disk(40)
    w_center[rr <= 0.28] = 2
    f_center = extract_wafer_features(w_center, include_size_shortcut=False)

    # 3. Edge-Ring defect
    w_ring, rr, _ = _base_disk(40)
    w_ring[(rr >= 0.85) & (rr <= 1.0)] = 2
    f_ring = extract_wafer_features(w_ring, include_size_shortcut=False)

    # 4. Diagonal Scratch defect
    w_scratch, _, _ = _base_disk(40)
    for k in range(6, 34):
        if w_scratch[k, k] == 1:
            w_scratch[k, k] = 2
    f_scratch = extract_wafer_features(w_scratch, include_size_shortcut=False)

    # 5. Random sparse defect
    rng = np.random.default_rng(7)
    w_rand, _, _ = _base_disk(40)
    valid_pos = w_rand == 1
    w_rand[valid_pos] = np.where(rng.random(int(valid_pos.sum())) < 0.08, 2, 1)
    f_rand = extract_wafer_features(w_rand, include_size_shortcut=False)

    for vec in (f_center, f_ring, f_scratch, f_rand):
        assert np.all(np.isfinite(vec))

    # Physical sanity checks
    assert f_center[idx["ring_fail_rate_0"]] > f_center[idx["ring_fail_rate_5"]]
    assert f_center[idx["edge_to_center_ratio"]] < 0.5

    assert f_ring[idx["edge_to_center_ratio"]] > 5.0
    assert f_ring[idx["sector_opposite_corr"]] > 0.9

    assert f_scratch[idx["cc_largest_elongation"]] > f_center[idx["cc_largest_elongation"]]
    assert f_scratch[idx["radon_best_line_share"]] > f_rand[idx["radon_best_line_share"]]

    assert f_rand[idx["cc_isolated_single_frac"]] > f_center[idx["cc_isolated_single_frac"]]
    assert f_rand[idx["fft_high_to_low_ratio"]] > f_center[idx["fft_high_to_low_ratio"]]


def test_evaluate_multiclass_and_ece() -> None:
    y_true = np.array([0, 1, 2, 8, 8], dtype=np.int64)
    probs = np.zeros((5, len(CANONICAL_CLASSES)), dtype=np.float64)
    for i, c in enumerate(y_true):
        probs[i, c] = 0.9
        probs[i, (c + 1) % len(CANONICAL_CLASSES)] = 0.1

    res = evaluate_multiclass(y_true, probs)
    assert res["accuracy"] == 1.0
    assert np.isclose(compute_ece(y_true, probs), 0.1, atol=1e-6)
    assert len(res["confusion_matrix"]) == len(CANONICAL_CLASSES)


def test_cli_run_baseline_end_to_end(tmp_path: Path) -> None:
    """Smoke-test Day 2 scripts/02_run_baseline.py including all 3 ablation runs."""
    rng = np.random.default_rng(99)
    rows = []
    lot_id = 0
    for cls in CANONICAL_CLASSES:
        for _ in range(6):
            lot_id += 1
            for slot in range(1, 5):
                arr, rr, th = _base_disk(28)
                phi = float(rng.uniform(-np.pi, np.pi))
                dth = np.abs(np.arctan2(np.sin(th - phi), np.cos(th - phi)))
                if cls == "Center":
                    arr[rr <= rng.uniform(0.24, 0.36)] = 2
                elif cls == "Donut":
                    r0 = rng.uniform(0.32, 0.42)
                    arr[(rr >= r0) & (rr <= r0 + 0.22)] = 2
                elif cls == "Edge-Ring":
                    arr[(rr >= rng.uniform(0.80, 0.86)) & (rr <= 1.0)] = 2
                elif cls == "Edge-Loc":
                    arr[(rr >= 0.70) & (dth <= 0.55)] = 2
                elif cls == "Loc":
                    arr[(rr >= 0.15) & (rr <= 0.58) & (dth <= 0.55)] = 2
                elif cls == "Near-full":
                    arr[arr == 1] = np.where(rng.random(int((arr == 1).sum())) < 0.85, 2, 1)
                elif cls == "Random":
                    arr[arr == 1] = np.where(rng.random(int((arr == 1).sum())) < 0.18, 2, 1)
                elif cls == "Scratch":
                    shift = int(rng.integers(-3, 4))
                    for k in range(5, 23):
                        c = k + shift
                        if 0 <= c < 28 and arr[k, c] == 1:
                            arr[k, c] = 2
                # Add tiny realistic random die noise so distinct wafers don't collide on hash
                if cls not in ("none", "Near-full", "Random"):
                    healthy = arr == 1
                    arr[healthy] = np.where(rng.random(int(healthy.sum())) < 0.015, 2, 1)
                rows.append(
                    {
                        "waferMap": arr,
                        "dieSize": float(np.count_nonzero(arr > 0)),
                        "lotName": f"lot_{lot_id:04d}",
                        "waferIndex": float(slot),
                        "trianTestLabel": np.array([["Training"]], dtype=object),
                        "failureType": np.array([[cls]], dtype=object),
                    }
                )

    raw_df = pd.DataFrame(rows)
    meta, maps, ids, _ = clean_and_audit_wm811k(raw_df, show_progress=False)
    meta, _ = attach_splits_to_meta(meta, seed=42)

    proc = tmp_path / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(proc / "wafer_meta.parquet", index=False)
    RaggedWaferStore.save(proc / "raw_labeled", ids, maps)

    # Also test feature matrix extraction helper directly
    fmat = extract_feature_matrix(maps[:10], ids[:10], n_jobs=1, show_progress=False)
    assert fmat.shape == (10, 1 + len(get_feature_names(include_size_shortcut=True)))

    cfg_path = tmp_path / "baseline_lgbm.yaml"
    cfg_path.write_text(
        f"""
data:
  processed_dir: "{proc.as_posix()}"
  meta_parquet: "{(proc / 'wafer_meta.parquet').as_posix()}"
  raw_labeled_dir: "{(proc / 'raw_labeled').as_posix()}"
features:
  fft_grid_size: 32
  n_jobs: 1
  include_size_shortcut_features: false
  cache_path: "{(proc / 'features_physics_spectral.parquet').as_posix()}"
model:
  seed: 42
  n_estimators: 30
  learning_rate: 0.1
  num_leaves: 15
  min_child_samples: 5
  subsample: 0.8
  colsample_bytree: 0.8
  reg_alpha: 0.0
  reg_lambda: 1.0
  class_weight: "balanced"
  early_stopping_rounds: 10
  n_jobs: 1
experiments:
  run_naive_leakage_ablation: true
  run_size_shortcut_ablation: true
outputs:
  metrics_dir: "{(tmp_path / 'metrics').as_posix()}"
  predictions_dir: "{(tmp_path / 'preds').as_posix()}"
  checkpoint_dir: "{(tmp_path / 'ckpt').as_posix()}"
""",
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    proc_run = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "02_run_baseline.py"),
            "--config",
            str(cfg_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_run.returncode == 0, f"STDOUT:\n{proc_run.stdout}\nSTDERR:\n{proc_run.stderr}"

    metrics_json = tmp_path / "metrics" / "m0_baseline.json"
    assert metrics_json.exists()
    data = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert set(data["experiments"].keys()) == {
        "m0_grouped_pure_physics",
        "m0_grouped_with_size_shortcut",
        "m0_naive_split_leakage_control",
    }
    assert data["experiments"]["m0_grouped_pure_physics"]["test"]["macro_f1"] > 0.7
    assert (tmp_path / "preds" / "m0_grouped_pure_physics_test_preds.parquet").exists()
    assert (tmp_path / "ckpt" / "m0_grouped_pure_physics.lgb").exists()
