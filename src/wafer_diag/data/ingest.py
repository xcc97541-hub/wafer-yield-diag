"""WM-811K dataset download, cleaning, integrity audit, and canonical labeling."""

from __future__ import annotations

import hashlib
import shutil
import struct
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

CANONICAL_CLASSES: tuple[str, ...] = (
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
    "none",
)
DEFECT_CLASSES: tuple[str, ...] = CANONICAL_CLASSES[:-1]
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}
ID_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CANONICAL_CLASSES)}

_CLASS_ALIAS_MAP: dict[str, str] = {name.lower(): name for name in CANONICAL_CLASSES}
_CLASS_ALIAS_MAP["local"] = "Loc"


def extract_nested_str(val: Any) -> str:
    """Safely unwrap WM-811K nested ndarray/list string cells into a clean scalar."""
    cur = val
    while isinstance(cur, (np.ndarray, list, tuple)):
        if isinstance(cur, np.ndarray):
            if cur.size == 0:
                return ""
            cur = cur.flat[0]
        else:
            if len(cur) == 0:
                return ""
            cur = cur[0]

    if cur is None:
        return ""
    if isinstance(cur, (float, np.floating)) and np.isnan(cur):
        return ""
    if isinstance(cur, (bytes, bytearray)):
        cur = cur.decode("utf-8", errors="ignore")
    return str(cur).strip()


def normalize_failure_type(raw_val: Any) -> str:
    """Normalize raw ``failureType`` value to one of the 9 canonical classes or ``unlabeled``."""
    text = extract_nested_str(raw_val)
    if not text:
        return "unlabeled"
    canonical = _CLASS_ALIAS_MAP.get(text.lower())
    return canonical if canonical is not None else f"unknown:{text}"


def normalize_orig_split(raw_val: Any) -> str:
    """Normalize raw ``trianTestLabel`` cell to Training / Test / Unlabeled."""
    text = extract_nested_str(raw_val).lower()
    if text.startswith("train"):
        return "Training"
    if text.startswith("test"):
        return "Test"
    return "Unlabeled"


def hash_wafer_map(arr: np.ndarray) -> str:
    """Compute a deterministic 64-bit blake2b hex digest of shape + uint8 bitmap."""
    arr_u8 = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = arr_u8.shape
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(struct.pack("<II", h, w))
    hasher.update(arr_u8.tobytes())
    return hasher.hexdigest()


def download_wm811k(
    raw_dir: str | Path,
    hf_repo_id: str = "lslattery/wafer-defect-detection",
    hf_filename: str = "LSWMD.pkl",
    kaggle_handle: str = "qingyi/wm811k-wafer-map",
    min_expected_bytes: int = 100_000_000,
) -> Path:
    """Download ``LSWMD.pkl`` with Hugging Face primary source and Kaggle fallback."""
    out_dir = Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / hf_filename

    if target.exists() and target.stat().st_size >= min_expected_bytes:
        return target

    errors: list[str] = []

    # Primary: huggingface_hub
    try:
        from huggingface_hub import hf_hub_download

        downloaded = Path(
            hf_hub_download(
                repo_id=hf_repo_id,
                filename=hf_filename,
                repo_type="dataset",
                local_dir=str(out_dir),
            )
        )
        if downloaded.exists() and downloaded.stat().st_size >= min_expected_bytes:
            return downloaded
    except Exception as exc:  # noqa: BLE001
        errors.append(f"huggingface_hub: {type(exc).__name__}: {exc}")

    # Secondary: direct HTTPS resolve from Hugging Face
    hf_url = f"https://huggingface.co/datasets/{hf_repo_id}/resolve/main/{hf_filename}"
    try:
        tmp_path = target.with_suffix(".pkl.part")
        urllib.request.urlretrieve(hf_url, tmp_path)
        if tmp_path.stat().st_size >= min_expected_bytes:
            tmp_path.replace(target)
            return target
    except Exception as exc:  # noqa: BLE001
        errors.append(f"direct_hf_url: {type(exc).__name__}: {exc}")

    # Fallback: kagglehub
    try:
        import kagglehub

        kaggle_dir = Path(kagglehub.dataset_download(kaggle_handle))
        candidate = kaggle_dir / hf_filename
        if candidate.exists() and candidate.stat().st_size >= min_expected_bytes:
            shutil.copy2(candidate, target)
            return target
    except Exception as exc:  # noqa: BLE001
        errors.append(f"kagglehub: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        f"Failed to download {hf_filename} into {out_dir}:\n  - " + "\n  - ".join(errors)
    )


def _find_split_column(df: pd.DataFrame) -> str:
    for col in ("trianTestLabel", "trainTestLabel"):
        if col in df.columns:
            return col
    raise KeyError(
        f"Expected 'trianTestLabel' or 'trainTestLabel' in DataFrame columns: {list(df.columns)}"
    )


def clean_and_audit_wm811k(
    df: pd.DataFrame,
    min_valid_dies: int = 1,
    min_side_px: int = 5,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, list[np.ndarray], np.ndarray, dict[str, Any]]:
    """Clean raw WM-811K DataFrame and compute complete integrity & duplicate audits.

    Returns:
        meta_df: Full wafer-level metadata DataFrame (all rows, ready for Parquet/DuckDB).
        labeled_maps: Original-resolution uint8 2D arrays for labeled non-degenerate wafers.
        labeled_wafer_ids: Int64 wafer IDs aligned with ``labeled_maps``.
        audit: Structured integrity audit dictionary.
    """
    required_cols = {"waferMap", "dieSize", "lotName", "waferIndex", "failureType"}
    missing = required_cols - set(df.columns)
    if missing:
        raise KeyError(f"Missing required WM-811K columns: {sorted(missing)}")

    split_col = _find_split_column(df)
    n_rows = len(df)

    wafer_ids = np.arange(n_rows, dtype=np.int64)
    lot_names: list[str] = []
    wafer_indices = np.empty(n_rows, dtype=np.int16)
    die_size_reported = np.empty(n_rows, dtype=np.float32)
    map_h = np.empty(n_rows, dtype=np.int16)
    map_w = np.empty(n_rows, dtype=np.int16)
    n_valid_dies = np.empty(n_rows, dtype=np.int32)
    n_pass_dies = np.empty(n_rows, dtype=np.int32)
    n_fail_dies = np.empty(n_rows, dtype=np.int32)
    has_invalid_vals = np.zeros(n_rows, dtype=bool)
    die_size_mismatch = np.zeros(n_rows, dtype=bool)
    wafer_yield = np.full(n_rows, np.nan, dtype=np.float32)
    fail_rate = np.full(n_rows, np.nan, dtype=np.float32)
    orig_splits: list[str] = []
    failure_types: list[str] = []
    map_hashes: list[str] = []
    is_degenerate = np.zeros(n_rows, dtype=bool)

    labeled_maps: list[np.ndarray] = []
    labeled_wafer_ids_list: list[int] = []

    iterator = zip(
        df["waferMap"],
        df["dieSize"],
        df["lotName"],
        df["waferIndex"],
        df[split_col],
        df["failureType"],
    )
    if show_progress:
        iterator = tqdm(iterator, total=n_rows, desc="Cleaning WM-811K", unit="wafer")

    for i, (wmap, dsize, lot, widx, raw_split, raw_fail) in enumerate(iterator):
        arr = np.asarray(wmap)
        if arr.ndim != 2 or arr.size == 0:
            h, w = (0, 0)
            valid = pass_cnt = fail_cnt = 0
            bad_vals = True
            mhash = "empty"
            arr_u8 = np.zeros((0, 0), dtype=np.uint8)
        else:
            h, w = int(arr.shape[0]), int(arr.shape[1])
            bad_vals = bool(np.any((arr != 0) & (arr != 1) & (arr != 2)))
            arr_u8 = np.clip(arr, 0, 2).astype(np.uint8, copy=False)
            pass_cnt = int(np.count_nonzero(arr_u8 == 1))
            fail_cnt = int(np.count_nonzero(arr_u8 == 2))
            valid = pass_cnt + fail_cnt
            mhash = hash_wafer_map(arr_u8)

        lot_str = extract_nested_str(lot) or f"unknown_lot_{i}"
        ftype = normalize_failure_type(raw_fail)
        osplit = normalize_orig_split(raw_split)

        try:
            dsize_f = float(dsize)
        except (TypeError, ValueError):
            dsize_f = float("nan")

        try:
            widx_i = int(round(float(widx)))
        except (TypeError, ValueError):
            widx_i = -1

        degen = bad_vals or (valid < min_valid_dies) or (min(h, w) < min_side_px)

        lot_names.append(lot_str)
        wafer_indices[i] = widx_i
        die_size_reported[i] = dsize_f
        map_h[i] = h
        map_w[i] = w
        n_valid_dies[i] = valid
        n_pass_dies[i] = pass_cnt
        n_fail_dies[i] = fail_cnt
        has_invalid_vals[i] = bad_vals
        die_size_mismatch[i] = (not np.isnan(dsize_f)) and (abs(dsize_f - valid) > 0.5)
        if valid > 0:
            wafer_yield[i] = pass_cnt / valid
            fail_rate[i] = fail_cnt / valid
        orig_splits.append(osplit)
        failure_types.append(ftype)
        map_hashes.append(mhash)
        is_degenerate[i] = degen

        if (ftype in CLASS_TO_ID) and (not degen):
            labeled_maps.append(arr_u8)
            labeled_wafer_ids_list.append(i)

    is_labeled = np.array([ft in CLASS_TO_ID for ft in failure_types], dtype=bool)
    is_defect = np.array([ft in CLASS_TO_ID and ft != "none" for ft in failure_types], dtype=bool)
    label_id = np.array([CLASS_TO_ID.get(ft, -1) for ft in failure_types], dtype=np.int16)

    meta_df = pd.DataFrame(
        {
            "wafer_id": wafer_ids,
            "lot_name": lot_names,
            "wafer_index": wafer_indices,
            "die_size_reported": die_size_reported,
            "map_h": map_h,
            "map_w": map_w,
            "n_valid_dies": n_valid_dies,
            "n_pass_dies": n_pass_dies,
            "n_fail_dies": n_fail_dies,
            "has_invalid_vals": has_invalid_vals,
            "die_size_mismatch": die_size_mismatch,
            "wafer_yield": wafer_yield,
            "fail_rate": fail_rate,
            "orig_split": orig_splits,
            "failure_type": failure_types,
            "label_id": label_id,
            "is_labeled": is_labeled,
            "is_defect": is_defect,
            "is_degenerate": is_degenerate,
            "map_hash": map_hashes,
        }
    )

    labeled_clean = meta_df[meta_df["is_labeled"] & (~meta_df["is_degenerate"])]
    defect_clean = labeled_clean[labeled_clean["is_defect"]]
    defect_nontrivial = defect_clean[
        (defect_clean["n_fail_dies"] >= 3) & (defect_clean["n_pass_dies"] >= 1)
    ]

    # Duplicate & cross-lot audit
    hash_lot_counts = defect_nontrivial.groupby("map_hash")["lot_name"].nunique()
    cross_lot_dup_hashes = int((hash_lot_counts > 1).sum())
    cross_lot_dup_wafers = int(
        defect_nontrivial["map_hash"].isin(hash_lot_counts[hash_lot_counts > 1].index).sum()
    )

    # Audit leakage in the original WM-811K train/test split
    orig_train = labeled_clean[labeled_clean["orig_split"] == "Training"]
    orig_test = labeled_clean[labeled_clean["orig_split"] == "Test"]
    orig_lot_overlap = len(set(orig_train["lot_name"]) & set(orig_test["lot_name"]))
    orig_defect_hash_overlap = len(
        set(
            orig_train[
                orig_train["is_defect"]
                & (orig_train["n_fail_dies"] >= 3)
                & (orig_train["n_pass_dies"] >= 1)
            ]["map_hash"]
        )
        & set(
            orig_test[
                orig_test["is_defect"]
                & (orig_test["n_fail_dies"] >= 3)
                & (orig_test["n_pass_dies"] >= 1)
            ]["map_hash"]
        )
    )

    class_counts = {
        cls: int((labeled_clean["failure_type"] == cls).sum()) for cls in CANONICAL_CLASSES
    }
    defect_class_counts = {k: v for k, v in class_counts.items() if k != "none"}
    min_cls = min(defect_class_counts, key=defect_class_counts.get) if defect_class_counts else ""

    audit: dict[str, Any] = {
        "total_wafers": int(n_rows),
        "unique_lots_total": int(meta_df["lot_name"].nunique()),
        "labeled_wafers_raw": int(meta_df["is_labeled"].sum()),
        "labeled_wafers_clean": int(len(labeled_clean)),
        "unlabeled_wafers": int((~meta_df["is_labeled"]).sum()),
        "defect_wafers_clean": int(len(defect_clean)),
        "none_wafers_clean": int(class_counts.get("none", 0)),
        "degenerate_wafers_total": int(meta_df["is_degenerate"].sum()),
        "degenerate_wafers_labeled": int(
            (meta_df["is_labeled"] & meta_df["is_degenerate"]).sum()
        ),
        "invalid_pixel_value_wafers": int(meta_df["has_invalid_vals"].sum()),
        "die_size_mismatch_wafers": int(meta_df["die_size_mismatch"].sum()),
        "unique_resolutions_labeled": int(
            labeled_clean[["map_h", "map_w"]].drop_duplicates().shape[0]
        ),
        "class_counts_clean": class_counts,
        "imbalance_ratio_none_to_rarest": (
            round(class_counts["none"] / max(class_counts.get(min_cls, 1), 1), 2)
            if min_cls
            else None
        ),
        "duplicate_audit": {
            "labeled_total_exact_dups": int(labeled_clean["map_hash"].duplicated().sum()),
            "defect_total_exact_dups": int(defect_clean["map_hash"].duplicated().sum()),
            "defect_nfail_ge3_exact_dups": int(defect_nontrivial["map_hash"].duplicated().sum()),
            "defect_nfail_ge3_cross_lot_dup_hashes": cross_lot_dup_hashes,
            "defect_nfail_ge3_cross_lot_dup_wafers": cross_lot_dup_wafers,
        },
        "orig_split_leakage_audit": {
            "orig_train_wafers": int(len(orig_train)),
            "orig_test_wafers": int(len(orig_test)),
            "shared_lot_names": int(orig_lot_overlap),
            "shared_nontrivial_defect_hashes": int(orig_defect_hash_overlap),
        },
    }

    return (
        meta_df,
        labeled_maps,
        np.asarray(labeled_wafer_ids_list, dtype=np.int64),
        audit,
    )
