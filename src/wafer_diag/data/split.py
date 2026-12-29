"""Leak-free Lot+Hash grouped stratified splitting and naive baseline split."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from wafer_diag.data.ingest import CANONICAL_CLASSES


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def build_leak_groups(
    meta_labeled: pd.DataFrame,
    min_fail_for_hash_grouping: int = 3,
) -> np.ndarray:
    """Assign leak-free group IDs merging shared ``lot_name`` and shared defect hashes.

    Two wafers are guaranteed to receive the same ``leak_group_id`` if:
      1. They belong to the same manufacturing ``lot_name``, OR
      2. Both are systematic defect wafers with ``n_fail_dies >= min_fail_for_hash_grouping``
         and share an identical bitmap ``map_hash``.

    Healthy zero-defect ``none`` wafers from distinct lots are intentionally NOT
    merged by hash because distinct 100%-yield wafers of the same reticle layout
    naturally share identical bitmaps.
    """
    unique_lots, lot_codes = np.unique(
        meta_labeled["lot_name"].astype(str).to_numpy(), return_inverse=True
    )
    uf = _UnionFind(len(unique_lots))

    is_defect = meta_labeled["is_defect"].to_numpy(dtype=bool)
    n_fail = meta_labeled["n_fail_dies"].to_numpy(dtype=np.int32)
    n_pass = meta_labeled["n_pass_dies"].to_numpy(dtype=np.int32)
    hashes = meta_labeled["map_hash"].astype(str).to_numpy()

    hash_first_lot: dict[str, int] = {}
    for idx in range(len(meta_labeled)):
        # Exclude 100%-dead wafers (n_pass == 0) just like 100%-yield none wafers
        if is_defect[idx] and n_fail[idx] >= min_fail_for_hash_grouping and n_pass[idx] >= 1:
            h = hashes[idx]
            lcode = int(lot_codes[idx])
            prev = hash_first_lot.get(h)
            if prev is None:
                hash_first_lot[h] = lcode
            else:
                uf.union(prev, lcode)

    roots = np.array([uf.find(int(c)) for c in lot_codes], dtype=np.int64)
    return np.array([f"grp_{r:06d}" for r in roots], dtype=object)


def assign_stratified_group_splits(
    label_ids: np.ndarray,
    group_ids: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic greedy stratified group split into train / val / test.

    Guarantees:
      - Zero group overlap across splits.
      - Rare classes (e.g., ``Near-full``, ``Donut``) are placed first so every
        class present in >= 3 groups appears in train, val, and test.
    """
    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    if not np.isclose(ratios.sum(), 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios.tolist()}")

    n_samples = len(label_ids)
    n_classes = len(CANONICAL_CLASSES)
    split_names = ("train", "val", "test")

    group_to_rows: dict[str, list[int]] = defaultdict(list)
    for row_idx, g in enumerate(group_ids):
        group_to_rows[str(g)].append(row_idx)

    unique_groups = list(group_to_rows.keys())
    n_groups = len(unique_groups)

    group_class_counts = np.zeros((n_groups, n_classes), dtype=np.int64)
    group_sizes = np.zeros(n_groups, dtype=np.int64)
    for g_idx, g in enumerate(unique_groups):
        rows = group_to_rows[g]
        group_sizes[g_idx] = len(rows)
        counts = np.bincount(label_ids[rows], minlength=n_classes)
        group_class_counts[g_idx] = counts

    total_class_counts = group_class_counts.sum(axis=0).astype(np.float64)
    present_classes = np.where(total_class_counts > 0)[0]

    # Target counts per split (3, n_classes) and total per split (3,)
    target_class = np.outer(ratios, total_class_counts)
    target_total = ratios * float(n_samples)

    # Sort groups: rarest class contained first, then largest count of that class,
    # then random tie-break for reproducibility.
    rng = np.random.default_rng(seed)
    tie_break = rng.random(n_groups)

    def _group_sort_key(g_idx: int) -> tuple[float, int, int, float]:
        nz = np.where(group_class_counts[g_idx] > 0)[0]
        rarest_cls = nz[np.argmin(total_class_counts[nz])]
        return (
            float(total_class_counts[rarest_cls]),
            -int(group_class_counts[g_idx, rarest_cls]),
            -int(group_sizes[g_idx]),
            float(tie_break[g_idx]),
        )

    ordered_groups = sorted(range(n_groups), key=_group_sort_key)

    split_class_counts = np.zeros((3, n_classes), dtype=np.float64)
    split_totals = np.zeros(3, dtype=np.float64)
    group_split_choice = np.empty(n_groups, dtype=np.int8)

    # Inverse-frequency class weights so rare classes strongly guide placement
    class_weights = np.zeros(n_classes, dtype=np.float64)
    for c in present_classes:
        class_weights[c] = 1.0 / max(total_class_counts[c], 1.0)

    for g_idx in ordered_groups:
        g_vec = group_class_counts[g_idx]
        g_size = float(group_sizes[g_idx])
        active_c = np.where(g_vec > 0)[0]

        best_split = 0
        best_cost = float("inf")
        for s in range(3):
            # Normalized squared error on active classes + global split-size term
            new_c = split_class_counts[s, active_c] + g_vec[active_c]
            denom_c = np.maximum(target_class[s, active_c], 1.0)
            # Penalize overshoot slightly more than undershoot to avoid dumping rare
            # classes into a single split
            rel_err = (new_c - target_class[s, active_c]) / denom_c
            # Prefer splits that currently have 0 samples of a rare class present in this group
            zero_bonus = np.sum(
                (split_class_counts[s, active_c] == 0.0) * (class_weights[active_c] * 100.0)
            )
            class_cost = float(np.sum(np.square(rel_err) * (1.0 + class_weights[active_c] * 50.0)))
            size_err = ((split_totals[s] + g_size - target_total[s]) / max(target_total[s], 1.0)) ** 2
            cost = class_cost + 0.5 * size_err - float(zero_bonus)

            if cost < best_cost:
                best_cost = cost
                best_split = s

        group_split_choice[g_idx] = best_split
        split_class_counts[best_split] += g_vec
        split_totals[best_split] += g_size

    result = np.empty(n_samples, dtype=object)
    for g_idx, g in enumerate(unique_groups):
        sname = split_names[int(group_split_choice[g_idx])]
        for row_idx in group_to_rows[g]:
            result[row_idx] = sname

    return result


def assign_naive_stratified_splits(
    label_ids: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """Naive wafer-level stratified split (intentionally ignores lot_name/hashes).

    Used ONLY as the leakage-ablation control against ``split_grouped``.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0")

    rng = np.random.default_rng(seed)
    n_samples = len(label_ids)
    result = np.empty(n_samples, dtype=object)

    for cls_id in np.unique(label_ids):
        idx = np.where(label_ids == cls_id)[0].copy()
        rng.shuffle(idx)
        n = len(idx)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1 if n >= 3 else 0, int(round(n * val_ratio)))
        if n_train + n_val >= n and n >= 3:
            n_train = n - 2
            n_val = 1
        result[idx[:n_train]] = "train"
        result[idx[n_train : n_train + n_val]] = "val"
        result[idx[n_train + n_val :]] = "test"

    return result


def verify_split_leakage(
    meta_labeled: pd.DataFrame,
    split_col: str = "split_grouped",
    min_fail_for_hash_grouping: int = 3,
) -> dict[str, Any]:
    """Measure cross-split lot overlap and non-trivial defect map-hash overlap."""
    splits = ("train", "val", "test")
    lot_sets: dict[str, set[str]] = {}
    hash_sets: dict[str, set[str]] = {}
    split_sizes: dict[str, int] = {}
    class_dist: dict[str, dict[str, int]] = {}

    for s in splits:
        sub = meta_labeled[meta_labeled[split_col] == s]
        split_sizes[s] = int(len(sub))
        lot_sets[s] = set(sub["lot_name"].astype(str))
        nt_def = sub[
            sub["is_defect"]
            & (sub["n_fail_dies"] >= min_fail_for_hash_grouping)
            & (sub["n_pass_dies"] >= 1)
        ]
        hash_sets[s] = set(nt_def["map_hash"].astype(str))
        class_dist[s] = {
            cls: int((sub["failure_type"] == cls).sum()) for cls in CANONICAL_CLASSES
        }

    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    lot_overlaps = {f"{a}_vs_{b}": len(lot_sets[a] & lot_sets[b]) for a, b in pairs}
    hash_overlaps = {f"{a}_vs_{b}": len(hash_sets[a] & hash_sets[b]) for a, b in pairs}

    return {
        "split_col": split_col,
        "split_sizes": split_sizes,
        "lot_overlaps": lot_overlaps,
        "nontrivial_defect_hash_overlaps": hash_overlaps,
        "total_lot_leak_pairs": int(sum(lot_overlaps.values())),
        "total_defect_hash_leak_pairs": int(sum(hash_overlaps.values())),
        "class_distribution": class_dist,
    }


def attach_splits_to_meta(
    meta_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    min_fail_for_hash_grouping: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach ``leak_group_id``, ``split_grouped``, and ``split_naive`` to full metadata."""
    out = meta_df.copy()
    out["leak_group_id"] = ""
    out["split_grouped"] = np.where(out["is_labeled"], "excluded", "unlabeled")
    out["split_naive"] = np.where(out["is_labeled"], "excluded", "unlabeled")

    clean_mask = out["is_labeled"].to_numpy(dtype=bool) & (~out["is_degenerate"].to_numpy(dtype=bool))
    labeled_clean = out.loc[clean_mask].copy()

    leak_groups = build_leak_groups(
        labeled_clean, min_fail_for_hash_grouping=min_fail_for_hash_grouping
    )
    label_ids = labeled_clean["label_id"].to_numpy(dtype=np.int64)

    grouped_splits = assign_stratified_group_splits(
        label_ids=label_ids,
        group_ids=leak_groups,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    naive_splits = assign_naive_stratified_splits(
        label_ids=label_ids,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    out.loc[clean_mask, "leak_group_id"] = leak_groups
    out.loc[clean_mask, "split_grouped"] = grouped_splits
    out.loc[clean_mask, "split_naive"] = naive_splits

    labeled_after = out.loc[clean_mask]
    grouped_report = verify_split_leakage(
        labeled_after, "split_grouped", min_fail_for_hash_grouping
    )
    naive_report = verify_split_leakage(
        labeled_after, "split_naive", min_fail_for_hash_grouping
    )

    if grouped_report["total_lot_leak_pairs"] != 0:
        raise AssertionError(f"Lot leakage detected in split_grouped: {grouped_report}")
    if grouped_report["total_defect_hash_leak_pairs"] != 0:
        raise AssertionError(f"Defect hash leakage detected in split_grouped: {grouped_report}")

    return out, {
        "n_leak_groups": int(len(np.unique(leak_groups))),
        "split_grouped": grouped_report,
        "split_naive": naive_report,
    }
