"""Unified evaluation metrics (Macro-F1, PR-AUC, ECE, Confusion Matrix) for all models."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from wafer_diag.data.ingest import CANONICAL_CLASSES, DEFECT_CLASSES


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.count_nonzero(mask))
        if cnt > 0:
            acc = float(accuracies[mask].mean())
            conf = float(confidences[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def evaluate_multiclass(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: tuple[str, ...] = CANONICAL_CLASSES,
) -> dict[str, Any]:
    """Compute standardized metrics shared across M0 (LGBM), M1 (CNN), and M2 (Hybrid)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    n_classes = len(class_names)
    preds = np.argmax(probs, axis=1)

    labels_idx = np.arange(n_classes)
    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, preds, labels=labels_idx, average=None, zero_division=0
    )

    pr_aucs: list[float] = []
    per_class: dict[str, dict[str, float | int]] = {}
    for c_idx, cname in enumerate(class_names):
        y_bin = (y_true == c_idx).astype(np.int32)
        if y_bin.sum() > 0:
            ap = float(average_precision_score(y_bin, probs[:, c_idx]))
        else:
            ap = float("nan")
        pr_aucs.append(ap)
        per_class[cname] = {
            "precision": round(float(prec[c_idx]), 5),
            "recall": round(float(rec[c_idx]), 5),
            "f1": round(float(f1[c_idx]), 5),
            "pr_auc": None if np.isnan(ap) else round(ap, 5),
            "support": int(supp[c_idx]),
        }

    defect_indices = [i for i, c in enumerate(class_names) if c in DEFECT_CLASSES]
    valid_pr_all = [x for x in pr_aucs if not np.isnan(x)]
    valid_pr_def = [pr_aucs[i] for i in defect_indices if not np.isnan(pr_aucs[i])]

    macro_f1 = float(f1_score(y_true, preds, labels=labels_idx, average="macro", zero_division=0))
    defect_macro_f1 = float(np.mean([f1[i] for i in defect_indices]))
    weighted_f1 = float(
        f1_score(y_true, preds, labels=labels_idx, average="weighted", zero_division=0)
    )
    acc = float(accuracy_score(y_true, preds))
    ece = compute_ece(y_true, probs)
    cm = confusion_matrix(y_true, preds, labels=labels_idx)

    return {
        "n_samples": int(len(y_true)),
        "macro_f1": round(macro_f1, 5),
        "defect_macro_f1": round(defect_macro_f1, 5),
        "weighted_f1": round(weighted_f1, 5),
        "accuracy": round(acc, 5),
        "macro_pr_auc": round(float(np.mean(valid_pr_all)), 5) if valid_pr_all else None,
        "defect_macro_pr_auc": round(float(np.mean(valid_pr_def)), 5) if valid_pr_def else None,
        "ece": round(ece, 5),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
