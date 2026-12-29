"""M0 Strong Traditional Baseline: LightGBM on physics/spectral/morphology features."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from wafer_diag.data.ingest import CANONICAL_CLASSES
from wafer_diag.engine.evaluate import evaluate_multiclass


def train_and_evaluate_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    model_cfg: dict[str, Any],
    save_model_path: str | Path | None = None,
) -> tuple[lgb.LGBMClassifier, dict[str, Any], np.ndarray, np.ndarray]:
    """Train a multiclass LightGBM classifier with early stopping and unified evaluation."""
    n_classes = len(CANONICAL_CLASSES)
    seed = int(model_cfg.get("seed", 42))

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=n_classes,
        n_estimators=int(model_cfg.get("n_estimators", 1200)),
        learning_rate=float(model_cfg.get("learning_rate", 0.05)),
        num_leaves=int(model_cfg.get("num_leaves", 63)),
        min_child_samples=int(model_cfg.get("min_child_samples", 25)),
        subsample=float(model_cfg.get("subsample", 0.8)),
        subsample_freq=1,
        colsample_bytree=float(model_cfg.get("colsample_bytree", 0.8)),
        reg_alpha=float(model_cfg.get("reg_alpha", 0.1)),
        reg_lambda=float(model_cfg.get("reg_lambda", 1.0)),
        class_weight=model_cfg.get("class_weight", "balanced"),
        random_state=seed,
        n_jobs=int(model_cfg.get("n_jobs", -1)),
        verbose=-1,
    )

    t_fit0 = time.perf_counter()
    early_stop = int(model_cfg.get("early_stopping_rounds", 60))
    clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=early_stop, verbose=False)],
    )
    train_seconds = time.perf_counter() - t_fit0

    val_probs = clf.predict_proba(X_val)

    # Inference latency measurement on test set
    t_inf0 = time.perf_counter()
    test_probs = clf.predict_proba(X_test)
    inf_seconds = time.perf_counter() - t_inf0
    ms_per_wafer = (inf_seconds * 1000.0) / max(len(X_test), 1)

    val_metrics = evaluate_multiclass(y_val, val_probs)
    test_metrics = evaluate_multiclass(y_test, test_probs)

    # Gain-based feature importance (top 20)
    importances = clf.booster_.feature_importance(importance_type="gain")
    feat_names = list(X_train.columns)
    order = np.argsort(importances)[::-1]
    top_features = [
        {"feature": feat_names[int(i)], "gain": round(float(importances[int(i)]), 2)}
        for i in order[:20]
    ]

    if save_model_path is not None:
        out = Path(save_model_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        clf.booster_.save_model(str(out))

    result = {
        "n_features": int(X_train.shape[1]),
        "best_iteration": int(clf.best_iteration_ or model_cfg.get("n_estimators", 0)),
        "train_seconds": round(train_seconds, 2),
        "test_infer_ms_per_wafer": round(ms_per_wafer, 5),
        "val": val_metrics,
        "test": test_metrics,
        "top_features_by_gain": top_features,
    }
    return clf, result, val_probs, test_probs
