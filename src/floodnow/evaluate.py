"""Metrics for held-out, temporal, and external-site validation."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_report(y_true, proba, pred, prefix: str = "") -> dict:
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = np.asarray(pred).astype(int)
    out = {
        f"{prefix}n": int(len(y_true)),
        f"{prefix}pos_rate": float(y_true.mean()) if len(y_true) else None,
        f"{prefix}accuracy": float(accuracy_score(y_true, pred)) if len(y_true) else None,
        f"{prefix}precision": float(precision_score(y_true, pred, zero_division=0)),
        f"{prefix}recall": float(recall_score(y_true, pred, zero_division=0)),
        f"{prefix}f1": float(f1_score(y_true, pred, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        out[f"{prefix}roc_auc"] = float(roc_auc_score(y_true, proba))
        out[f"{prefix}pr_auc"] = float(average_precision_score(y_true, proba))
        out[f"{prefix}brier"] = float(brier_score_loss(y_true, proba))
    else:
        out[f"{prefix}roc_auc"] = None
        out[f"{prefix}pr_auc"] = None
        out[f"{prefix}brier"] = None
    return out
