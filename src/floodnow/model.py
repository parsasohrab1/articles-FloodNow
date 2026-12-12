"""Train / infer high-flow classifiers with conformal-style abstention."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .preprocess import FEATURE_COLS


def make_model(kind: str = "hgb"):
    if kind == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        )
    if kind == "gb":
        return GradientBoostingClassifier(random_state=42)
    return HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.08,
        max_iter=200,
        random_state=42,
        class_weight="balanced",
    )


def fit_predict_proba(model, X_train, y_train, X):
    model.fit(X_train, y_train)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    # fallback decision function
    s = model.decision_function(X)
    return 1 / (1 + np.exp(-s))


def conformal_threshold(y_cal, p_cal, target_precision: float = 0.7):
    """Choose score threshold to meet approximate precision on calibration set."""
    order = np.argsort(-p_cal)
    tp = 0
    fp = 0
    thr = 1.0
    for i in order:
        if y_cal[i] == 1:
            tp += 1
        else:
            fp += 1
        prec = tp / max(tp + fp, 1)
        if prec >= target_precision and (tp + fp) >= 20:
            thr = float(p_cal[i])
            break
    if thr == 1.0 and len(p_cal):
        thr = float(np.quantile(p_cal, 0.9))
    return thr


def decide(proba, thr):
    alert = (proba >= thr).astype(int)
    abstain = (proba < thr * 0.85).astype(int) & (proba >= thr * 0.5)
    return alert, abstain
