"""Streaming / rolling operational-replay simulation on real USGS series."""
from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
import pandas as pd

from .model import decide, make_model
from .preprocess import FEATURE_COLS


def operational_replay(
    df: pd.DataFrame,
    train_end: str = "2019-12-31",
    step_days: int = 30,
    refit_every: int = 180,
) -> Dict:
    """Walk forward in calendar time: refit periodically, emit alerts with latency stats."""
    df = df.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(sorted(df["date"].unique()))
    start = pd.Timestamp(train_end) + pd.Timedelta(days=1)
    cursor_dates = dates[dates >= start]
    if len(cursor_dates) == 0:
        raise RuntimeError("No post-train dates for operational replay")

    model = make_model("hgb")
    history = df[df["date"] <= train_end]
    Xh = history[FEATURE_COLS].values
    yh = history["high_flow"].values
    t0 = time.perf_counter()
    model.fit(Xh, yh)
    fit_ms = (time.perf_counter() - t0) * 1000

    alerts: List[dict] = []
    latencies = []
    drift_scores = []
    failures = []
    last_refit = pd.Timestamp(train_end)
    window_start = start
    y_true_all = []
    y_pred_all = []
    p_all = []

    while window_start <= cursor_dates.max():
        window_end = window_start + pd.Timedelta(days=step_days - 1)
        batch = df[(df["date"] >= window_start) & (df["date"] <= window_end)]
        if batch.empty:
            window_start += pd.Timedelta(days=step_days)
            continue
        if (window_start - last_refit).days >= refit_every:
            hist = df[df["date"] < window_start]
            if len(hist) >= 500:
                t0 = time.perf_counter()
                try:
                    model.fit(hist[FEATURE_COLS].values, hist["high_flow"].values)
                    fit_ms = (time.perf_counter() - t0) * 1000
                    last_refit = window_start
                except Exception as e:  # noqa: BLE001
                    failures.append({"date": str(window_start.date()), "error": str(e), "type": "refit"})

        t0 = time.perf_counter()
        try:
            proba = model.predict_proba(batch[FEATURE_COLS].values)[:, 1]
            thr = 0.5
            pred, abstain = decide(proba, thr)
            latency = (time.perf_counter() - t0) * 1000 / max(len(batch), 1)
            latencies.append(latency)
        except Exception as e:  # noqa: BLE001
            failures.append({"date": str(window_start.date()), "error": str(e), "type": "infer"})
            window_start += pd.Timedelta(days=step_days)
            continue

        # Simple drift: KS-like mean shift of log_q_lag1 vs training
        train_mean = float(history["log_q_lag1"].mean())
        batch_mean = float(batch["log_q_lag1"].mean())
        drift = abs(batch_mean - train_mean)
        drift_scores.append({"window_start": str(window_start.date()), "mean_shift": drift})

        for i, row in enumerate(batch.itertuples()):
            y_true_all.append(int(row.high_flow))
            y_pred_all.append(int(pred[i]))
            p_all.append(float(proba[i]))
            if pred[i] == 1:
                alerts.append(
                    {
                        "date": str(pd.Timestamp(row.date).date()),
                        "site_id": row.site_id,
                        "proba": float(proba[i]),
                        "true_high_flow": int(row.high_flow),
                        "decision": "ALERT",
                    }
                )

        window_start += pd.Timedelta(days=step_days)

    y_true_all = np.asarray(y_true_all)
    y_pred_all = np.asarray(y_pred_all)
    hit = float(((y_true_all == 1) & (y_pred_all == 1)).sum() / max((y_true_all == 1).sum(), 1))
    far = float(((y_true_all == 0) & (y_pred_all == 1)).sum() / max((y_true_all == 0).sum(), 1))
    return {
        "n_steps": len(latencies),
        "n_alerts": len(alerts),
        "latency_ms_per_row_mean": float(np.mean(latencies)) if latencies else None,
        "latency_ms_per_row_p95": float(np.percentile(latencies, 95)) if latencies else None,
        "initial_fit_ms": fit_ms,
        "drift_mean_abs_shift": float(np.mean([d["mean_shift"] for d in drift_scores])) if drift_scores else None,
        "drift_max_abs_shift": float(np.max([d["mean_shift"] for d in drift_scores])) if drift_scores else None,
        "failure_cases": failures,
        "n_failures": len(failures),
        "replay_hit_rate_on_high_flow": hit,
        "replay_false_alarm_rate": far,
        "alerts_sample": alerts[:25],
        "n_replay_rows": int(len(y_true_all)),
    }
