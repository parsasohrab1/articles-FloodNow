"""Feature engineering and high-flow labels for FloodNow."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .download import EXTERNAL_SITES, TRAIN_SITES


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for site, g in df.groupby("site_id", sort=False):
        g = g.sort_values("date").copy()
        g["log_q"] = np.log1p(g["discharge_cfs"].clip(lower=0))
        for lag in (1, 2, 3, 7):
            g[f"log_q_lag{lag}"] = g["log_q"].shift(lag)
        g["log_q_roll7"] = g["log_q"].rolling(7, min_periods=3).mean()
        g["log_q_roll14"] = g["log_q"].rolling(14, min_periods=7).mean()
        g["delta_1"] = g["log_q"].diff(1)
        # High-flow event: exceed site-specific 95th percentile of historical train years later applied;
        # provisional site percentile for labeling uses full local series (documented).
        thr = g["discharge_cfs"].quantile(0.95)
        g["high_flow"] = (g["discharge_cfs"] >= thr).astype(int)
        g["site_q95"] = thr
        out.append(g)
    feat = pd.concat(out, ignore_index=True)
    feat = feat.dropna().reset_index(drop=True)
    return feat


FEATURE_COLS = [
    "log_q_lag1",
    "log_q_lag2",
    "log_q_lag3",
    "log_q_lag7",
    "log_q_roll7",
    "log_q_roll14",
    "delta_1",
]


def temporal_split(df: pd.DataFrame, train_end: str = "2019-12-31", val_end: str = "2021-12-31"):
    train = df[df["date"] <= train_end]
    val = df[(df["date"] > train_end) & (df["date"] <= val_end)]
    test = df[df["date"] > val_end]
    return train, val, test


def pool_mask(df: pd.DataFrame, sites):
    return df[df["site_id"].isin(sites)].copy()
