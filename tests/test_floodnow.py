from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from src.floodnow.model import conformal_threshold, decide, make_model
from src.floodnow.preprocess import FEATURE_COLS, add_features


def test_features_and_model_smoke():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2018-01-01", periods=200, freq="D")
    df = pd.DataFrame(
        {
            "site_id": ["00000000"] * 200,
            "date": dates,
            "discharge_cfs": rng.lognormal(mean=5, sigma=0.5, size=200),
            "qualifiers": [""] * 200,
        }
    )
    feat = add_features(df)
    assert set(FEATURE_COLS).issubset(feat.columns)
    assert feat["high_flow"].isin([0, 1]).all()
    m = make_model("logreg")
    X = feat[FEATURE_COLS].values
    y = feat["high_flow"].values
    m.fit(X[:150], y[:150])
    p = m.predict_proba(X[150:])[:, 1]
    thr = conformal_threshold(y[150:], p)
    alert, abstain = decide(p, thr)
    assert len(alert) == len(p)


def test_results_json_schema_if_present():
    path = ROOT / "results" / "results.json"
    if not path.exists():
        pytest.skip("results not generated yet")
    data = json.loads(path.read_text())
    assert "trl_statement" in data
    assert data["trl_statement"].startswith("TRL5")
    assert "TRL4" not in data["trl_statement"]
    assert "temporal_test" in data
    assert "external_sites" in data
    assert "operational_replay" in data
