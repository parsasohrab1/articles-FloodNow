"""End-to-end FloodNow pipeline: ingest → train → validate → replay → artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .download import download_all
from .evaluate import binary_report
from .model import conformal_threshold, decide, fit_predict_proba, make_model
from .preprocess import FEATURE_COLS, add_features, pool_mask, temporal_split
from .replay import operational_replay


def _load_sites(data_raw: Path):
    path = data_raw / "resolved_sites.json"
    if not path.exists():
        raise RuntimeError("resolved_sites.json missing; run download first")
    obj = json.loads(path.read_text(encoding="utf-8"))
    return obj["train_sites"], obj["external_sites"]


def run(root: Path | None = None) -> dict:
    root = root or Path(__file__).resolve().parents[2]
    data_raw = root / "data" / "raw"
    results_dir = root / "results"
    fig_dir = root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    combined_path = data_raw / "usgs_daily_discharge_all.csv"
    if not combined_path.exists() or not (data_raw / "resolved_sites.json").exists():
        download_all(data_raw)
    TRAIN_SITES, EXTERNAL_SITES = _load_sites(data_raw)
    raw = pd.read_csv(combined_path, dtype={"site_id": str}, parse_dates=["date"])
    raw["site_id"] = raw["site_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(8)
    feat = add_features(raw)

    train_pool = pool_mask(feat, TRAIN_SITES)
    external = pool_mask(feat, EXTERNAL_SITES)
    train, val, test = temporal_split(train_pool)

    model = make_model("hgb")
    baseline = make_model("logreg")
    p_val = fit_predict_proba(model, train[FEATURE_COLS].values, train["high_flow"].values, val[FEATURE_COLS].values)
    thr = conformal_threshold(val["high_flow"].values, p_val, target_precision=0.65)
    # refit on train+val for test / external
    tv = pd.concat([train, val], ignore_index=True)
    p_test = fit_predict_proba(model, tv[FEATURE_COLS].values, tv["high_flow"].values, test[FEATURE_COLS].values)
    p_ext = model.predict_proba(external[FEATURE_COLS].values)[:, 1]
    p_base = fit_predict_proba(
        baseline, tv[FEATURE_COLS].values, tv["high_flow"].values, test[FEATURE_COLS].values
    )

    pred_test, _ = decide(p_test, thr)
    pred_ext, _ = decide(p_ext, thr)
    pred_base = (p_base >= 0.5).astype(int)

    # Leave-one-site-out on train pool (temporal train years only)
    loso = []
    for site in TRAIN_SITES:
        tr = train[train["site_id"] != site]
        te = train_pool[(train_pool["site_id"] == site) & (train_pool["date"] > "2019-12-31")]
        if len(tr) < 200 or len(te) < 50 or te["high_flow"].sum() < 5:
            continue
        m = make_model("hgb")
        p = fit_predict_proba(m, tr[FEATURE_COLS].values, tr["high_flow"].values, te[FEATURE_COLS].values)
        pred = (p >= thr).astype(int)
        loso.append({"held_out_site": site, **binary_report(te["high_flow"].values, p, pred)})

    replay = operational_replay(train_pool)

    results = {
        "product": "FloodNow",
        "trl_statement": (
            "TRL5 — integrated prototype validated on real USGS NWIS daily discharge "
            f"({len(TRAIN_SITES)} urban train-pool gauges + {len(EXTERNAL_SITES)} independent external gauges) "
            "in a relevant operational-replay environment (rolling monthly walk-forward with latency, drift, and failure reporting)."
        ),
        "data": {
            "source": "USGS NWIS daily values parameter 00060",
            "n_rows_raw": int(len(raw)),
            "n_rows_features": int(len(feat)),
            "train_sites": TRAIN_SITES,
            "external_sites": EXTERNAL_SITES,
            "date_min": str(raw["date"].min().date()),
            "date_max": str(raw["date"].max().date()),
        },
        "threshold": thr,
        "temporal_test": binary_report(test["high_flow"].values, p_test, pred_test, prefix="test_"),
        "baseline_logreg_test": binary_report(test["high_flow"].values, p_base, pred_base, prefix="base_"),
        "external_sites": binary_report(external["high_flow"].values, p_ext, pred_ext, prefix="ext_"),
        "leave_one_site_out": loso,
        "operational_replay": replay,
        "honesty_notes": [
            "Not a city flood-operations deployment; relevant environment = public gauge operational replay.",
            "High-flow labels use site-wise empirical 95th percentile of observed discharge.",
        ],
    }

    # Figures
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(p_test[test["high_flow"].values == 0], bins=30, alpha=0.6, label="non-event", density=True)
    ax.hist(p_test[test["high_flow"].values == 1], bins=30, alpha=0.6, label="high-flow", density=True)
    ax.axvline(thr, color="k", ls="--", label=f"thr={thr:.3f}")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Density")
    ax.set_title("FloodNow temporal test score distributions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_score_distributions.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    site = TRAIN_SITES[0]
    s = test[test["site_id"] == site].sort_values("date")
    if len(s):
        ax.plot(s["date"], s["discharge_cfs"], lw=0.8, label="discharge")
        sp = pd.Series(p_test, index=test.index)
        ax2 = ax.twinx()
        ax2.plot(s["date"], sp.loc[s.index], color="C1", lw=0.8, label="alert score")
        ax.set_title(f"Operational series + scores — site {site}")
        ax.set_ylabel("cfs")
        ax2.set_ylabel("proba")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_site_timeseries.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    metrics = [
        results["temporal_test"].get("test_pr_auc"),
        results["external_sites"].get("ext_pr_auc"),
        results["baseline_logreg_test"].get("base_pr_auc"),
    ]
    ax.bar(["HGB test", "HGB external", "LogReg test"], [m or 0 for m in metrics], color=["#1f77b4", "#2ca02c", "#ff7f0e"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("PR-AUC")
    ax.set_title("FloodNow discrimination")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_pr_auc.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        ["hit_rate", "false_alarm", "drift_mean"],
        [
            replay["replay_hit_rate_on_high_flow"],
            replay["replay_false_alarm_rate"],
            replay["drift_mean_abs_shift"] or 0,
        ],
    )
    ax.set_title("Operational replay summary")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_replay.png", dpi=150)
    plt.close(fig)

    (results_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    # decision/alert export
    alert_df = pd.DataFrame(replay.get("alerts_sample") or [])
    alert_df.to_csv(results_dir / "alerts_sample.csv", index=False)
    return results


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("trl_statement", "temporal_test", "external_sites")}, indent=2))
