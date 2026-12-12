"""Download full USGS NWIS daily discharge for urban gauges (real public data)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

# Urban / peri-urban USGS gauges with multi-year daily discharge (cfs, param 00060).
# External-validation sites are held out of training by site id (leave-one-site-out).
# Candidate urban / peri-urban gauges; download keeps sites that return data.
CANDIDATE_TRAIN = [
    "01646500",  # Potomac River near Washington, DC
    "01463500",  # Delaware River at Trenton, NJ
    "01302020",  # Hudson vicinity NY
    "07374000",  # Mississippi River at Baton Rouge, LA
    "01651800",  # Anacostia / DC metro
    "05454500",  # Iowa River at Iowa City
    "06893000",  # Missouri River at Kansas City
    "03339000",  # Wabash River at Lafayette, IN
]
CANDIDATE_EXTERNAL = [
    "14211720",  # Willamette River at Portland, OR
    "09380000",  # Colorado River near Grand Canyon
    "11447650",  # Sacramento River at Freeport, CA
]
TRAIN_SITES = list(CANDIDATE_TRAIN)  # overwritten after download with sites that returned data
EXTERNAL_SITES = list(CANDIDATE_EXTERNAL)
ALL_SITES = TRAIN_SITES + EXTERNAL_SITES
START = "2010-01-01"
END = "2023-12-31"
PARAM = "00060"


def fetch_site(site: str, start: str = START, end: str = END) -> pd.DataFrame:
    url = (
        "https://waterservices.usgs.gov/nwis/dv/"
        f"?format=json&sites={site}&parameterCd={PARAM}&startDT={start}&endDT={end}"
    )
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    payload = r.json()
    series = payload.get("value", {}).get("timeSeries", [])
    rows = []
    for ts in series:
        var = ts.get("variable", {}).get("variableCode", [{}])[0].get("value")
        if var != PARAM:
            continue
        for v in ts["values"][0]["value"]:
            if v.get("value") in (None, "", "-999999"):
                continue
            rows.append(
                {
                    "site_id": site,
                    "date": pd.to_datetime(v["dateTime"]).tz_localize(None),
                    "discharge_cfs": float(v["value"]),
                    "qualifiers": v.get("qualifiers", ""),
                }
            )
    return pd.DataFrame(rows)


def download_all(data_dir: Path) -> Path:
    global TRAIN_SITES, EXTERNAL_SITES, ALL_SITES
    data_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    meta = {"sites": {}, "skipped": {}, "start": START, "end": END, "parameter": PARAM}
    ok_train, ok_ext = [], []
    for site in CANDIDATE_TRAIN + CANDIDATE_EXTERNAL:
        role = "external" if site in CANDIDATE_EXTERNAL else "train_pool"
        try:
            df = fetch_site(site)
        except Exception as e:  # noqa: BLE001
            meta["skipped"][site] = str(e)
            continue
        if df.empty or len(df) < 1000:
            meta["skipped"][site] = f"insufficient rows ({len(df)})"
            continue
        out = data_dir / f"usgs_dv_{site}.csv"
        df.to_csv(out, index=False)
        meta["sites"][site] = {
            "n_rows": int(len(df)),
            "min_date": str(df["date"].min().date()),
            "max_date": str(df["date"].max().date()),
            "role": role,
            "path": str(out.name),
        }
        frames.append(df)
        (ok_ext if role == "external" else ok_train).append(site)
    if len(ok_train) < 4 or len(ok_ext) < 1:
        raise RuntimeError(f"Need ≥4 train and ≥1 external USGS sites; got {ok_train} / {ok_ext}")
    TRAIN_SITES = ok_train
    EXTERNAL_SITES = ok_ext
    ALL_SITES = TRAIN_SITES + EXTERNAL_SITES
    meta["train_sites"] = TRAIN_SITES
    meta["external_sites"] = EXTERNAL_SITES
    combined = pd.concat(frames, ignore_index=True).sort_values(["site_id", "date"])
    path = data_dir / "usgs_daily_discharge_all.csv"
    combined.to_csv(path, index=False)
    (data_dir / "download_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # Persist resolved site lists for other modules
    (data_dir / "resolved_sites.json").write_text(
        json.dumps({"train_sites": TRAIN_SITES, "external_sites": EXTERNAL_SITES}, indent=2),
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    p = download_all(root / "data" / "raw")
    print("wrote", p)
