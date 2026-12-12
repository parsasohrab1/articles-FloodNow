# FloodNow

Urban high-flow early-warning **integrated prototype** on real USGS NWIS daily discharge.

## TRL evidence

| Claim | Evidence |
|---|---|
| Real public data download | `src/floodnow/download.py` → USGS NWIS DV `00060` for 8 gauges (2010–2023) |
| Ingest + preprocessing | `preprocess.py` lags/rolls + site 95th-percentile high-flow labels |
| Model train/infer | HistGradientBoosting + logistic baseline (`model.py`) |
| Held-out temporal validation | Train ≤2019, val 2020–2021, test 2022–2023 |
| Leave-one-site-out | Reported per train-pool site in `results.json` |
| External independent sites | Willamette (14211720) + Colorado Grand Canyon (09380000) |
| Operational replay | Rolling monthly walk-forward with latency, drift, failure cases (`replay.py`) |
| Alerts / decisions | `results/alerts_sample.csv` |
| Unit tests | `tests/test_floodnow.py` |
| One-command run | `python scripts/run_all.py` |
| Artifacts | `results/results.json`, `figures/`, `environment.lock` |

**TRL5** — integrated prototype validated on real USGS NWIS daily discharge (6 urban train-pool gauges + 2 independent external gauges) in a relevant operational-replay environment (rolling walk-forward with latency, drift, and failure reporting). Not a municipal flood-operations deployment.

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/run_all.py
python -m pytest -q
```

## Author

Mohammad Parsa Sohrabi · Petro Pala Toos, Tehran, Iran · Parsa International Group, Istanbul, Türkiye · oil.ms.sohrabi@gmail.com
