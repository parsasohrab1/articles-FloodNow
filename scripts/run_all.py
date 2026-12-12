#!/usr/bin/env python3
"""One-command reproducible FloodNow run."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from src.floodnow.pipeline import run

    results = run(ROOT)
    # environment lock
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (ROOT / "environment.lock").write_text(freeze, encoding="utf-8")
    print("TRL:", results["trl_statement"])
    print("Wrote", ROOT / "results" / "results.json")
    print(json.dumps(results["temporal_test"], indent=2))
    print(json.dumps(results["external_sites"], indent=2))


if __name__ == "__main__":
    main()
