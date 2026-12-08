"""Numbers for the Jena protocol audit (docs/jena_audit.md §3).

Naive and ridge references on the leak-free windows, plus the official LSTM on 3 seeds, in the
official chronological batch order and (as a control) with training windows shuffled every epoch.
Runs are cached by (config hash, seed), so a second call only re-reads them.

    python -m src.forecasting.report
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import json
import sys

import numpy as np

from src.common.utils import RESULTS_DIR
from src.forecasting.engine import BASE_CONFIG, naive_baselines, run

OUT_DIR = RESULTS_DIR / "forecast_search"
SEEDS = (42, 43, 44)
REFERENCES = (("Persistence (last observed T)", "persistence_13h"), ("24 h diurnal naive", "diurnal_24h"),
              ("Ridge regression on the 120 × 7 window", "ridge_linear"))


def baselines() -> dict:
    path = OUT_DIR / "baselines.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(naive_baselines(), indent=2))
    return json.loads(path.read_text())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    base = baselines()
    official = [run(dict(BASE_CONFIG), seed=s, tag="official") for s in SEEDS]
    shuffled = [run({**BASE_CONFIG, "shuffle": True}, seed=s, tag="official_shuffled") for s in SEEDS]
    lines = ["| Forecaster | Val MAE (°C) | Val RMSE | Test MAE (°C) | Test RMSE |", "| :--- | :---: | :---: | :---: | :---: |"]
    for name, key in REFERENCES:
        v, t = base["val"][key], base["test"][key]
        lines.append(f"| {name} | {v['mae_degC']:.3f} | {v['rmse_degC']:.3f} | {t['mae_degC']:.3f} | {t['rmse_degC']:.3f} |")
    for name, recs in (("Official `LSTM(32)`, 10 epochs, chronological batches", official),
                       ("Same, training windows shuffled every epoch", shuffled)):
        mean = lambda split, m: np.mean([r[split][m] for r in recs])  # noqa: E731
        per_seed = " / ".join(f"{r['test']['mae_degC']:.3f}" for r in recs)
        lines.append(f"| {name} (seeds {SEEDS[0]}–{SEEDS[-1]}: {per_seed}) | {mean('val', 'mae_degC'):.3f} | "
                     f"{mean('val', 'rmse_degC'):.3f} | {mean('test', 'mae_degC'):.3f} | {mean('test', 'rmse_degC'):.3f} |")
    (OUT_DIR / "audit_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
