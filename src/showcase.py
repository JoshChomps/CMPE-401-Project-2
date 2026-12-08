"""Figures that show both models at work on held-out test data (no training).

    python -m src.showcase

* FordA: the final model M8 (committed seed-42 weights in `models/forda_m8/`) on test series
  picked at random with a fixed seed: three correct per class and three of its errors.
* Jena: the first 14 days of the test period, hourly: actual temperature 13 h ahead against the
  official LSTM, the shuffled-window LSTM (both seed 42, from the audit's run cache, trained if
  absent) and ridge regression.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.utils import RESULTS_DIR, ROOT_DIR

OUT = RESULTS_DIR / "figures" / "showcase"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GOOD, BAD = "#0aac23", "#dc3c3d"
plt.rcParams.update({
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})


def forda() -> None:
    from src.classification.baseline import load_forda
    from src.classification.engine import build_model

    mdir = ROOT_DIR / "models" / "forda_m8"
    manifest = json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))
    _, _, x, y, n_classes = load_forda(seed=42)
    model = build_model(manifest["config"], x.shape[1:], n_classes, seed=42)
    model.load_weights(str(mdir / manifest["seeds"]["42"]["file"]))
    prob = model.predict(x, batch_size=256, verbose=0)
    pred = prob.argmax(1)
    acc = float(np.mean(pred == y))

    rng = np.random.default_rng(0)
    rows = [
        ("Correct: class −1", rng.choice(np.flatnonzero((pred == y) & (y == 0)), 3, replace=False)),
        ("Correct: class 1", rng.choice(np.flatnonzero((pred == y) & (y == 1)), 3, replace=False)),
        (f"Errors ({int(np.sum(pred != y))} of {len(y)} test series)",
         rng.choice(np.flatnonzero(pred != y), 3, replace=False)),
    ]
    name = {0: "−1", 1: "1"}
    fig, axes = plt.subplots(3, 3, figsize=(12, 6.4), dpi=150, sharex=True, sharey=True)
    for r, (label, idx) in enumerate(rows):
        axes[r, 0].set_ylabel(label, fontsize=9, fontweight="bold", color=INK)
        for c, i in enumerate(idx):
            ax = axes[r, c]
            ax.plot(x[i, :, 0], color=BLUE, linewidth=0.9)
            ok = pred[i] == y[i]
            ax.set_title(f"{'✓' if ok else '✗'} test #{i}: true {name[y[i]]}, predicted {name[pred[i]]} "
                         f"({prob[i, pred[i]]:.0%})", fontsize=9, color=GOOD if ok else BAD, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("time step (500 samples of engine noise)")
    fig.suptitle(f"FordA: the final model (M8, seed 42) on held-out test series; test accuracy {acc:.3f}",
                 fontsize=11, fontweight="bold", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "forda_predictions.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[showcase] FordA seed 42 test accuracy {acc:.4f}")


def jena() -> None:
    from sklearn.linear_model import Ridge

    from src.forecasting.engine import BASE_CONFIG, WindowDataset, _raw, label_index, prepare, run, window_starts

    # the audit's seed-42 runs: read from the run cache, or trained (2–3 GPU-minutes each) if absent
    lstm = run(dict(BASE_CONFIG), seed=42, tag="official")["test"]
    shuf = run({**BASE_CONFIG, "shuffle": True}, seed=42, tag="official_shuffled")["test"]
    # ridge exactly as in naive_baselines(): cleaned wind speed, every 6th training window
    cfg = {**BASE_CONFIG, "clean_wv": True}
    data = prepare(cfg)
    tr = window_starts(data, "train", cfg)[::6]
    xtr, ytr = WindowDataset(data, tr, {**cfg, "batch_size": len(tr)}, shuffle=False)[0]
    ridge = Ridge(alpha=1.0).fit(xtr.reshape(len(xtr), -1), ytr.ravel())
    s = window_starts(data, "test", cfg)[: 14 * 24 * 6 : 6]
    xs, ys = WindowDataset(data, s, {**cfg, "batch_size": len(s)}, shuffle=False)[0]
    denorm = lambda v: v * data["t_std"] + data["t_mean"]  # noqa: E731
    y, r = denorm(ys.ravel()), denorm(ridge.predict(xs.reshape(len(xs), -1)))
    assert np.allclose(y, lstm["trace"]["y_degC"], atol=1e-2), "trace windows do not match"
    when = pd.to_datetime(_raw()["Date Time"].to_numpy()[label_index(s, cfg)], format="%d.%m.%Y %H:%M:%S")

    series = [
        ("Official LSTM", np.array(lstm["trace"]["pred_degC"]), BLUE, lstm["mae_degC"]),
        ("LSTM, shuffled windows", np.array(shuf["trace"]["pred_degC"]), ORANGE, shuf["mae_degC"]),
        ("Ridge regression", r, AQUA, json.loads((RESULTS_DIR / "forecast_search" / "baselines.json")
                                                 .read_text())["test"]["ridge_linear"]["mae_degC"]),
    ]
    fig, ax = plt.subplots(figsize=(12, 4.8), dpi=150)
    ax.plot(when, y, color=INK, linewidth=2.0, label="Actual temperature")
    for label, p, color, full_mae in series:
        mae = np.mean(np.abs(p - y))
        ax.plot(when, p, color=color, linewidth=1.3,
                label=f"{label}: MAE {mae:.2f} °C on these 14 days, {full_mae:.2f} °C on the full test set")
    ax.set_ylabel("temperature 13 h ahead (°C)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    ax.margins(x=0.01)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=8.5, ncol=2)
    ax.set_title("Jena Climate: forecasts 13 h ahead over the first 14 days of the test period (hourly, seed 42)",
                 fontsize=11, fontweight="bold", loc="left")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "jena_forecast.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    for label, p, _, _ in series:
        print(f"[showcase] Jena {label}: MAE over the 14 days {np.mean(np.abs(p - y)):.3f}")


if __name__ == "__main__":
    forda()
    jena()
