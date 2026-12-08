"""Configurable Jena Climate forecasting engine (Track B).

Protocol (identical for every run, deliberately stricter than the official example):
  * chronological split 70% train / 15% validation / 15% test (official: 71.5/28.5,
    no test split);
  * normalization statistics from the TRAIN segment only (after optional cleaning);
  * windows never cross a split boundary (each split builds windows from its own rows);
  * protocol v2: windows never span a timestamp irregularity. The CSV has 7 non-10-minute
    steps (5 gaps up to 74 h, 2 backward jumps); row-offset windows across one have the
    wrong horizon, so every step from the first input row to the label row must be 10 min;
  * protocol v3: training batches are fed in chronological order unless `shuffle` is set,
    as in the official tf.data pipeline. Up to v2, `fit` silently shuffled the order of the
    PyDataset's batches every epoch (Keras' default `shuffle=True`), so the "official" runs
    were partly shuffled;
  * target = temperature at row s + past + future for a window starting at row s,
    sampled every `step` rows -> 13 h after the last observation (official definition);
  * selection metric = validation MAE in degC; test metrics stored for reporting only.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import hashlib
import json
import math
import time
from functools import lru_cache

import keras
from keras import layers
import numpy as np
import pandas as pd

from src.common.utils import DATA_DIR, RESULTS_DIR, get_environment_info, set_seed, ResourceGuard, wait_for_resources

RUNS_DIR = RESULTS_DIR / "forecast_search" / "runs"
OFFICIAL_FEATURES = [
    "p (mbar)", "T (degC)", "VPmax (mbar)", "VPdef (mbar)", "sh (g/kg)", "rho (g/m**3)", "wv (m/s)",
]
TEMP = "T (degC)"
SPLITS = (0.70, 0.85)  # train end, val end (fractions of rows)
PROTOCOL_VERSION = 3  # v1 (archived): windows across timestamp irregularities; v2: Keras shuffled batch order

BASE_CONFIG: dict = {
    # data
    "features": "official7",  # official7 | all14
    "clean_wv": False,  # interpolate the -9999 wind-speed sentinels
    "time_features": False,  # sin/cos of time-of-day and time-of-year
    "past": 720,  # rows of history (720 = 120 h at 10-min resolution)
    "step": 6,  # sub-sampling inside the window (6 = hourly)
    "future": 72,  # official offset; label is 13 h after the last observation
    "target": "absolute",  # absolute | delta (T_target - T_last_observed)
    # model
    "cell": "lstm",  # lstm | gru
    "units": 32,
    "num_layers": 1,
    "bidirectional": False,
    "dropout": 0.0,  # dropout on recurrent outputs (keeps the cuDNN kernel)
    "dense_units": [],
    # optimisation
    "loss": "mse",  # mse | huber | mae
    "learning_rate": 1e-3,
    "lr_schedule": "constant",  # constant | plateau | cosine
    "batch_size": 256,
    "max_epochs": 10,
    "early_stopping_patience": 5,
    "shuffle": False,  # official tf.data pipeline does not shuffle windows
}


def config_hash(cfg: dict) -> str:
    # The protocol version is part of the identity, so runs from different protocols never mix.
    payload = {**cfg, "_protocol": PROTOCOL_VERSION}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def describe(cfg: dict) -> str:
    diff = {k: v for k, v in cfg.items() if BASE_CONFIG.get(k) != v}
    return ", ".join(f"{k}={v}" for k, v in diff.items()) or "official baseline (leak-free protocol)"


# --------------------------------------------------------------------------- data
@lru_cache(maxsize=1)
def _raw() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "jena_climate" / "jena_climate_2009_2016.csv")


def prepare(cfg: dict) -> dict:
    """Return normalized feature matrix, temperature stats, and split boundaries."""
    df = _raw().copy()
    for col in ("wv (m/s)", "max. wv (m/s)"):
        if cfg["clean_wv"]:
            df[col] = df[col].mask(df[col] < -900).interpolate(limit_direction="both")
    cols = OFFICIAL_FEATURES if cfg["features"] == "official7" else [c for c in df.columns if c != "Date Time"]
    values = df[cols].to_numpy(np.float64)
    if cfg["time_features"]:
        ts = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S").map(pd.Timestamp.timestamp).to_numpy()
        day, year = 24 * 3600, 365.2425 * 24 * 3600
        tf = np.stack([np.sin(2 * np.pi * ts / day), np.cos(2 * np.pi * ts / day),
                       np.sin(2 * np.pi * ts / year), np.cos(2 * np.pi * ts / year)], axis=1)
        values = np.concatenate([values, tf], axis=1)
        cols = cols + ["day_sin", "day_cos", "year_sin", "year_cos"]

    n = len(values)
    tr_end, va_end = int(SPLITS[0] * n), int(SPLITS[1] * n)
    mean, std = values[:tr_end].mean(0), values[:tr_end].std(0)
    std[std == 0] = 1.0
    norm = ((values - mean) / std).astype(np.float32)
    t_idx = cols.index(TEMP)
    # irregular_cum[i] = number of non-10-minute steps among the transitions into rows 1..i
    minutes = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S").to_numpy().astype("datetime64[m]").astype(np.int64)
    irregular_cum = np.concatenate([[0], np.cumsum(np.diff(minutes) != 10)])
    return {
        "x": norm,
        "t": norm[:, t_idx].copy(),
        "t_mean": float(mean[t_idx]),
        "t_std": float(std[t_idx]),
        "bounds": {"train": (0, tr_end), "val": (tr_end, va_end), "test": (va_end, n)},
        "n_features": norm.shape[1],
        "columns": cols,
        "irregular_cum": irregular_cum,
    }


def window_starts(data: dict, split: str, cfg: dict) -> np.ndarray:
    """Window start rows for one split: inside the split and on a regular 10-minute grid."""
    a, b = data["bounds"][split]
    s = np.arange(a, b - (cfg["past"] + cfg["future"]))  # label index < b
    c = data["irregular_cum"]
    return s[c[label_index(s, cfg)] == c[s]]  # no irregular step anywhere from s to the label


class WindowDataset(keras.utils.PyDataset):
    """On-the-fly windows: x[s + k*step] for k < past/step, y from the label row."""

    def __init__(self, data: dict, starts: np.ndarray, cfg: dict, shuffle: bool, seed: int = 0):
        super().__init__()
        self.x, self.t, self.starts, self.cfg = data["x"], data["t"], starts, cfg
        self.offsets = np.arange(0, cfg["past"], cfg["step"])
        self.bs, self.shuffle = cfg["batch_size"], shuffle
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(starts)) if shuffle else np.arange(len(starts))

    def __len__(self):
        return math.ceil(len(self.starts) / self.bs)

    def __getitem__(self, i):
        s = self.starts[self.order[i * self.bs:(i + 1) * self.bs]]
        x = self.x[s[:, None] + self.offsets]
        return x, target(self.t, s, self.cfg)[:, None]

    def on_epoch_end(self):
        if self.shuffle:
            self.order = self.rng.permutation(len(self.starts))


def label_index(s: np.ndarray, cfg: dict) -> np.ndarray:
    return s + cfg["past"] + cfg["future"]


def last_obs_index(s: np.ndarray, cfg: dict) -> np.ndarray:
    return s + cfg["past"] - cfg["step"]


def target(t: np.ndarray, s: np.ndarray, cfg: dict) -> np.ndarray:
    y = t[label_index(s, cfg)]
    if cfg["target"] == "delta":
        y = y - t[last_obs_index(s, cfg)]
    return y.astype(np.float32)


# --------------------------------------------------------------------------- model
def build_model(cfg: dict, n_features: int) -> keras.Model:
    inputs = keras.Input(shape=(cfg["past"] // cfg["step"], n_features))
    x = inputs
    cell = layers.LSTM if cfg["cell"] == "lstm" else layers.GRU
    for i in range(cfg["num_layers"]):
        rnn = cell(cfg["units"], return_sequences=i < cfg["num_layers"] - 1)
        x = layers.Bidirectional(rnn)(x) if cfg["bidirectional"] else rnn(x)
        if cfg["dropout"]:
            x = layers.Dropout(cfg["dropout"])(x)
    for u in cfg["dense_units"]:
        x = layers.Dense(u, activation="relu")(x)
    outputs = layers.Dense(1)(x)
    return keras.Model(inputs, outputs)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, t_std: float) -> dict:
    e = (y_pred - y_true) * t_std
    return {"mae_degC": float(np.mean(np.abs(e))), "rmse_degC": float(np.sqrt(np.mean(e**2)))}


def predict_abs(model, data: dict, starts: np.ndarray, cfg: dict) -> np.ndarray:
    ds = WindowDataset(data, starts, {**cfg, "batch_size": 4096}, shuffle=False)
    pred = np.concatenate([model.predict_on_batch(ds[i][0]).reshape(-1) for i in range(len(ds))])
    if cfg["target"] == "delta":
        pred = pred + data["t"][last_obs_index(starts, cfg)]
    return pred


# --------------------------------------------------------------------------- run
def run_path(cfg: dict, seed: int):
    return RUNS_DIR / f"{config_hash(cfg)}_s{seed}.json"


def run(cfg: dict, seed: int = 42, tag: str = "", verbose: int = 2) -> dict:
    full = {**BASE_CONFIG, **cfg}
    unknown = set(cfg) - set(BASE_CONFIG)
    if unknown:
        raise KeyError(f"unknown config keys: {unknown}")
    path = run_path(full, seed)
    if path.exists():
        return json.loads(path.read_text())

    wait_for_resources()  # shared machine: never start training into memory pressure
    set_seed(seed)
    data = prepare(full)
    starts = {k: window_starts(data, k, full) for k in data["bounds"]}
    model = build_model(full, data["n_features"])

    steps = math.ceil(len(starts["train"]) / full["batch_size"])
    lr = full["learning_rate"]
    if full["lr_schedule"] == "cosine":
        lr = keras.optimizers.schedules.CosineDecay(lr, decay_steps=steps * full["max_epochs"])
    loss = {"mse": "mse", "mae": "mae", "huber": keras.losses.Huber(delta=1.0)}[full["loss"]]
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss=loss, metrics=["mae"])

    callbacks = [keras.callbacks.EarlyStopping(patience=full["early_stopping_patience"], restore_best_weights=True)]
    callbacks.append(ResourceGuard())  # yield to other jobs under memory pressure
    if full["lr_schedule"] == "plateau":
        callbacks.append(keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-5))

    t0 = time.perf_counter()
    history = model.fit(
        WindowDataset(data, starts["train"], full, shuffle=full["shuffle"], seed=seed),
        validation_data=WindowDataset(data, starts["val"], full, shuffle=False),
        epochs=full["max_epochs"],
        callbacks=callbacks,
        verbose=verbose,
        shuffle=False,  # WindowDataset shuffles windows itself when cfg["shuffle"]; otherwise keep the official order
    )
    train_time = time.perf_counter() - t0
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best = int(np.argmin(hist["val_loss"]))

    out = {}
    for split in ("val", "test"):
        s = starts[split]
        y = data["t"][label_index(s, full)]
        pred = predict_abs(model, data, s, full)
        out[split] = regression_metrics(y, pred, data["t_std"])
        out[split]["n_windows"] = int(len(s))
        if split == "test":
            # deterministic sub-sample of per-window errors for paired tests (every 60th window)
            out[split]["abs_err_sample"] = (np.abs(pred - y) * data["t_std"])[::60].round(4).tolist()
            # first 14 days of the test period, hourly: for forecast-vs-truth plots
            k = slice(0, 14 * 24 * 6, 6)
            denorm = lambda v: (v[k] * data["t_std"] + data["t_mean"]).round(3).tolist()  # noqa: E731
            out[split]["trace"] = {"label_row0": int(label_index(s[:1], full)[0]),
                                   "y_degC": denorm(y), "pred_degC": denorm(pred)}

    record = {
        "hash": config_hash(full),
        "protocol": PROTOCOL_VERSION,
        "seed": seed,
        "tag": tag,
        "label": describe(full),
        "config": full,
        "environment": get_environment_info(),
        "params": int(model.count_params()),
        "train": {
            "epochs_run": len(hist["loss"]),
            "best_epoch": best + 1,
            "train_time_sec": train_time,
            "sec_per_epoch": train_time / len(hist["loss"]),
        },
        "val": out["val"],
        "test": out["test"],  # reporting only
        "history": hist,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    print(
        f"[run] {record['hash']} s{seed} {tag} | {record['label']} | params={record['params']:,} "
        f"ep={len(hist['loss'])} {train_time:.0f}s | val_mae={out['val']['mae_degC']:.3f}",
        flush=True,
    )
    return record


def fit_ridge(data: dict, cfg: dict):
    """The ridge reference: Ridge(alpha=1) on the flattened windows, every 6th training window."""
    from sklearn.linear_model import Ridge

    tr = window_starts(data, "train", cfg)[::6]
    xtr, ytr = WindowDataset(data, tr, {**cfg, "batch_size": len(tr)}, shuffle=False)[0]
    return Ridge(alpha=1.0).fit(xtr.reshape(len(xtr), -1), ytr.ravel())


def naive_baselines() -> dict:
    """Persistence, 24h-diurnal, and ridge regression on the same windows/splits."""
    # All 18 wv=-9999 sentinel rows (343578-343595) fall in the VALIDATION segment: train
    # statistics are clean, but uncleaned val windows carry z-scores of ~-10^4, which a
    # linear model passes straight through (val RMSE 33 degC). Baselines use cleaned data.
    cfg = {**BASE_CONFIG, "clean_wv": True}
    data = prepare(cfg)
    out = {}
    starts = {k: window_starts(data, k, cfg) for k in data["bounds"]}
    ridge = fit_ridge(data, cfg)
    for split in ("val", "test"):
        s = starts[split]
        y = data["t"][label_index(s, cfg)]
        xs, _ = WindowDataset(data, s, {**cfg, "batch_size": len(s)}, shuffle=False)[0]
        out[split] = {
            "persistence_13h": regression_metrics(y, data["t"][last_obs_index(s, cfg)], data["t_std"]),
            "diurnal_24h": regression_metrics(y, data["t"][label_index(s, cfg) - 144], data["t_std"]),
            "ridge_linear": regression_metrics(y, ridge.predict(xs.reshape(len(xs), -1)), data["t_std"]),
        }
    return out
