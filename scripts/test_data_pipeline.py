"""Targeted tests of the data/training pipeline against independent re-implementations.

Each test targets a way the pipeline could be silently wrong; it prints PASS/FAIL and a
detail. Run: .venv/Scripts/python.exe scripts/test_data_pipeline.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


# ============================================================ FordA
from src.classification.baseline import load_forda  # noqa: E402
from src.classification.engine import BASE_CONFIG, STFTTokens, TimeSeriesAugment, build_model  # noqa: E402

raw_tr = pd.read_csv(ROOT / "data/ford_a/FordA_TRAIN.tsv", sep="\t", header=None).to_numpy()
raw_te = pd.read_csv(ROOT / "data/ford_a/FordA_TEST.tsv", sep="\t", header=None).to_numpy()
for seed in (42, 46):
    xtr, ytr, xte, yte, n = load_forda(seed=seed)
    perm = np.random.default_rng(seed).permutation(len(raw_tr))
    same_x = np.allclose(xtr[..., 0], raw_tr[perm, 1:], atol=1e-6)
    same_y = np.array_equal(ytr, (raw_tr[perm, 0] == 1).astype(int))
    check(f"FordA seed {seed}: permuted TRAIN rows keep their own labels", same_x and same_y, f"x {same_x}, y {same_y}")
check("FordA TEST is unpermuted and labels map -1->0, 1->1",
      np.allclose(xte[..., 0], raw_te[:, 1:], atol=1e-6) and np.array_equal(yte, (raw_te[:, 0] == 1).astype(int)), "")
check("FordA: 2 classes, float32 input of shape (500, 1)", n == 2 and xtr.dtype == np.float32 and xtr.shape[1:] == (500, 1), str(xtr.shape))

# No duplicate series inside TRAIN (would leak between our train and validation splits)
xr = raw_tr[:, 1:]
sq = (xr ** 2).sum(1)
d2 = sq[:, None] + sq[None, :] - 2 * xr @ xr.T
np.fill_diagonal(d2, np.inf)
nn = np.sqrt(np.maximum(d2.min(1), 0))
check("FordA: no exact or near-duplicate series inside TRAIN (train/val leakage)", nn.min() > 1.0,
      f"closest pair distance {nn.min():.2f} (median pairwise ~31.6)")
del d2

# STFT tokens == manual Hann-windowed rFFT of frames [16 i, 16 i + 32)
x = np.random.default_rng(0).normal(size=(2, 500, 1)).astype("float32")
tok = keras.ops.convert_to_numpy(STFTTokens(32, 16)(x))
win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(32) / 32)  # periodic Hann
manual = np.stack([[np.log(np.abs(np.fft.rfft(x[b, 16 * i:16 * i + 32, 0] * win)) + 1e-3) for i in range(30)] for b in range(2)])
check("STFT tokens equal manual log|rFFT| of Hann-windowed frames at stride 16", tok.shape == (2, 30, 17) and np.allclose(tok, manual, atol=1e-4),
      f"shape {tok.shape}, max abs diff {np.abs(tok - manual).max():.2e}")
conv = keras.layers.Conv1D(4, 32, strides=16)
check("waveform patch tokens align with STFT frames (30 each)", conv(x).shape[1] == tok.shape[1], f"{conv(x).shape[1]} vs {tok.shape[1]}")

# Augmentation: training-only, per-sample circular shift, label-free
aug = TimeSeriesAugment(shift=True, seed=1)
xa = keras.ops.convert_to_numpy(aug(keras.ops.convert_to_tensor(x), training=True))
rolled = all(any(np.allclose(xa[b, :, 0], np.roll(x[b, :, 0], k)) for k in range(500)) for b in range(2))
check("time shift = exact circular roll per sample; identity at inference",
      rolled and np.allclose(keras.ops.convert_to_numpy(aug(keras.ops.convert_to_tensor(x), training=False)), x), "")

# Final model: deterministic at inference (no dropout / augmentation leaking into eval)
from src.classification.search import load_state  # noqa: E402

m = build_model({**BASE_CONFIG, **load_state()["incumbent"]})
p1, p2 = m.predict(x, verbose=0), m.predict(x, verbose=0)
check("final model inference is deterministic (dropout/augmentation off)", np.allclose(p1, p2), "")
check("final model outputs valid probabilities", np.allclose(p1.sum(1), 1, atol=1e-5) and (p1 >= 0).all(), "")

# ============================================================ Jena
from src.forecasting.engine import BASE_CONFIG as JB, OFFICIAL_FEATURES, WindowDataset, _raw, label_index, last_obs_index, prepare, target, window_starts  # noqa: E402

df = _raw()
ts = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
gaps = ts.diff().dropna().dt.total_seconds()
irregular = int((gaps != 600).sum())
# The CSV has 7 irregular timestamp steps (5 gaps up to 74 h, 2 backward jumps). Protocol v2 must
# drop every window that spans one; verify independently from the raw timestamps.
t_np = ts.to_numpy()
cfg0 = dict(JB)
d0 = prepare(cfg0)
bad_steps = np.where(np.diff(t_np).astype("timedelta64[m]").astype(int) != 10)[0]  # transition k -> k+1
spans, kept = {}, {}
for split, (a_, b_) in d0["bounds"].items():
    s_ = window_starts(d0, split, cfg0)
    lab = label_index(s_, cfg0)
    crosses = np.zeros(len(s_), bool)
    for k in bad_steps:  # window rows s..lab include transition k->k+1 iff s <= k < lab
        crosses |= (s_ <= k) & (k < lab)
    spans[split] = int(crosses.sum())
    kept[split] = (len(s_), int(b_ - a_ - 792))
check("Jena v2: no window spans a timestamp irregularity (7 irregular steps in the CSV)",
      len(bad_steps) == 7 and sum(spans.values()) == 0 and all((t_np[label_index(window_starts(d0, k, cfg0), cfg0)] - t_np[window_starts(d0, k, cfg0)])
                                                                 .astype("timedelta64[m]").astype(int).tolist() == [7920] * len(window_starts(d0, k, cfg0)) for k in d0["bounds"]),
      f"irregular steps {len(bad_steps)}; windows spanning one {spans}; kept/possible {kept}")

cfg = dict(JB)
d = prepare(cfg)
n = len(df)
tr_end = int(0.70 * n)
raw = df[OFFICIAL_FEATURES].to_numpy(np.float64)
mu, sd = raw[:tr_end].mean(0), raw[:tr_end].std(0)
check("Jena normalization uses TRAIN-period statistics only",
      np.allclose(d["x"], ((raw - mu) / sd).astype(np.float32), atol=1e-4) and abs(d["x"][:tr_end].mean()) < 1e-3, "")
ok = True
for split, (a, b) in d["bounds"].items():
    s = window_starts(d, split, cfg)
    ok &= s.min() >= a and label_index(s, cfg).max() < b
check("Jena windows and labels never cross a split boundary", ok, str(d["bounds"]))

s = window_starts(d, "val", cfg)[:7]
xb, yb = WindowDataset(d, s, {**cfg, "batch_size": 7}, shuffle=False)[0]
manual_x = np.stack([d["x"][k:k + 720:6] for k in s])
manual_y = d["x"][s + 792, OFFICIAL_FEATURES.index("T (degC)")]
check("Jena window = rows s, s+6, ..., s+714; label = T at row s+792 (official offsets)",
      np.allclose(xb, manual_x) and np.allclose(yb[:, 0], manual_y), f"x {xb.shape}")
horizon_h = (label_index(s[:1], cfg) - last_obs_index(s[:1], cfg))[0] * 10 / 60
check("forecast horizon from the last observed input", horizon_h == 13.0, f"{horizon_h} h")
dcfg = {**cfg, "target": "delta"}
check("delta target + last observation reconstructs the absolute target",
      np.allclose(target(d["t"], s, dcfg) + d["t"][last_obs_index(s, dcfg)], target(d["t"], s, cfg), atol=1e-6), "")

c2 = prepare({**cfg, "clean_wv": True, "time_features": True})
wv = c2["x"][:, c2["columns"].index("wv (m/s)")] * 1  # normalized
check("sentinel cleaning removes the -9999 outliers", np.abs(wv).max() < 20, f"max |z| {np.abs(wv).max():.1f}")
midnight = np.where((ts.dt.hour == 0) & (ts.dt.minute == 0))[0][:3]
dc = c2["x"][midnight, c2["columns"].index("day_cos")]
check("time-of-day features: cos phase identical at every midnight", np.allclose(dc, dc[0], atol=1e-3), f"{dc.round(4)}")

# Protocol v3: Keras' fit(shuffle=True) default had silently reshuffled our PyDataset batches; the
# official tf.data pipeline trains in chronological order. Guard both halves of the fix.
import ast  # noqa: E402
import inspect  # noqa: E402

from src.forecasting import engine as jena_engine  # noqa: E402

s = window_starts(d, "train", cfg)[:12]
ordered = WindowDataset(d, s, {**cfg, "batch_size": 3}, shuffle=False, seed=42)
shuffled = WindowDataset(d, s, {**cfg, "batch_size": 3}, shuffle=True, seed=42)
ordered.on_epoch_end()
shuffled.on_epoch_end()
fit_kw = {k.arg: k.value for node in ast.walk(ast.parse(inspect.getsource(jena_engine.run)))
          if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "fit" for k in node.keywords}
check("Jena v3: windows stay in order without `shuffle` and are permuted with it; fit(shuffle=False)",
      np.array_equal(ordered.order, np.arange(len(s))) and not np.array_equal(shuffled.order, np.arange(len(s)))
      and isinstance(fit_kw.get("shuffle"), ast.Constant) and fit_kw["shuffle"].value is False
      and JB["shuffle"] is False and jena_engine.PROTOCOL_VERSION == 3,
      f"shuffled order {shuffled.order.tolist()}; fit(shuffle={ast.unparse(fit_kw['shuffle']) if 'shuffle' in fit_kw else 'missing'})")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
