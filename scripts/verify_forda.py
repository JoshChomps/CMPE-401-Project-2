"""Independent verification of the FordA results (no reuse of the training/eval code).

Deliberately re-implements every check with different code paths from src/:
  1. data integrity: re-parse raw TSVs with pandas (src uses np.loadtxt), hash files,
     compare class counts with the UCR archive, rebuild the split and check disjointness;
  2. metrics: recompute every milestone's test accuracy / mean / sd / 5-seed vote /
     McNemar (exact binomial via math.comb, not scipy) from the raw stored predictions;
  3. README cross-check: parse the Task 2 results table and compare every number;
  4. leakage beyond exact duplicates: max normalized circular cross-correlation over all
     lags between every test series and every train series (catches shifted overlaps);
  5. control sanity: label-shuffle accuracy inside the 99% binomial band around 0.5.

    .venv/Scripts/python.exe scripts/verify_forda.py
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ford_a"
RUNS = ROOT / "results" / "search" / "runs"
OUT = ROOT / "results" / "verification" / "forda_checks.json"
UCR_COUNTS = {"train": {-1: 1846, 1: 1755}, "test": {-1: 681, 1: 639}}
TOL = 0.0006  # README values are rounded to 3 decimals

checks: list[dict] = []


def check(name: str, ok: bool, detail) -> None:
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def load(split: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(DATA / f"FordA_{split.upper()}.tsv", sep="\t", header=None)
    return df.iloc[:, 1:].to_numpy(np.float64), df.iloc[:, 0].to_numpy().astype(int)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


# ---------------------------------------------------------------- 1. data integrity
x_tr, y_tr = load("train")
x_te, y_te = load("test")
for split, y, n in (("train", y_tr, 3601), ("test", y_te, 1320)):
    counts = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    check(f"{split} size and class counts match UCR", len(y) == n and counts == UCR_COUNTS[split], counts)
check("series length 500, no NaN", x_tr.shape[1] == 500 and x_te.shape[1] == 500
      and not np.isnan(x_tr).any() and not np.isnan(x_te).any(), [x_tr.shape, x_te.shape])
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(DATA.glob("*.tsv"))}
check("data file hashes recorded", True, hashes)

perm = np.random.default_rng(42).permutation(len(x_tr))
tr_idx, va_idx = perm[:2880], perm[2880:]
check("train/val split is a partition of TRAIN", len(set(tr_idx) & set(va_idx)) == 0
      and len(tr_idx) + len(va_idx) == 3601, {"train": len(tr_idx), "val": len(va_idx)})

# ---------------------------------------------------------------- 4. shifted-overlap leakage
# Normalized circular cross-correlation via FFT, max over all 500 lags, chunked for RAM.
def znorm(a):
    a = a - a.mean(1, keepdims=True)
    return a / np.linalg.norm(a, axis=1, keepdims=True)

ftr = np.fft.rfft(znorm(x_tr).astype(np.float32), axis=1)


def best_match(q: np.ndarray):
    """For each query series: max |circular xcorr| over all train series and lags."""
    fq = np.fft.rfft(znorm(q).astype(np.float32), axis=1)
    val = np.empty(len(q), np.float32)
    arg = np.empty((len(q), 2), np.int64)
    for i in range(0, len(q), 8):
        cc = np.abs(np.fft.irfft(fq[i:i + 8, None, :] * np.conj(ftr[None]), n=500, axis=2))
        flat = cc.reshape(len(cc), -1).argmax(1)
        val[i:i + 8] = cc.reshape(len(cc), -1)[np.arange(len(cc)), flat]
        arg[i:i + 8] = np.stack(np.unravel_index(flat, cc.shape[1:]), 1)
    return val, arg


real, real_arg = best_match(x_te)
# Null: phase-randomized surrogates keep each test series' power spectrum (so narrowband
# engine harmonics still correlate at some lag) but cannot be copies of any train series.
rng = np.random.default_rng(0)
spec = np.fft.rfft(x_te, axis=1)
phase = np.exp(1j * rng.uniform(0, 2 * np.pi, spec.shape))
phase[:, 0] = 1
phase[:, -1] = rng.choice([-1.0, 1.0], size=len(spec))
surr = np.fft.irfft(np.abs(spec) * phase, n=500, axis=1)
null, _ = best_match(surr)
# Copy test on the strongest real matches: Pearson correlation over the OVERLAPPING
# (non-wrapped) segment at the best lag. A shifted copy would give ~1.0 there.
top = np.argsort(-real)[:25]
overlap = []
for t in top:
    j, lag = real_arg[t]
    for a_, b_ in ((x_te[t], x_tr[j]),):
        segs = [(a_[lag:], b_[:500 - lag]), (a_[:500 - lag], b_[lag:]),
                (a_[500 - lag:], b_[:lag]) if lag else (a_, b_), (a_[:lag], b_[500 - lag:]) if lag else (a_, b_)]
        overlap.append(max(abs(np.corrcoef(u, v)[0, 1]) for u, v in segs if len(u) > 50))
summary = {
    "real_max": round(float(real.max()), 3), "real_p99": round(float(np.quantile(real, 0.99)), 3),
    "real_median": round(float(np.median(real)), 3),
    "surrogate_max": round(float(null.max()), 3), "surrogate_p99": round(float(np.quantile(null, 0.99)), 3),
    "surrogate_median": round(float(np.median(null)), 3),
    "top25_overlap_corr_max": round(float(max(overlap)), 3),
}
check("no shifted-copy leakage: real best matches look like spectral-matched surrogates, "
      "and no top pair is a copy on its overlap (corr < 0.99)",
      max(overlap) < 0.99 and summary["real_p99"] <= summary["surrogate_p99"] + 0.03, summary)
del ftr

# ---------------------------------------------------------------- 2. metrics from raw preds
y01 = (y_te == 1).astype(int)  # official mapping: -1 -> 0, 1 -> 1
state = json.loads((ROOT / "results" / "search" / "state.json").read_text())
milestones = [("baseline", state["stages"][0]["incumbent_before"])]
k = 0
for st in state["stages"]:
    if st["changed"]:
        k += 1
        milestones.append((f"M{k}", st["winner"]))

recomputed, prev = {}, None
prev_accs, prev_vote = None, None
for name, h in milestones:
    accs, preds = [], []
    for s in (42, 43, 44, 45, 46):
        r = json.loads((RUNS / f"{h}_s{s}.json").read_text())
        p = np.asarray(r["test"]["pred"])
        acc = float((p == y01).mean())
        if abs(acc - r["test"]["acc"]) > 1e-9:
            check(f"{name} s{s} stored accuracy matches recomputation", False, [acc, r["test"]["acc"]])
        accs.append(acc)
        preds.append(p)
    vote_arr = (np.mean(preds, 0) > 0.5).astype(int)
    vote = float((vote_arr == y01).mean())
    p42 = preds[0]
    mc = None
    mc_vote = None
    pt_mean = None
    pt_se = None
    if prev is not None:
        b = int(((prev == y01) & (p42 != y01)).sum())
        c = int(((prev != y01) & (p42 == y01)).sum())
        mc = mcnemar_exact(b, c)
        bv = int(((prev_vote == y01) & (vote_arr != y01)).sum())
        cv = int(((prev_vote != y01) & (vote_arr == y01)).sum())
        mc_vote = mcnemar_exact(bv, cv)
        diffs = np.asarray(accs) - np.asarray(prev_accs)
        pt_mean = float(diffs.mean())
        pt_se = float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
    recomputed[name] = {"mean": float(np.mean(accs)), "sd": float(np.std(accs, ddof=1)), "vote": vote,
                        "mcnemar": mc, "mcnemar_vote": mc_vote, "paired_t_mean": pt_mean, "paired_t_se": pt_se,
                        "params": r["params"], "val_mean": float(np.mean(
                            [json.loads((RUNS / f"{h}_s{s}.json").read_text())["val"]["acc"] for s in (42, 43, 44, 45, 46)]))}
    prev = p42
    prev_accs = accs
    prev_vote = vote_arr
check("all 45 stored test accuracies reproduce from raw predictions",
      not any(c["check"].endswith("matches recomputation") and not c["pass"] for c in checks), "45 runs")

final = json.loads((ROOT / "results" / "search" / "final.json").read_text())["milestones"]
for row in final:
    rc = recomputed[row["name"]]
    ok = abs(rc["mean"] - row["test_acc_mean"]) < 1e-9 and abs(rc["vote"] - row["ensemble5_test_acc"]) < 1e-9
    mc_ok = row["mcnemar_vs_prev_seed42"] is None or abs(rc["mcnemar"] - row["mcnemar_vs_prev_seed42"]["p_value"]) < 1e-6 * max(1, rc["mcnemar"])
    mv = row.get("mcnemar_vs_prev_vote")
    mv_ok = (mv is None and rc["mcnemar_vote"] is None) or (
        mv is not None and rc["mcnemar_vote"] is not None
        and abs(rc["mcnemar_vote"] - mv["p_value"]) < 1e-6 * max(1, rc["mcnemar_vote"])
    )
    pt = row.get("paired_t_vs_prev")
    pt_ok = (pt is None and rc["paired_t_mean"] is None) or (
        pt is not None and rc["paired_t_mean"] is not None
        and abs(rc["paired_t_mean"] - pt["mean"]) < 1e-9
        and abs(rc["paired_t_se"] - pt["se"]) < 1e-9
    )
    check(f"{row['name']} final.json mean/vote/McNemar/paired-t reproduce", ok and mc_ok and mv_ok and pt_ok,
          {"mean": round(rc["mean"], 4), "sd": round(rc["sd"], 4), "vote": round(rc["vote"], 4),
           "mcnemar_p": None if rc["mcnemar"] is None else float(f"{rc['mcnemar']:.2g}")})

# ---------------------------------------------------------------- 3. README cross-check
readme = (ROOT / "README.md").read_text(encoding="utf-8")
table = readme.split("### Results (5 seeds per milestone")[1].split("\n\n")[1]
bad = []
for line in table.splitlines()[2:]:
    cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]  # skip escaped \|
    name = cells[0].lower() if cells[0].lower() == "baseline" else cells[0]
    rc = recomputed[name]
    params = int(cells[3].replace(",", ""))
    val = float(cells[4])
    m = re.match(r"\**([\d.]+) ± ([\d.]+)", cells[5])
    mean, sd = float(m.group(1)), float(m.group(2))
    if params != rc["params"] or abs(val - rc["val_mean"]) > TOL or abs(mean - rc["mean"]) > TOL or abs(sd - rc["sd"]) > TOL:
        bad.append({name: {"readme": [params, val, mean, sd],
                           "recomputed": [rc["params"], round(rc["val_mean"], 4), round(rc["mean"], 4), round(rc["sd"], 4)]}})
check("README Task 2 table matches recomputed values", not bad, bad or "all rows match")
headline = re.search(r"test accuracy `([\d.]+) ± ([\d.]+)`", readme)
fin = recomputed[milestones[-1][0]]
check("README headline matches final milestone",
      headline and abs(float(headline.group(1)) - fin["mean"]) < TOL and abs(float(headline.group(2)) - fin["sd"]) < TOL,
      headline.groups() if headline else None)

# ---------------------------------------------------------------- 5. controls
ctrl = json.loads((ROOT / "results" / "search" / "controls.json").read_text())
band = 2.576 * math.sqrt(0.25 / 1320)
sh = ctrl["model"]["label_shuffle"]["test_acc"]
check("label-shuffle test accuracy within 99% chance band", abs(sh - 0.5) < band,
      {"test_acc": round(sh, 4), "band": [round(0.5 - band, 4), round(0.5 + band, 4)]})

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"checks": checks, "recomputed": recomputed}, indent=2), encoding="utf-8")
n_fail = sum(not c["pass"] for c in checks)
print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed -> {OUT.relative_to(ROOT)}")
sys.exit(1 if n_fail else 0)
