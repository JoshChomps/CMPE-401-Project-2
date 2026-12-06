"""Legitimacy controls for the FordA benchmark (red-team checks).

Data-only (CPU, run any time):
  * leakage: exact / near-duplicate series between TRAIN and TEST;
  * split check: class balance of the train/val/test partitions;
  * classical references on the identical split: 1-NN Euclidean (the UCR
    reference classifier) and logistic regression on log-magnitude FFT features.

Model controls (GPU, need a config; run with --model after the search):
  * label-shuffle: train the final config on permuted training labels -> must
    land near 50% if there is no leakage or evaluation bug;
  * determinism: re-train the same (config, seed) to measure GPU run-to-run noise.

    python -m src.classification.controls            # data-only controls
    python -m src.classification.controls --model    # + model controls on the incumbent
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse
import json
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.classification.baseline import load_forda
from src.common.utils import RESULTS_DIR

OUT = RESULTS_DIR / "search" / "controls.json"


def _split(seed: int = 42):
    x_train, y_train, x_test, y_test, _ = load_forda(seed=seed)
    k = int(math.floor(len(x_train) * 0.8))
    sq = lambda a: a[..., 0]  # noqa: E731
    return sq(x_train[:k]), y_train[:k], sq(x_train[k:]), y_train[k:], sq(x_test), y_test


def data_controls() -> dict:
    x_tr, y_tr, x_val, y_val, x_te, y_te = _split()
    x_all_train = np.concatenate([x_tr, x_val])

    # Leakage: nearest TRAIN neighbour of every TEST series.
    d2 = (
        (x_te**2).sum(1)[:, None] + (x_all_train**2).sum(1)[None, :] - 2 * x_te @ x_all_train.T
    )
    nn = np.sqrt(np.maximum(d2.min(1), 0))
    typical = float(np.median(np.sqrt(np.maximum(d2, 0))))
    leakage = {
        "exact_duplicates": int(np.sum(nn < 1e-6)),
        "near_duplicates_lt_1pct_of_median_distance": int(np.sum(nn < 0.01 * typical)),
        "min_nn_distance": float(nn.min()),
        "median_pairwise_distance": typical,
    }

    balance = {
        name: {"n": int(len(y)), "frac_class1": float(np.mean(y))}
        for name, y in (("train", y_tr), ("val", y_val), ("test", y_te))
    }
    per_series_mean = float(np.abs(x_all_train.mean(1)).max())
    per_series_std = [float(x_all_train.std(1).min()), float(x_all_train.std(1).max())]

    knn = KNeighborsClassifier(n_neighbors=1).fit(x_tr, y_tr)
    nn_ed = {
        "val_acc": float(accuracy_score(y_val, knn.predict(x_val))),
        "test_acc": float(accuracy_score(y_te, knn.predict(x_te))),
    }

    feat = lambda x: np.log(np.abs(np.fft.rfft(x, axis=1)) + 1e-6)  # noqa: E731
    scaler = StandardScaler().fit(feat(x_tr))
    f_tr, f_val, f_te = (scaler.transform(feat(a)) for a in (x_tr, x_val, x_te))
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):  # C chosen on validation only
        clf = LogisticRegression(C=c, max_iter=5000).fit(f_tr, y_tr)
        v = accuracy_score(y_val, clf.predict(f_val))
        if best is None or v > best[0]:
            best = (v, c, clf)
    fft_lr = {
        "C": best[1],
        "val_acc": float(best[0]),
        "test_acc": float(accuracy_score(y_te, best[2].predict(f_te))),
    }

    # Permutation invariance check: a value-histogram classifier (what a model with
    # pointwise tokens + no positions + mean pooling can at most represent).
    bins = np.linspace(-4, 4, 41)
    hist = lambda x: np.stack([np.histogram(r, bins=bins)[0] for r in x]) / x.shape[1]  # noqa: E731
    hclf = LogisticRegression(max_iter=5000).fit(hist(x_tr), y_tr)
    value_hist = {
        "val_acc": float(accuracy_score(y_val, hclf.predict(hist(x_val)))),
        "test_acc": float(accuracy_score(y_te, hclf.predict(hist(x_te)))),
    }

    return {
        "leakage": leakage,
        "class_balance": balance,
        "per_series_normalization": {"max_abs_mean": per_series_mean, "std_range": per_series_std},
        "one_nn_euclidean": nn_ed,
        "fft_logreg": fft_lr,
        "value_histogram_logreg": value_hist,
    }


def model_controls() -> dict:
    from src.classification.engine import RUNS_DIR, config_hash, run
    from src.classification.search import load_state

    cfg = load_state()["incumbent"]
    shuffled = run({**cfg, "shuffle_labels": True}, seed=42, tag="control_shuffle")
    ref = run(cfg, seed=42, tag="control_ref")
    # Determinism: retrain the identical (config, seed) under a temporary file name.
    path = RUNS_DIR / f"{config_hash(cfg)}_s42.json"
    backup = path.read_text()
    path.unlink()
    try:
        repeat = run(cfg, seed=42, tag="control_repeat")
    finally:
        if path.exists():
            rep_path = RUNS_DIR / f"{config_hash(cfg)}_s42_repeat.json"
            rep_path.write_text(path.read_text())
        path.write_text(backup)
    agree = float(np.mean(np.array(ref["test"]["pred"]) == np.array(repeat["test"]["pred"])))
    return {
        "config_hash": config_hash(cfg),
        "label_shuffle": {"val_acc": shuffled["val"]["acc"], "test_acc": shuffled["test"]["acc"]},
        "determinism": {
            "val_acc_run1": ref["val"]["acc"],
            "val_acc_run2": repeat["val"]["acc"],
            "test_acc_run1": ref["test"]["acc"],
            "test_acc_run2": repeat["test"]["acc"],
            "test_prediction_agreement": agree,
        },
    }


def page_version_controls() -> dict:
    """Why does keras.io report ~85%? Test the pre-2024 channels_first pooling.

    channels_first pooling on a (500, 1) tensor averages the size-1 channel axis, so
    the MLP head sees the whole sequence. If removing the encoder entirely gives the
    same accuracy, the reported number reflects the MLP head, not attention.
    """
    from src.classification.engine import run

    out = {}
    for name, cfg in {
        "page_version": {"pooling": "channels_first"},
        "page_version_no_encoder": {"pooling": "channels_first", "num_transformer_blocks": 0},
    }.items():
        r = run(cfg, seed=42, tag=f"control_{name}")
        out[name] = {"params": r["params"], "val_acc": r["val"]["acc"], "test_acc": r["test"]["acc"],
                     "epochs": r["train"]["epochs_run"]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--page", action="store_true")
    args = parser.parse_args()
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out["data"] = data_controls()
    if args.page:
        out["page_version"] = page_version_controls()
    if args.model:
        out["model"] = model_controls()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
