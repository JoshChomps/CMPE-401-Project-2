"""Save and re-score the trained weights of the final FordA model (M8).

    python -m src.classification.export            # retrain M8 on seeds 42-46, save weights to models/forda_m8/
    python -m src.classification.export --score    # load the saved weights and score them on the FordA test set

Export retrains each seed (the run cache stores predictions, not weights) and checks that the new
run reproduces the cached run behind the reported results. Scoring needs only `models/forda_m8/`
and the FordA data (`scripts/fetch_resources.py`), so it works on a fresh clone.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse
import json
import sys

import numpy as np

from src.classification.baseline import load_forda
from src.classification.engine import BASE_CONFIG, build_model, load_run, run
from src.common.utils import ROOT_DIR

OUT = ROOT_DIR / "models" / "forda_m8"
SEEDS = [42, 43, 44, 45, 46]


def weights_path(seed: int):
    return OUT / f"seed{seed}.weights.h5"


def export() -> None:
    from src.classification.final import milestones
    from src.classification.search import load_state

    name, cfg, _ = milestones(load_state())[-1]
    full = {**BASE_CONFIG, **cfg}
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = {}
    for seed in SEEDS:
        rec = run(full, seed=seed, tag="export", save_weights_to=weights_path(seed))
        cached = load_run(full, seed)
        same = None if cached is None else float(np.mean(np.array(rec["test"]["pred"]) == np.array(cached["test"]["pred"])))
        seeds[seed] = {
            "file": weights_path(seed).name,
            "best_epoch": rec["train"]["best_epoch"],
            "val_acc": rec["val"]["acc"],
            "test_acc": rec["test"]["acc"],
            "reported_test_acc": None if cached is None else cached["test"]["acc"],
            "test_predictions_identical_to_reported_run": same,
        }
        print(f"[export] {name} seed {seed}: test {rec['test']['acc']:.4f} "
              f"(reported {seeds[seed]['reported_test_acc']}), identical predictions {same}", flush=True)
    manifest = {"model": name, "params": rec["params"], "config": full, "environment": rec["environment"], "seeds": seeds}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def score() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    _, _, x_test, y_test, n_classes = load_forda(seed=42)  # the test set does not depend on the seed
    probs, mismatches = [], 0
    for seed, info in manifest["seeds"].items():
        model = build_model(manifest["config"], x_test.shape[1:], n_classes, seed=int(seed))
        model.load_weights(str(OUT / info["file"]))
        p = model.predict(x_test, batch_size=256, verbose=0)
        probs.append(p)
        acc = float(np.mean(p.argmax(1) == y_test))
        ok = abs(acc - info["test_acc"]) < 1e-9
        mismatches += not ok
        print(f"seed {seed}: test accuracy {acc:.4f} (saved run {info['test_acc']:.4f}) {'OK' if ok else 'MISMATCH'}")
    accs = [float(np.mean(p.argmax(1) == y_test)) for p in probs]
    votes = (np.stack([p.argmax(1) for p in probs]).mean(0) > 0.5).astype(int)
    print(f"{manifest['model']} ({manifest['params']:,} params): test accuracy {np.mean(accs):.4f} ± {np.std(accs, ddof=1):.4f} "
          f"over {len(accs)} seeds; 5-seed majority vote {np.mean(votes == y_test):.4f}")
    if mismatches:
        sys.exit(f"{mismatches} seed(s) do not reproduce their saved test accuracy")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--score", action="store_true", help="score the saved weights instead of exporting them")
    args = parser.parse_args()
    score() if args.score else export()


if __name__ == "__main__":
    main()
