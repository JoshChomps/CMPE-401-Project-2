"""Re-run the ablation's d_model 128 -> 32 row on the local GPU.

The ablation trained this row on a Colab T4, which was never hardware-checked, and it is the only
decision a hardware offset could flip (Δ val +0.005 in favour of 128; the rule would switch to the
simpler d_model=32 if Δ <= 0). This retrains it on seeds 42-46 locally, beside the cached T4 runs
(which are left untouched), and repeats the ablation's paired test against M8's local runs.

    python scripts/dmodel_local_check.py      # resumable: finished seeds are kept
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np  # noqa: E402

from src.classification.engine import BASE_CONFIG, load_run, run  # noqa: E402
from src.classification.search import load_state  # noqa: E402
from src.common.stats import paired_t  # noqa: E402
from src.common.utils import RESULTS_DIR  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
OUT = RESULTS_DIR / "search" / "dmodel_local"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    m8 = {**BASE_CONFIG, **load_state()["incumbent"]}
    ablated = {**m8, "d_model": 32}
    OUT.mkdir(parents=True, exist_ok=True)
    local, t4, full = [], [], []
    for seed in SEEDS:
        path = OUT / f"seed{seed}.json"
        if not path.exists():
            rec = run(ablated, seed=seed, tag="d_model 32, local", fresh=True)
            path.write_text(json.dumps({k: rec[k] for k in ("hash", "seed", "params", "environment", "train", "val", "test")}))
        local.append(json.loads(path.read_text()))
        t4.append(load_run(ablated, seed))
        full.append(load_run(m8, seed))
        r = local[-1]
        print(f"seed {seed}: local val {r['val']['acc']:.4f} test {r['test']['acc']:.4f} "
              f"(T4 val {t4[-1]['val']['acc']:.4f}; M8 val {full[-1]['val']['acc']:.4f}); "
              f"{r['train']['epochs_run']} epochs, best {r['train']['best_epoch']}, {r['train']['train_time_sec'] / 60:.1f} min",
              flush=True)

    def acc(recs, split):
        return np.array([r[split]["acc"] for r in recs])

    summary = {
        "config_change": "d_model 128 -> 32 (M8 otherwise unchanged)",
        "seeds": SEEDS,
        "gpu": local[0]["environment"].get("gpu_name"),
        "val_local": acc(local, "val").tolist(),
        "test_local": acc(local, "test").tolist(),
        "epochs_run": [r["train"]["epochs_run"] for r in local],
        "best_epoch": [r["train"]["best_epoch"] for r in local],
        "delta_val_m8_minus_local": paired_t(acc(full, "val") - acc(local, "val")),
        "delta_test_m8_minus_local": paired_t(acc(full, "test") - acc(local, "test")),
        "delta_val_m8_minus_t4": paired_t(acc(full, "val") - acc(t4, "val")),
        "local_minus_t4_val": paired_t(acc(local, "val") - acc(t4, "val")),
        "test_prediction_agreement_local_vs_t4": [
            float(np.mean(np.array(a["test"]["pred"]) == np.array(b["test"]["pred"]))) for a, b in zip(local, t4)],
    }
    dv = summary["delta_val_m8_minus_local"]
    summary["decision"] = "keep d_model 128" if dv["mean"] > 0 else "revert to d_model 32 (simpler, Δ val <= 0)"
    (RESULTS_DIR / "search" / "dmodel_local_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    dt = summary["delta_test_m8_minus_local"]
    print(f"\nΔ val (M8 − d_model 32, both local) {dv['mean']:+.4f} ± {dv['se']:.4f} (p={dv['p']:.2g}); "
          f"Δ test {dt['mean']:+.4f} ± {dt['se']:.4f} (p={dt['p']:.2g}); T4 row gave Δ val "
          f"{summary['delta_val_m8_minus_t4']['mean']:+.4f}\n-> {summary['decision']}")


if __name__ == "__main__":
    main()
