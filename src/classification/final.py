"""Final multi-seed test evaluation of the search's milestone chain (run AFTER the search).

Milestones = the official baseline + every incumbent the search adopted (M1, M2, ...).
Each is trained with seeds 42..46 (cached runs are reused). This is the first and only
place where test metrics are read for decision-free reporting.

    python -m src.classification.final
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from src.classification.baseline import load_forda
from src.classification.engine import describe, run
from src.classification.report import BLUE, GRID, INK, MUTED, ORANGE, style
from src.classification.search import load_state
from src.common.plotting import plot_classification_history, plot_confusion_matrix
from src.common.utils import FIGURES_DIR, RESULTS_DIR

SEEDS = [42, 43, 44, 45, 46]
OUT = RESULTS_DIR / "search" / "final.json"
FIG = FIGURES_DIR / "search"
# Published FordA test accuracies (different protocols; context only).
LITERATURE = {
    "FCN (Fawaz et al. 2019)": 0.904,
    "ResNet (Fawaz et al. 2019)": 0.920,
    "InceptionTime": 0.961,
    "HIVE-COTE": 0.964,
}


def milestones(state: dict) -> list[tuple[str, dict, str]]:
    out = []
    cfgs = {}
    for st in state["stages"]:
        for c in st["candidates"]:
            cfgs[c["hash"]] = c
    first = state["stages"][0]
    # Recover configs from the cached seed-42 runs.
    from src.classification.engine import RUNS_DIR

    def cfg_of(h: str) -> dict:
        return json.loads((RUNS_DIR / f"{h}_s42.json").read_text())["config"]

    out.append(("baseline", cfg_of(first["incumbent_before"]), "Official Keras baseline"))
    k = 0
    for st in state["stages"]:
        if st["changed"]:
            k += 1
            out.append((f"M{k}", cfg_of(st["winner"]), f"{st['stage']}: {cfgs[st['winner']]['label']}"))
    return out


def mcnemar(y, a, b) -> dict:
    ra, rb = a == y, b == y
    n01, n10 = int(np.sum(ra & ~rb)), int(np.sum(~ra & rb))
    p = float(binomtest(n10, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
    return {"a_only_correct": n01, "b_only_correct": n10, "p_value": p}


def main() -> None:
    state = load_state()
    y_test = load_forda()[3]
    controls_path = RESULTS_DIR / "search" / "controls.json"
    controls = json.loads(controls_path.read_text()) if controls_path.exists() else {}

    rows = []
    prev_preds = None
    for name, cfg, why in milestones(state):
        recs = [run(cfg, seed=s, tag=f"final_{name}") for s in SEEDS]
        test_acc = [r["test"]["acc"] for r in recs]
        preds42 = np.array(recs[0]["test"]["pred"])
        # Majority-vote ensemble over seeds (reported separately from single models).
        vote = (np.mean([r["test"]["pred"] for r in recs], axis=0) > 0.5).astype(int)
        row = {
            "name": name,
            "why": why,
            "config": describe(cfg),
            "params": recs[0]["params"],
            "val_acc_mean": float(np.mean([r["val"]["acc"] for r in recs])),
            "test_acc_seeds": test_acc,
            "test_acc_mean": float(np.mean(test_acc)),
            "test_acc_std": float(np.std(test_acc, ddof=1)),
            "macro_f1_mean": float(np.mean([r["test"]["macro_f1"] for r in recs])),
            "roc_auc_mean": float(np.mean([r["test"]["roc_auc"] for r in recs])),
            "epochs_mean": float(np.mean([r["train"]["epochs_run"] for r in recs])),
            "ensemble5_test_acc": float(np.mean(vote == y_test)),
            "mcnemar_vs_prev_seed42": mcnemar(y_test, prev_preds, preds42) if prev_preds is not None else None,
        }
        rows.append(row)
        prev_preds = preds42
        print(f"[final] {name}: test {row['test_acc_mean']:.4f} ± {row['test_acc_std']:.4f} | {row['config']}", flush=True)

    best = rows[-1]
    best_cfg = milestones(state)[-1][1]
    best_rec = run(best_cfg, seed=42)
    plot_classification_history(
        {"loss": best_rec["history"]["loss"], "val_loss": best_rec["history"]["val_loss"],
         "accuracy": best_rec["history"]["acc"], "val_accuracy": best_rec["history"]["val_acc"]},
        FIG / "final_curves.png", f"Final model ({best['name']}) training curves, seed 42",
    )
    plot_confusion_matrix(
        np.array(best_rec["test"]["confusion_matrix"]), ["Class -1", "Class 1"],
        FIG / "final_cm.png", f"Final model test confusion matrix (seed 42, acc={best_rec['test']['acc']:.3f})",
    )

    # Milestone chart: per-seed dots + mean, against classical & published references.
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(rows) + 4), 4.8), dpi=150)
    x = np.arange(len(rows))
    for i, r in enumerate(rows):
        ax.scatter([i] * len(r["test_acc_seeds"]), r["test_acc_seeds"], s=16, color=MUTED, zorder=3)
    ax.errorbar(x, [r["test_acc_mean"] for r in rows], yerr=[r["test_acc_std"] for r in rows],
                fmt="o-", color=BLUE, ms=7, linewidth=2, capsize=3, zorder=4, label="mean ± sd over 5 seeds")
    for i, r in enumerate(rows):
        ax.text(i, r["test_acc_mean"] + 0.012, f"{r['test_acc_mean']:.3f}", ha="center", fontsize=8, color=INK)
    refs = dict(LITERATURE)
    if controls.get("data"):
        refs["FFT + logistic regression (ours)"] = controls["data"]["fft_logreg"]["test_acc"]
    for name, val in refs.items():
        ax.axhline(val, color=ORANGE if "ours" in name else GRID, linewidth=1, linestyle="--", zorder=1)
        ax.text(len(rows) - 0.5, val, f" {name} {val:.3f}", fontsize=7, color=MUTED, va="center", ha="left")
    ax.set_xticks(x, [r["name"] for r in rows])
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_ylabel("Test accuracy (1,320 series)", color=INK)
    ax.set_title("FordA Transformer: test accuracy of each adopted modification", color=INK, fontsize=11, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "final_milestones.png", bbox_inches="tight")
    plt.close(fig)

    OUT.write_text(json.dumps({"seeds": SEEDS, "milestones": rows, "literature": LITERATURE}, indent=2))

    lines = ["| Milestone | Change adopted | Params | Val acc | Test acc (5 seeds) | Macro-F1 | ROC-AUC | 5-seed vote | McNemar p vs prev |",
             "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        mc = r["mcnemar_vs_prev_seed42"]
        lines.append(
            f"| {r['name']} | {r['why']} | {r['params']:,} | {r['val_acc_mean']:.4f} | "
            f"{r['test_acc_mean']:.4f} ± {r['test_acc_std']:.4f} | {r['macro_f1_mean']:.4f} | {r['roc_auc_mean']:.4f} | "
            f"{r['ensemble5_test_acc']:.4f} | {('%.2g' % mc['p_value']) if mc else '—'} |"
        )
    (RESULTS_DIR / "search" / "final_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
