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
import sys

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
from src.common.stats import paired_t
from src.common.utils import FIGURES_DIR, RESULTS_DIR

SEEDS = [42, 43, 44, 45, 46]
OUT = RESULTS_DIR / "search" / "final.json"
FIG = FIGURES_DIR / "search"
# Published FordA test accuracies (different protocols; context only).
LITERATURE = {
    "FCN (Fawaz et al. 2019)": 0.904,
    "ResNet (Fawaz et al. 2019)": 0.920,
    "InceptionTime (Ismail Fawaz et al. 2020)": 0.961,
    "HIVE-COTE (Lines et al. 2018)": 0.964,
}


def milestones(state: dict) -> list[tuple[str, dict, str]]:
    """Rebuild every milestone's config from `state.json` alone, so this works on a fresh clone.

    Each adopted stage's winner is the previous incumbent plus that candidate's `delta`; the
    recorded config hashes confirm every step of the replay.
    """
    from src.classification.engine import BASE_CONFIG, config_hash

    cfg = dict(BASE_CONFIG)
    out = [("baseline", cfg, "Official Keras baseline")]
    for st in state["stages"]:
        assert config_hash(cfg) == st["incumbent_before"], f"replay diverged before {st['stage']}"
        if st["changed"]:
            winner = next(c for c in st["candidates"] if c["hash"] == st["winner"])
            cfg = {**cfg, **winner["delta"]}
            assert config_hash(cfg) == st["winner"], f"replay diverged at {st['stage']}"
            out.append((f"M{len(out)}", cfg, f"{st['stage']}: {winner['label']}"))
    return out


def mcnemar(y, a, b) -> dict:
    ra, rb = a == y, b == y
    n01, n10 = int(np.sum(ra & ~rb)), int(np.sum(~ra & rb))
    p = float(binomtest(n10, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
    return {"a_only_correct": n01, "b_only_correct": n10, "p_value": p}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    state = load_state()
    y_test = load_forda()[3]
    controls_path = RESULTS_DIR / "search" / "controls.json"
    controls = json.loads(controls_path.read_text()) if controls_path.exists() else {}

    rows = []
    prev_preds = None
    prev_accs = None
    prev_vote = None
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
            "mcnemar_vs_prev_vote": mcnemar(y_test, prev_vote, vote) if prev_vote is not None else None,
            "paired_t_vs_prev": paired_t(np.array(test_acc) - np.array(prev_accs)) if prev_accs is not None else None,
        }
        rows.append(row)
        prev_preds = preds42
        prev_accs = test_acc
        prev_vote = vote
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

    # Milestone chart: full range (left) + zoom on the working models (right), with
    # classical & published references spaced so their labels never collide.
    refs = dict(LITERATURE)
    if controls.get("data"):
        refs["FFT + logistic regression (ours)"] = controls["data"]["fft_logreg"]["test_acc"]
        refs["1-NN Euclidean (ours)"] = controls["data"]["one_nn_euclidean"]["test_acc"]
    if controls.get("page_version"):
        refs["keras.io page version (ours)"] = controls["page_version"]["page_version"]["test_acc"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), dpi=150, gridspec_kw={"width_ratios": [1, 1.25]})
    zoom_from = next((i for i, r in enumerate(rows) if r["test_acc_mean"] > 0.85), 0)
    for k, ax in enumerate(axes):
        sel = list(range(len(rows))) if k == 0 else list(range(zoom_from, len(rows)))
        xs = np.arange(len(sel))
        for j, i in enumerate(sel):
            ax.scatter([j] * len(rows[i]["test_acc_seeds"]), rows[i]["test_acc_seeds"], s=14, color=MUTED, zorder=3)
            top_y = max(rows[i]["test_acc_seeds"] + [rows[i]["test_acc_mean"] + rows[i]["test_acc_std"]])
            ax.annotate(f"{rows[i]['test_acc_mean']:.3f}", (j, top_y), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.errorbar(xs, [rows[i]["test_acc_mean"] for i in sel], yerr=[rows[i]["test_acc_std"] for i in sel],
                    fmt="o-", color=BLUE, ms=6, linewidth=2, capsize=3, zorder=4, label="mean ± sd over 5 seeds")
        ax.set_xticks(xs, [rows[i]["name"] for i in sel])
        ax.set_xlim(-0.5, len(sel) - 0.5)
        style(ax)
        if k == 0:
            ax.set_ylabel("Test accuracy (1,320 series)", color=INK)
            ax.set_title("All milestones", color=INK, fontsize=10, loc="left")
            ax.legend(frameon=False, fontsize=8, loc="lower right")
            continue
        lo, hi = 0.885, max(max(r["test_acc_seeds"]) for r in rows) + 0.012
        ax.set_ylim(lo, hi)
        ax.set_title("Zoom with references (published numbers use other protocols: context only)",
                     color=INK, fontsize=10, loc="left")
        shown = sorted(((v, n) for n, v in refs.items() if lo <= v <= hi))
        gap, last = 0.045 * (hi - lo), -1.0
        for v, n in shown:
            ax.axhline(v, color=ORANGE if "ours" in n else MUTED, linewidth=0.9, linestyle="--", zorder=1, alpha=0.7)
            ty = max(v, last + gap)
            ax.annotate(f"{n} {v:.3f}", xy=(len(sel) - 0.5, v), xytext=(len(sel) - 0.42, ty), fontsize=7,
                        color=MUTED, va="center", annotation_clip=False,
                        arrowprops={"arrowstyle": "-", "color": GRID, "lw": 0.6} if ty != v else None)
            last = ty
    fig.suptitle("FordA Transformer: test accuracy of each adopted modification", color=INK, fontsize=12,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "final_milestones.png", bbox_inches="tight")
    plt.close(fig)

    OUT.write_text(json.dumps({"seeds": SEEDS, "milestones": rows, "literature": LITERATURE}, indent=2))

    lines = ["| Milestone | Change adopted | Params | Val acc | Test acc (5 seeds) | Macro-F1 | ROC-AUC | 5-seed vote | Paired-t p (5 seeds) | McNemar p (s42) |",
             "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        mc = r["mcnemar_vs_prev_seed42"]
        pt = r["paired_t_vs_prev"]
        pt_str = f"{pt['p']:.2g}" if pt and pt["p"] is not None else "—"
        mc_str = f"{mc['p_value']:.2g}" if mc else "—"
        lines.append(
            f"| {r['name']} | {r['why']} | {r['params']:,} | {r['val_acc_mean']:.4f} | "
            f"{r['test_acc_mean']:.4f} ± {r['test_acc_std']:.4f} | {r['macro_f1_mean']:.4f} | {r['roc_auc_mean']:.4f} | "
            f"{r['ensemble5_test_acc']:.4f} | {pt_str} | {mc_str} |"
        )
    (RESULTS_DIR / "search" / "final_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
