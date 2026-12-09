"""Leave-one-out ablation of the final FordA model (M8) and the pre-registered final-model rule.

The rule (docs/search_methodology.md, "Pre-registered final-model rule") was committed
before this script produced any result. Validation accuracy decides; test accuracy is
reported for every row but never read by the decision logic.

    python -m src.classification.ablation                                  # all rows + table
    python -m src.classification.ablation --only "d_model" "post-norm"     # train some rows only
    python -m src.classification.ablation --only full --seeds 42 43        # e.g. a hardware check
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import json
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.classification.engine import describe, run
from src.classification.report import BLUE, GRID, INK, MUTED, ORANGE, style
from src.classification.search import load_state
from src.common.stats import paired_t
from src.common.utils import FIGURES_DIR, RESULTS_DIR

SEEDS = [42, 43, 44, 45, 46]
MIN_GAIN = 0.002

# component -> (override that reverts it, adopted at stage)
COMPONENTS = {
    "time-shift augmentation": ({"aug_shift": False}, "R3_augment"),
    "STFT spectral branch (-> waveform patches only)": ({"embed": "patch"}, "R3_spectral_tokens"),
    "head size 32 (-> 256)": ({"head_size": 256}, "R2_occam_head_size"),
    "training budget 300/30 (-> 150/10)": ({"max_epochs": 150, "early_stopping_patience": 10}, "S17_training_budget"),
    "d_model 128 (-> 32)": ({"d_model": 32}, "S08_d_model"),
    "1 encoder block (-> 4)": ({"num_transformer_blocks": 4}, "S07_depth"),
    "post-norm (-> official layout)": ({"norm_layout": "official"}, "S03_norm_layout"),
}
# Informative only (not a reversion of an adopted step, so not part of the rule).
EXTRA = {"waveform branch removed (STFT tokens only)": {"embed": "stft"}}


def gpu_label(rec: dict) -> str:
    name = rec["environment"].get("gpu_name", "?")
    return {"NVIDIA GeForce RTX 4060 Laptop GPU": "local", "NVIDIA L4": "L4", "Tesla T4": "T4"}.get(name, name)


def hardware(gpus: list[str]) -> str:
    """Per-seed hardware, compressed: 'local', 'L4', or e.g. 'local ×2, T4 ×3'."""
    counts = {g: gpus.count(g) for g in dict.fromkeys(gpus)}
    return next(iter(counts)) if len(counts) == 1 else ", ".join(f"{g} ×{n}" for g, n in counts.items())


def aug_count(cfg: dict) -> int:
    return int(bool(cfg["aug_shift"])) + int(bool(cfg["aug_scale"])) + int(bool(cfg["aug_jitter"])) + int(bool(cfg["aug_flip"]))


def stats_for(cfg: dict, tag: str) -> dict:
    recs = [run(cfg, seed=s, tag=tag) for s in SEEDS]
    budget = cfg["max_epochs"] * 1000 + cfg["early_stopping_patience"]
    return {
        "params": recs[0]["params"],
        "budget": budget,
        "aug_count": aug_count(cfg),
        "val": [r["val"]["acc"] for r in recs],
        "test": [r["test"]["acc"] for r in recs],
        "gpus": [gpu_label(r) for r in recs],
    }


def train_only(names: list[str], seeds: list[int]) -> None:
    """Train (or re-read) the runs of selected rows without aggregating, so rows can be split
    across machines. A name matches a row if it is a case-insensitive substring; "full" is M8."""
    m8 = load_state()["incumbent"]
    rows = {"full": ({}, "ablation_full"), **{k: (v[0], "ablation") for k, v in COMPONENTS.items()},
            **{k: (v, "ablation_extra") for k, v in EXTRA.items()}}
    picked = [k for k in rows if any(n.lower() in k.lower() for n in names)]
    if not picked:
        sys.exit(f"no row matches {names}; rows: {list(rows)}")
    for k in picked:
        override, tag = rows[k]
        for s in seeds:
            r = run({**m8, **override}, seed=s, tag=tag)
            print(f"[ablation] {k} s{s}: val {r['val']['acc']:.4f} test {r['test']['acc']:.4f}", flush=True)


def dmodel_local_note(d: dict) -> str:
    dv, dt, hw = d["delta_val_m8_minus_local"], d["delta_test_m8_minus_local"], d["local_minus_t4_val"]
    agree = d["test_prediction_agreement_local_vs_t4"]
    return (f"Local re-run of the `d_model` row (`scripts/dmodel_local_check.py`, {d['gpu']}, seeds 42–46), the only "
            f"decision a hardware offset could flip: Δ val (M8 − d_model 32, both local) {dv['mean']:+.4f} ± {dv['se']:.4f} "
            f"(p={dv['p']:.2g}), Δ test {dt['mean']:+.4f} ± {dt['se']:.4f} (p={dt['p']:.2g}), so the rule still keeps "
            f"d_model 128. Local − T4 val {hw['mean']:+.4f} ± {hw['se']:.4f}; each seed stopped at the same epoch on both "
            f"GPUs and {min(agree):.1%}–{max(agree):.1%} of test predictions are identical, so the T4 row was not "
            f"biased. The cap note holds locally too (best epochs {d['best_epoch'][2]} and {d['best_epoch'][3]} of 300).")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if "--only" in sys.argv:
        args = sys.argv[sys.argv.index("--only") + 1:]
        seeds = SEEDS
        if "--seeds" in args:
            i = args.index("--seeds")
            args, seeds = args[:i], [int(s) for s in args[i + 1:]]
        train_only(args, seeds)
        return
    m8 = load_state()["incumbent"]
    full = stats_for(m8, "ablation_full")
    rows, reverts = [], {}
    for name, (override, stage) in COMPONENTS.items():
        a = stats_for({**m8, **override}, "ablation")
        dv = paired_t(np.array(full["val"]) - np.array(a["val"]))
        dt = paired_t(np.array(full["test"]) - np.array(a["test"]))
        simpler = a["params"] < full["params"] or a["budget"] < full["budget"] or a["aug_count"] < full["aug_count"]
        if dv["mean"] > 0:
            decision = "keep"
        elif simpler:
            decision = "revert (Occam)"
            reverts.update(override)
        else:
            decision = "keep (ablation not simpler)"
        rows.append({"component": name, "stage": stage, "override": override, "hardware": hardware(a["gpus"]),
                     "params_without": a["params"],
                     "simpler_without": simpler, "val_without": float(np.mean(a["val"])),
                     "test_without": float(np.mean(a["test"])), "delta_val": dv, "delta_test": dt,
                     "decision": decision})
    extras = []
    for name, override in EXTRA.items():
        a = stats_for({**m8, **override}, "ablation_extra")
        extras.append({"component": name, "override": override, "hardware": hardware(a["gpus"]),
                       "params_without": a["params"],
                       "val_without": float(np.mean(a["val"])), "test_without": float(np.mean(a["test"])),
                       "delta_val": paired_t(np.array(full["val"]) - np.array(a["val"])),
                       "delta_test": paired_t(np.array(full["test"]) - np.array(a["test"]))})

    final_name, final_cfg, m9 = "M8", m8, None
    if reverts:
        m9cfg = {**m8, **reverts}
        m9 = stats_for(m9cfg, "ablation_m9")
        if np.mean(m9["val"]) >= np.mean(full["val"]) - MIN_GAIN:
            final_name, final_cfg = "M9", m9cfg

    # Hardware check: M8 re-trained on Colab with the seeds of its local runs. Same seed, different
    # GPU = a different realization of the run; this measures how far that alone moves a result.
    hw = []
    for p in sorted((RESULTS_DIR / "search" / "colab_hw_check").glob("*.json")):
        c = json.loads(p.read_text())
        loc = run(m8, seed=c["seed"], tag="ablation_full")
        hw.append({"seed": c["seed"], "gpu": gpu_label(c), "d_val": c["val"]["acc"] - loc["val"]["acc"],
                   "d_test": c["test"]["acc"] - loc["test"]["acc"],
                   "pred_agreement": float(np.mean(np.array(c["test"]["pred"]) == np.array(loc["test"]["pred"])))})

    out = {"seeds": SEEDS, "m8": {"config": describe(m8), **full}, "components": rows, "extra": extras,
           "reverted": reverts, "m9": None if m9 is None else {"config": describe({**m8, **reverts}), **m9},
           "final": {"name": final_name, "config": describe(final_cfg)}, "hardware_check": hw}
    (RESULTS_DIR / "search" / "ablation.json").write_text(json.dumps(out, indent=2))

    def fmt(d):
        return f"{d['mean']:+.4f} ± {d['se']:.4f} (p={d['p']:.2g})" if d["se"] else f"{d['mean']:+.4f}"

    lines = [
        "| Component removed from M8 | Params without | Val acc without | Δ val (M8 − ablated) | Test acc without | Δ test | Hardware | Rule decision |",
        "| :--- | ---: | :---: | :--- | :---: | :--- | :--- | :--- |",
        f"| *(none: full M8)* | {full['params']:,} | {np.mean(full['val']):.4f} | — | {np.mean(full['test']):.4f} | — | {hardware(full['gpus'])} | — |",
    ]
    for r in rows:
        lines.append(f"| {r['component']} | {r['params_without']:,} | {r['val_without']:.4f} | {fmt(r['delta_val'])} | "
                     f"{r['test_without']:.4f} | {fmt(r['delta_test'])} | {r['hardware']} | {r['decision']} |")
    for r in extras:
        lines.append(f"| *{r['component']}* (informative) | {r['params_without']:,} | {r['val_without']:.4f} | "
                     f"{fmt(r['delta_val'])} | {r['test_without']:.4f} | {fmt(r['delta_test'])} | {r['hardware']} | — |")
    lines.append("")
    if m9 is None:
        lines.append("No component met the reversion criterion: **M8 is the final model.**")
    else:
        lines.append(f"M9 = M8 with {reverts} reverted: val {np.mean(m9['val']):.4f}, test {np.mean(m9['test']):.4f} "
                     f"± {np.std(m9['test'], ddof=1):.4f}, {m9['params']:,} params. **Final model: {final_name}.**")
    if hw:
        lines += ["", "Hardware check (M8 re-trained on Colab, same seed as its local run; Colab − local): " + "; ".join(
            f"seed {h['seed']} ({h['gpu']}): val {h['d_val']:+.4f}, test {h['d_test']:+.4f}, "
            f"{h['pred_agreement']:.1%} identical test predictions" for h in hw)
            + ". A different GPU gives a different realization of the same seed, of about seed-noise size, so "
              "|Δ val| below ~0.005 on rows trained off the local machine is not distinguishable from hardware. "
              "Note: the hardware check used Colab L4 (Ada, TF32), whereas T4 (Turing, no TF32) was not separately checked, "
              "and 2 of 5 `d_model=32` seeds hit the 300-epoch cap while still improving (best epochs 289 and 280)."]
    local = RESULTS_DIR / "search" / "dmodel_local_check.json"  # scripts/dmodel_local_check.py
    if local.exists():
        lines += ["", dmodel_local_note(json.loads(local.read_text(encoding="utf-8")))]
    (RESULTS_DIR / "search" / "ablation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # Figure: paired Δ (M8 − ablated) with SE, validation (decides) and test (reported).
    allrows = rows + extras
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(allrows) + 1.8), dpi=150)
    y = np.arange(len(allrows))[::-1]
    for yi, r in zip(y, allrows):
        for d, off, color, lab in ((r["delta_val"], 0.12, BLUE, "validation (decides)"),
                                   (r["delta_test"], -0.12, ORANGE, "test (reported only)")):
            ax.errorbar(d["mean"] * 100, yi + off, xerr=(d["se"] or 0) * 100, fmt="o", ms=5, color=color, capsize=2,
                        label=lab if yi == y[0] else None)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%+.1f pp"))
    ax.set_yticks(y, [r["component"] for r in allrows], fontsize=8)
    ax.set_xlabel("Accuracy lost when component is removed (M8 − ablated; ± SE over 5 paired seeds)",
                  color=INK)
    ax.set_title("Leave-one-out ablation of the final FordA model", color=INK, fontsize=11, loc="left")
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "search" / "ablation.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
