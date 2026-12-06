"""Figures, leaderboard, and auto-generated search log for the FordA search.

    python -m src.classification.report
"""

from __future__ import annotations

import csv
import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.classification.engine import RUNS_DIR, describe
from src.common.utils import FIGURES_DIR, RESULTS_DIR, ROOT_DIR

SEARCH_DIR = RESULTS_DIR / "search"
FIG = FIGURES_DIR / "search"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
PURPLE, CRIMSON = "#7b4bb7", "#d63b4b"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_runs() -> dict[tuple[str, int], dict]:
    runs = {}
    for p in RUNS_DIR.glob("*_s*.json"):
        if p.stem.endswith("_repeat"):
            continue
        r = json.loads(p.read_text())
        runs[(r["hash"], r["seed"])] = r
    return runs


def load_state() -> dict:
    return json.loads((SEARCH_DIR / "state.json").read_text())


def option_label(stage: dict, cand: dict, runs: dict) -> str:
    keys = sorted({k for c in stage["candidates"] for k in c["delta"]})
    cfg = runs[(cand["hash"], 42)]["config"]
    short = {
        "embed": "", "d_model": "d", "patch_size": "p", "patch_stride": "s", "embed_kernel": "k",
        "pos_encoding": "", "norm_layout": "", "head_size": "", "num_heads": "", "ff_dim": "",
        "num_transformer_blocks": "", "pooling": "", "dropout": "", "learning_rate": "",
        "lr_schedule": "", "optimizer": "", "weight_decay": "wd", "batch_size": "",
        "aug_shift": "shift", "aug_scale": "scale", "aug_jitter": "jit", "aug_flip": "flip",
        "label_smoothing": "", "max_epochs": "ep", "early_stopping_patience": "pat",
    }
    parts = []
    for k in keys:
        v = cfg[k]
        if isinstance(v, bool):
            if v:
                parts.append(short.get(k, k))
            continue
        if k.startswith("aug_") and not v:
            continue
        if cfg.get("embed") in ("none", "pointwise") and k in ("patch_size", "patch_stride", "embed_kernel"):
            continue
        if cfg.get("embed") == "conv" and k in ("patch_size", "patch_stride"):
            continue
        if cfg.get("embed") in ("patch", "stft", "patch_stft") and k == "embed_kernel":
            continue
        tag = short.get(k, k)
        parts.append(f"{tag}{v}" if tag else str(v))
    return " ".join(parts) or "none"


def write_leaderboard(runs: dict) -> None:
    rows = sorted(runs.values(), key=lambda r: -r["val"]["acc"])
    with (SEARCH_DIR / "leaderboard.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["hash", "seed", "tag", "val_acc", "val_loss", "params", "epochs", "best_epoch",
                    "sec_per_epoch", "config"])
        for r in rows:  # test metrics intentionally excluded: selection is validation-only
            w.writerow([r["hash"], r["seed"], r["tag"], f"{r['val']['acc']:.4f}", f"{r['val']['loss']:.4f}",
                        r["params"], r["train"]["epochs_run"], r["train"]["best_epoch"],
                        f"{r['train']['sec_per_epoch']:.2f}", r["label"]])


def plot_progress(state: dict, runs: dict) -> None:
    stages = state["stages"]
    fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.6 * len(stages) + 3), 7.5), dpi=150, sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.3]})
    for k, ax in enumerate(axes):
        inc = []
        for i, st in enumerate(stages):
            screens = [c["screen_val_acc"] for c in st["candidates"]]
            ax.scatter([i] * len(screens), screens, s=16, color=MUTED, alpha=0.55, zorder=2,
                       label="screened option (seed 42)" if i == 0 else None)
            win = next(c for c in st["candidates"] if c["hash"] == st["winner"])
            inc.append(win["mean_val_acc"])
            ax.errorbar(i, win["mean_val_acc"], yerr=win["std_val_acc"], fmt="o", ms=6,
                        color=ORANGE if st["changed"] else BLUE, capsize=3, zorder=3)
        ax.plot(range(len(stages)), inc, color=BLUE, linewidth=2, zorder=1, label="incumbent (multi-seed mean ± sd)")
        style(ax)
        if k == 1:  # zoom on the post-repair plateau
            lo = min(inc[2:] or inc) - 0.03
            ax.set_ylim(lo, max(inc) + 0.02)
            ax.set_title("Zoom: after the norm-layout repair", color=MUTED, fontsize=9, loc="left")
    axes[0].scatter([], [], color=ORANGE, s=40, label="stage changed the incumbent")
    axes[1].set_xticks(range(len(stages)), [s["stage"].replace("_", " ", 1) for s in stages], rotation=40, ha="right")
    for ax in axes:
        ax.set_ylabel("Validation accuracy", color=INK)
    axes[0].set_title("FordA Transformer greedy search: validation accuracy by stage", color=INK, fontsize=11, loc="left")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[0]
    fig.tight_layout()
    fig.savefig(FIG / "search_progress.png", bbox_inches="tight")
    plt.close(fig)


def plot_stages(state: dict, runs: dict) -> None:
    stages = state["stages"]
    ncol = 4
    nrow = int(np.ceil(len(stages) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.1 * nrow), dpi=130, squeeze=False)
    for ax in axes.flat[len(stages):]:
        ax.axis("off")
    for ax, st in zip(axes.flat, stages):
        cands = sorted(st["candidates"], key=lambda c: c["mean_val_acc"] or c["screen_val_acc"])
        labels = [option_label(st, c, runs) for c in cands]
        y = np.arange(len(cands))
        allv = []
        for yi, c in zip(y, cands):
            color = ORANGE if c["hash"] == st["winner"] else BLUE
            if c["seed_val_accs"]:
                ax.scatter(c["seed_val_accs"], [yi] * len(c["seed_val_accs"]), s=9, color=MUTED, zorder=2)
                ax.errorbar(c["mean_val_acc"], yi, xerr=c["std_val_acc"], fmt="o", ms=6, color=color,
                            capsize=2, zorder=3)
                v = c["mean_val_acc"]
                allv += c["seed_val_accs"]
            else:  # screened only: hollow marker
                v = c["screen_val_acc"]
                ax.scatter([v], [yi], s=36, facecolors="none", edgecolors=color, linewidths=1.5, zorder=3)
            allv.append(v)
            ax.annotate(f"{v:.3f}", (v, yi), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=6.5, color=INK)
        inc = next(c for c in cands if c["hash"] == st["incumbent_before"])
        ax.axvline(inc["mean_val_acc"] or inc["screen_val_acc"], color=GRID, linewidth=1.2, zorder=1)
        ax.set_yticks(y, labels, fontsize=7)
        span = max(allv) - min(allv)
        ax.set_xlim(min(allv) - 0.1 * span - 0.004, max(allv) + 0.1 * span + 0.004)
        ax.set_ylim(-0.6, len(cands) - 0.3)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_title(st["stage"] + (" (Occam)" if st.get("occam") else ""), fontsize=9, color=INK, loc="left")
        style(ax)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Per-stage validation accuracy. Filled = multi-seed mean ± sd (grey dots = seeds); hollow = "
                 "seed-42 screen only; orange = selected; vertical line = incumbent. Axes are zoomed per stage.",
                 fontsize=10, color=INK, x=0.01, y=0.995, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(FIG / "stage_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def plot_efficiency(runs: dict) -> None:
    pts = [r for (h, s), r in runs.items() if s == 42 and not r["config"]["shuffle_labels"]]
    if not pts:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, sharey=True)
    groups = [
        ("none", MUTED, 22, 2),
        ("pointwise", YELLOW, 22, 2),
        ("conv", AQUA, 22, 2),
        ("patch", BLUE, 22, 3),
        ("convstem", ORANGE, 22, 3),
        ("stft", PURPLE, 26, 4),
        ("patch_stft", CRIMSON, 32, 5),
    ]
    for emb, color, size, zorder in groups:
        sel = [r for r in pts if r["config"]["embed"] == emb]
        if not sel:
            continue
        axes[0].scatter([r["params"] for r in sel], [r["val"]["acc"] for r in sel], s=size, color=color, label=emb, zorder=zorder)
        axes[1].scatter([r["train"]["sec_per_epoch"] for r in sel], [r["val"]["acc"] for r in sel], s=size, color=color, zorder=zorder)
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[0].set_xlabel("Parameters (log)", color=INK)
    axes[1].set_xlabel("Seconds per epoch (log; shared GPU, indicative)", color=INK)
    axes[0].set_ylabel("Validation accuracy (seed 42)", color=INK)
    axes[0].legend(title="tokenizer", frameon=False, fontsize=8, title_fontsize=8)
    for ax in axes:
        style(ax)
    fig.suptitle("Accuracy vs. size and cost, every screened configuration", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "efficiency.png", bbox_inches="tight")
    plt.close(fig)


def write_log(state: dict, runs: dict) -> None:
    lines = [
        "# Task 2 search log (auto-generated by `python -m src.classification.report`)",
        "",
        "Validation accuracy only (selection metric). `screen` = seed 42; `seeds` = seeds 42–44 (Round 1) or 42–46 (Rounds 2–3), "
        "each with its own train/val split. Bold = selected. See "
        "[search_methodology.md](search_methodology.md) for the protocol.",
        "",
        f"**Current incumbent:** `{describe(state['incumbent'])}`",
        "",
    ]
    for st in state["stages"]:
        lines += [f"## {st['stage']} — {st['question']}", "", f"*Theory:* {st['theory']}", "",
                  "| option | params | screen | seeds | mean ± sd |", "| :--- | ---: | ---: | :--- | ---: |"]
        for c in sorted(st["candidates"], key=lambda c: -(c["mean_val_acc"] or c["screen_val_acc"] - 1)):
            lab = option_label(st, c, runs)
            if c["hash"] == st["incumbent_before"]:
                lab += " (incumbent)"
            if c["hash"] == st["winner"]:
                lab = f"**{lab}**"
            seeds = ", ".join(f"{a:.3f}" for a in c["seed_val_accs"]) if c["seed_val_accs"] else "—"
            ms = f"{c['mean_val_acc']:.4f} ± {c['std_val_acc']:.4f}" if c["mean_val_acc"] is not None else "—"
            lines.append(f"| {lab} | {runs[(c['hash'], 42)]['params']:,} | {c['screen_val_acc']:.4f} | {seeds} | {ms} |")
        lines += ["", f"Outcome: {'**changed**' if st['changed'] else 'kept incumbent'}.", ""]
    (ROOT_DIR / "docs" / "search_log.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    write_leaderboard(runs)
    plot_efficiency(runs)
    if (SEARCH_DIR / "state.json").exists():
        state = load_state()
        if state["stages"]:
            plot_progress(state, runs)
            plot_stages(state, runs)
            write_log(state, runs)
    print(f"[report] {len(runs)} runs -> {FIG}")


if __name__ == "__main__":
    main()
