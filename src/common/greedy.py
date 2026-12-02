"""Generic greedy coordinate search with multi-seed confirmation (shared by both tracks).

A stage varies one design axis around the incumbent:
  1. screen every option (incumbent included) with `screen_seed`;
  2. options within `margin` of the best screen score, plus the incumbent, are re-run
     on `confirm_seeds` (each seed = new init and, for FordA, a new train/val split);
  3. the best mean wins only if it beats the incumbent by >= `min_gain`;
     with `occam=True` the winner is instead the SMALLEST model whose mean is no
     worse than the incumbent's by more than `min_gain` (parsimony step).

`score_fn(cfg, seed) -> (score, params)`; higher score is better (negate errors).
State keys are named after `metric` (e.g. screen_val_acc, mean_val_acc).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np


def load_state(path: Path, base: dict) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"incumbent": dict(base), "stages": []}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2))


def run_stage(
    state: dict,
    stage: dict,
    score_fn: Callable[[dict, int], tuple[float, int]],
    hash_fn: Callable[[dict], str],
    describe_fn: Callable[[dict], str],
    metric: str,
    screen_seed: int = 42,
    confirm_seeds: tuple[int, ...] = (43, 44),
    margin: float = 0.015,
    min_gain: float = 0.002,
) -> dict:
    incumbent = state["incumbent"]
    cands: dict[str, dict] = {}
    for opt in [{}] + stage["options"]:
        cfg = {**incumbent, **opt}
        cands.setdefault(hash_fn(cfg), cfg)
    inc = hash_fn(incumbent)
    seeds = list(stage.get("confirm_seeds", confirm_seeds))
    print(f"\n##### {stage['id']}: {stage['question']} ({len(cands)} candidates)", flush=True)

    screen, params = {}, {}
    for h, c in cands.items():
        screen[h], params[h] = score_fn(c, screen_seed)
    best = max(screen.values())
    finalists = [h for h, s in screen.items() if s >= best - margin]
    if inc not in finalists:
        finalists.append(inc)
    scores = {h: [screen[h]] + [score_fn(cands[h], s)[0] for s in seeds] for h in finalists}
    means = {h: float(np.mean(v)) for h, v in scores.items()}

    if stage.get("occam"):
        ok = [h for h in finalists if means[h] >= means[inc] - min_gain]
        winner = min(ok, key=lambda h: (params[h], -means[h]))
    else:
        winner = max(means, key=means.get)
        if means[winner] - means[inc] < min_gain:
            winner = inc

    sign = 1 if metric.endswith("acc") else -1  # stored in natural units
    result = {
        "stage": stage["id"],
        "question": stage["question"],
        "theory": stage["theory"],
        "occam": bool(stage.get("occam")),
        "incumbent_before": inc,
        "winner": winner,
        "changed": winner != inc,
        "candidates": [
            {
                "hash": h,
                "label": describe_fn(c),
                "delta": {k: v for k, v in c.items() if incumbent.get(k) != v},
                "params": params[h],
                f"screen_{metric}": sign * screen[h],
                f"seed_{metric}s": [sign * v for v in scores[h]] if h in scores else None,
                f"mean_{metric}": sign * means[h] if h in means else None,
                f"std_{metric}": float(np.std(scores[h], ddof=1)) if h in scores else None,
            }
            for h, c in cands.items()
        ],
    }
    state["stages"].append(result)
    state["incumbent"] = cands[winner]
    print(
        f"##### {stage['id']} -> {'CHANGED' if result['changed'] else 'kept'}: "
        f"{describe_fn(cands[winner])} (mean {metric} {sign * means[winner]:.4f})",
        flush=True,
    )
    return result
