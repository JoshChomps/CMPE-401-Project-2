"""Greedy, validation-only search over Jena Climate LSTM modifications (Track B).

Same mechanics as the FordA search (src/common/greedy.py). Selection metric:
validation MAE in degC (lower is better; negated internally). Seeds change the
initialization and shuffling order; the chronological split is fixed.

    python -m src.forecasting.search
    python -m src.forecasting.search --status
"""

from __future__ import annotations

import argparse

from src.common import greedy
from src.common.utils import RESULTS_DIR
from src.forecasting.engine import BASE_CONFIG, config_hash, describe, run

STATE_PATH = RESULTS_DIR / "forecast_search" / "state.json"
MARGIN_DEGC = 0.10  # screen finalists within 0.10 degC of the best
MIN_GAIN_DEGC = 0.02

STAGES = [
    {
        "id": "J01_clean_wv",
        "question": "Interpolate the -9999 wind-speed sentinels?",
        "theory": "All 18 sentinel rows fall in the validation period; uncleaned they become "
        "z-scores near -1e4 inside 6,000+ validation windows.",
        "options": [{"clean_wv": v} for v in (False, True)],
    },
    {
        "id": "J02_shuffle",
        "question": "Shuffle training windows each epoch?",
        "theory": "Consecutive windows overlap by 99%; unshuffled mini-batches are highly "
        "correlated and seasonally ordered, violating the i.i.d. assumption behind SGD.",
        "options": [{"shuffle": v} for v in (False, True)],
    },
    {
        "id": "J03_budget_schedule",
        "question": "Training budget and learning-rate schedule?",
        "theory": "Task 1B was still improving at epoch 10; LR decay lets Adam settle into "
        "a sharper minimum.",
        "options": [
            {"max_epochs": 10, "lr_schedule": "constant"},
            {"max_epochs": 30, "lr_schedule": "constant"},
            {"max_epochs": 30, "lr_schedule": "plateau"},
            {"max_epochs": 30, "lr_schedule": "cosine"},
        ],
    },
    {
        "id": "J04_time_features",
        "question": "Add sin/cos time-of-day and time-of-year?",
        "theory": "A 13 h horizon crosses the diurnal cycle; the clock phase of the target is "
        "not recoverable from 7 weather variables alone.",
        "options": [{"time_features": v} for v in (False, True)],
    },
    {
        "id": "J05_target",
        "question": "Predict the absolute temperature or the change from the last observation?",
        "theory": "Residual target: the network models the 13 h change, a smaller and more "
        "stationary signal than the absolute temperature.",
        "options": [{"target": t} for t in ("absolute", "delta")],
    },
    {
        "id": "J06_features",
        "question": "Official 7 features or all 14?",
        "theory": "Dropped variables (humidity, wind direction, dew point) carry frontal/cloud "
        "information relevant to temperature change.",
        "options": [{"features": f} for f in ("official7", "all14")],
    },
    {
        "id": "J07_lookback",
        "question": "History length?",
        "theory": "Most 13 h predictability lies in the last 1-2 days; 5 days may add noise.",
        "options": [{"past": p} for p in (360, 720, 1440)],
    },
    {
        "id": "J08_cell",
        "question": "LSTM or GRU?",
        "theory": "GRU has fewer gates/params; often equal on short-horizon regression.",
        "options": [{"cell": c} for c in ("lstm", "gru")],
    },
    {
        "id": "J09_units",
        "question": "Hidden size?",
        "theory": "32 units is small for 7-18 input features.",
        "options": [{"units": u} for u in (32, 64, 128)],
    },
    {
        "id": "J10_layers",
        "question": "Stack a second recurrent layer?",
        "theory": "Hierarchical temporal features (hourly -> daily).",
        "options": [{"num_layers": n} for n in (1, 2)],
    },
    {
        "id": "J11_bidirectional",
        "question": "Bidirectional encoder over the (fully observed) history?",
        "theory": "The whole window is in the past, so a backward pass is not leakage; it gives "
        "the summary direct access to the most recent hours from both ends.",
        "options": [{"bidirectional": b} for b in (False, True)],
    },
    {
        "id": "J12_dropout",
        "question": "Dropout on recurrent outputs?",
        "theory": "Regularization once capacity grows.",
        "options": [{"dropout": d} for d in (0.0, 0.2)],
    },
    {
        "id": "J13_loss",
        "question": "Training loss?",
        "theory": "MSE fits the conditional mean, MAE the median; Huber is robust to the heavy "
        "tails of 13 h temperature changes. Selection metric is MAE; RMSE is also reported.",
        "options": [{"loss": l} for l in ("mse", "huber", "mae")],
    },
    {
        "id": "J14_lr",
        "question": "Peak learning rate?",
        "theory": "Re-tune after the architecture changes.",
        "options": [{"learning_rate": lr} for lr in (3e-4, 1e-3, 3e-3)],
    },
    {
        "id": "J15_batch_size",
        "question": "Batch size?",
        "theory": "Gradient noise vs. steps per epoch.",
        "options": [{"batch_size": b} for b in (128, 256, 512)],
    },
    # Round 2: re-test early axes under the final configuration. J02 judged shuffling at
    # the official constant LR 1e-3, where shuffled runs peaked at epoch 1-2 and then
    # degraded (best epoch 1-2, early stop at 6-7): an LR-schedule x shuffle interaction
    # a one-axis-at-a-time search cannot see.
    {
        "id": "JR2_shuffle",
        "question": "Shuffle training windows, re-tested under the final schedule?",
        "theory": "With LR decay, the faster convergence of shuffled (i.i.d.) mini-batches "
        "should no longer be followed by divergence.",
        "options": [{"shuffle": v} for v in (False, True)],
    },
    {
        "id": "JR2_clean_wv",
        "question": "Sentinel cleaning, re-tested?",
        "theory": "J01 gained 0.018 degC (< 0.02 threshold); re-check under the final model.",
        "options": [{"clean_wv": v} for v in (False, True)],
    },
    {
        "id": "JR2_budget",
        "question": "Training budget after the round-2 changes?",
        "theory": "Shuffled training converges in fewer epochs; a longer schedule may help.",
        "options": [{"max_epochs": e} for e in (30, 60)],
    },
]


def load_state() -> dict:
    return greedy.load_state(STATE_PATH, BASE_CONFIG)


def score(cfg: dict, seed: int) -> tuple[float, int]:
    r = run(cfg, seed=seed, tag="search")
    return -r["val"]["mae_degC"], r["params"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    state = load_state()
    if args.status:
        for s in state["stages"]:
            print(s["stage"], "CHANGED" if s["changed"] else "kept", s["winner"])
        print("incumbent:", describe(state["incumbent"]))
        return
    done = {s["stage"] for s in state["stages"]}
    for stage in STAGES:
        if stage["id"] in done:
            continue
        greedy.run_stage(state, stage, score, config_hash, describe, metric="val_mae",
                         margin=MARGIN_DEGC, min_gain=MIN_GAIN_DEGC)
        greedy.save_state(STATE_PATH, state)
        try:
            from src.forecasting import report

            report.main()
        except Exception as exc:  # noqa: BLE001
            print(f"[report] failed: {exc!r}", flush=True)


if __name__ == "__main__":
    main()
