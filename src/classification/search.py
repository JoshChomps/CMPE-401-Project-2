"""Greedy, validation-only coordinate search over FordA Transformer modifications.

Round 1 (S01-S17) walks the design axes once, starting from the official baseline.
Round 2 (R2_*) re-tests the early axes under the repaired model (greedy search is
path-dependent: S01 judged tokenizers while the official norm layout still blocked
training), confirms finalists on 5 seeds, and ends with an Occam parsimony step.
Only record["val"] is read; test metrics are never consulted. Protocol details:
docs/search_methodology.md; mechanics: src/common/greedy.py.

    python -m src.classification.search             # run all pending stages
    python -m src.classification.search --status    # print state
"""

from __future__ import annotations

import argparse

from src.classification.engine import BASE_CONFIG, config_hash, describe, run
from src.common import greedy
from src.common.utils import RESULTS_DIR

STATE_PATH = RESULTS_DIR / "search" / "state.json"
R2_SEEDS = (43, 44, 45, 46)

# (stage id, question, theory motivation, options). Options override the incumbent.
STAGES: list[tuple[str, str, str, list[dict]]] = [
    (
        "S01_tokenizer",
        "How should the 1-channel signal be turned into tokens?",
        "1-channel LayerNorm is identically 0 (Task 1); pointwise tokens + GAP are a "
        "permutation-invariant set function; local conv / patch tokens add context and "
        "cut attention cost from O(500^2).",
        [
            {"embed": "none", "d_model": None},
            {"embed": "pointwise", "d_model": 32},
            {"embed": "conv", "d_model": 32, "embed_kernel": 7},
            {"embed": "patch", "d_model": 32, "patch_size": 8, "patch_stride": 4},
            {"embed": "patch", "d_model": 32, "patch_size": 16, "patch_stride": 8},
            {"embed": "patch", "d_model": 32, "patch_size": 32, "patch_stride": 16},
        ],
    ),
    (
        "S02_posenc",
        "Does explicit token order help?",
        "Self-attention + GAP is permutation-invariant without positions; FordA faults "
        "may be shift-invariant, so order may matter less than local shape.",
        [{"pos_encoding": p} for p in ("none", "sinusoidal", "learned")],
    ),
    (
        "S03_norm_layout",
        "Where should LayerNorm sit?",
        "Official layout never normalizes the residual stream; pre-norm is the modern "
        "stable default, post-norm is the original Transformer.",
        [{"norm_layout": n} for n in ("official", "pre", "post")],
    ),
    (
        "S04_head_size",
        "Attention key_dim (head size)?",
        "key_dim=256 for a 32-wide stream is heavily over-parameterised.",
        [{"head_size": h} for h in (16, 32, 64, 256)],
    ),
    (
        "S05_num_heads",
        "Number of attention heads?",
        "More heads = more distinct attention patterns at same key_dim.",
        [{"num_heads": h} for h in (2, 4, 8)],
    ),
    (
        "S06_ff_dim",
        "Feed-forward width?",
        "ff_dim=4 is a bottleneck; the Transformer default is 4x d_model.",
        [{"ff_dim": f} for f in (4, 32, 64, 128)],
    ),
    (
        "S07_depth",
        "Number of encoder blocks?",
        "Depth vs. overfitting on 2,880 training series.",
        [{"num_transformer_blocks": n} for n in (1, 2, 4, 6)],
    ),
    (
        "S08_d_model",
        "Embedding width?",
        "Width of the residual stream / token features.",
        [{"d_model": d} for d in (16, 32, 64, 128)],
    ),
    (
        "S09_pooling",
        "Sequence pooling?",
        "Faults may be localized events: max-pool keeps peaks that average-pool dilutes.",
        [{"pooling": p} for p in ("gap", "gmp", "gap_gmp")],
    ),
    (
        "S10_dropout",
        "Encoder dropout?",
        "Regularization strength.",
        [{"dropout": p} for p in (0.0, 0.1, 0.25, 0.4)],
    ),
    (
        "S11_lr",
        "Peak learning rate?",
        "1e-4 is conservative for a small model.",
        [{"learning_rate": lr} for lr in (1e-4, 3e-4, 1e-3)],
    ),
    (
        "S12_schedule",
        "Learning-rate schedule?",
        "Warmup stabilizes early attention training; plateau decay refines the optimum.",
        [{"lr_schedule": s} for s in ("constant", "plateau", "warmup_cosine")],
    ),
    (
        "S13_optimizer",
        "Decoupled weight decay?",
        "AdamW regularizes without interfering with adaptive moments.",
        [
            {"optimizer": "adam", "weight_decay": 0.0},
            {"optimizer": "adamw", "weight_decay": 1e-4},
            {"optimizer": "adamw", "weight_decay": 1e-2},
        ],
    ),
    (
        "S14_batch_size",
        "Batch size?",
        "Gradient noise vs. steps per epoch.",
        [{"batch_size": b} for b in (32, 64, 128)],
    ),
    (
        "S15_augment",
        "Training-time augmentation?",
        "Engine-noise windows are segments of a stationary process: time shift should be "
        "label-preserving; scale/jitter add robustness; sign flip tests polarity invariance.",
        [
            {"aug_shift": False, "aug_scale": 0.0, "aug_jitter": 0.0, "aug_flip": False},
            {"aug_shift": True},
            {"aug_scale": 0.1, "aug_jitter": 0.05},
            {"aug_shift": True, "aug_scale": 0.1, "aug_jitter": 0.05},
            {"aug_flip": True},
        ],
    ),
    (
        "S16_label_smoothing",
        "Label smoothing?",
        "Calibrates over-confident predictions, mild regularizer.",
        [{"label_smoothing": s} for s in (0.0, 0.1)],
    ),
    (
        "S17_training_budget",
        "Longer training / more patient early stopping?",
        "The official 150 epochs / patience 10 may stop a slowly improving model early "
        "(the official page reports convergence at ~110-120 epochs).",
        [
            {"max_epochs": 150, "early_stopping_patience": 10},
            {"max_epochs": 150, "early_stopping_patience": 20},
            {"max_epochs": 300, "early_stopping_patience": 20},
            {"max_epochs": 300, "early_stopping_patience": 30},
        ],
    ),
]


ROUND1 = [
    {"id": sid, "question": q, "theory": t, "options": opts} for sid, q, t, opts in STAGES
]

ROUND2 = [
    {
        "id": "R2_tokenizer",
        "question": "Tokenizer, re-tested under the repaired encoder?",
        "theory": "S01 chose patch-32 while the official norm layout blocked training; finer, "
        "overlapping, or CNN-stem tokens may win once optimisation works. A conv stem adds "
        "the local filter bank that FCN/ResNet rely on.",
        "options": [
            {"patch_size": 16, "patch_stride": 8},
            {"patch_size": 32, "patch_stride": 8},
            {"patch_size": 64, "patch_stride": 32},
            {"embed": "convstem", "embed_kernel": 7, "patch_size": 16, "patch_stride": 8},
            {"embed": "convstem", "embed_kernel": 7, "patch_size": 32, "patch_stride": 16},
        ],
        "confirm_seeds": R2_SEEDS,
    },
    {
        "id": "R2_posenc",
        "question": "Positional encoding, re-tested?",
        "theory": "Re-check H3 (shift-invariant spectral signal) under the working model.",
        "options": [{"pos_encoding": p} for p in ("none", "sinusoidal", "learned")],
        "confirm_seeds": R2_SEEDS,
    },
    {
        "id": "R2_norm_layout",
        "question": "Pre- vs post-norm after the depth change?",
        "theory": "Pre-norm mainly helps deep stacks; with one block the two should tie.",
        "options": [{"norm_layout": n} for n in ("pre", "post")],
        "confirm_seeds": R2_SEEDS,
    },
    {
        "id": "R2_depth",
        "question": "Depth, re-tested with the new tokenizer/width?",
        "theory": "Wider residual stream may support a second block.",
        "options": [{"num_transformer_blocks": n} for n in (1, 2, 3)],
        "confirm_seeds": R2_SEEDS,
    },
    {
        "id": "R2_ff_dim",
        "question": "Feed-forward width at d_model=128?",
        "theory": "ff_dim=4 is a 32x bottleneck at d_model=128; 4x d_model is standard.",
        "options": [{"ff_dim": f} for f in (4, 128, 512)],
        "confirm_seeds": R2_SEEDS,
    },
    {
        "id": "R2_lr",
        "question": "Learning rate, re-tested?",
        "theory": "Optimal LR shifts with width and depth.",
        "options": [{"learning_rate": lr} for lr in (1e-4, 3e-4, 1e-3)],
        "confirm_seeds": R2_SEEDS,
    },
    {
        "id": "R2_augment",
        "question": "Augmentation, re-tested?",
        "theory": "Regularization matters more once the model fits the training set.",
        "options": [
            {"aug_shift": False, "aug_scale": 0.0, "aug_jitter": 0.0},
            {"aug_scale": 0.1, "aug_jitter": 0.05},
            {"aug_shift": True, "aug_scale": 0.1, "aug_jitter": 0.05},
        ],
        "confirm_seeds": R2_SEEDS,
    },
    {
        "id": "R2_occam_head_size",
        "question": "Smallest attention head that is not worse (parsimony)?",
        "theory": "S04 showed key_dim 32/64 tie with 256 at a fraction of the parameters; "
        "prefer the simpler model when accuracy is statistically tied.",
        "options": [{"head_size": h} for h in (16, 32, 64, 256)],
        "confirm_seeds": R2_SEEDS,
        "occam": True,
    },
]

ROUND3 = [
    {
        "id": "R3_spectral_tokens",
        "question": "Spectrogram (STFT) tokens instead of / alongside raw waveform patches?",
        "theory": "H3: FordA's class signal is spectral (log-|FFT| + logistic regression = 0.902 test). "
        "Giving attention log-magnitude spectra per frame (as audio Transformers do) hands it the "
        "frequency features directly instead of forcing a 32-tap linear patch filter to learn them.",
        "options": [
            {"embed": "stft"},
            {"embed": "stft", "patch_stride": 8},
            {"embed": "stft", "patch_size": 64, "patch_stride": 16},
            {"embed": "patch_stft"},
        ],
        "confirm_seeds": R2_SEEDS,
    },
    {
        "id": "R3_lr",
        "question": "Learning rate for the round-3 tokenizer?",
        "theory": "A different input distribution (log-spectra) can shift the optimal step size.",
        "options": [{"learning_rate": lr} for lr in (1e-4, 3e-4, 1e-3)],
        "confirm_seeds": R2_SEEDS,
    },
    {
        "id": "R3_augment",
        "question": "Augmentation with the round-3 tokenizer?",
        "theory": "Time shift moves frame boundaries but leaves the spectrum unchanged; amplitude "
        "scaling becomes an additive offset in log-magnitude.",
        "options": [
            {"aug_shift": False, "aug_scale": 0.0, "aug_jitter": 0.0},
            {"aug_shift": True},
            {"aug_scale": 0.1, "aug_jitter": 0.05},
        ],
        "confirm_seeds": R2_SEEDS,
    },
]

ALL_STAGES = ROUND1 + ROUND2 + ROUND3


def load_state() -> dict:
    return greedy.load_state(STATE_PATH, BASE_CONFIG)


def score(cfg: dict, seed: int) -> tuple[float, int]:
    r = run(cfg, seed=seed, tag="search")
    return r["val"]["acc"], r["params"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--only", nargs="*", help="run only these stage ids")
    args = parser.parse_args()

    state = load_state()
    done = {s["stage"] for s in state["stages"]}
    if args.status:
        for s in state["stages"]:
            print(s["stage"], "CHANGED" if s["changed"] else "kept", s["winner"])
        print("incumbent:", describe(state["incumbent"]))
        return

    for stage in ALL_STAGES:
        if stage["id"] in done or (args.only and stage["id"] not in args.only):
            continue
        greedy.run_stage(state, stage, score, config_hash, describe, metric="val_acc")
        greedy.save_state(STATE_PATH, state)
        try:  # refresh figures/docs after every stage; never let reporting kill the search
            from src.classification import report

            report.main()
        except Exception as exc:  # noqa: BLE001
            print(f"[report] failed: {exc!r}", flush=True)


if __name__ == "__main__":
    main()
