# Time Series Modelling Benchmark: Classification (Transformer) & Forecasting (LSTM)

**CMPE 401 — Instructor-defined Project 2**

We reproduce two official Keras time-series examples, diagnose why they behave as they do, and improve one
of them under a controlled, validation-only protocol:
1. **Classification (Transformer encoder)** on the **FordA** engine-noise dataset: the improvement task.
2. **Forecasting (LSTM)** on the **Jena Climate** weather dataset: reproduced and audited.

**Headline.** The official FordA Transformer does not learn in current Keras (test accuracy `0.516`, the
majority class). Three diagnosed fixes, plus five smaller tuning steps, give a 107k-parameter Transformer with
**test accuracy `0.968 ± 0.003`** (5 seeds; `0.973` as a 5-seed vote). That is above a classical log-spectrum
baseline (`0.902`) and in the range of published FordA results. All selection used validation data only, and
leakage, label-shuffle, determinism and independent-recomputation checks all pass.

## Reproduce

```powershell
uv venv --python 3.12
uv pip install --link-mode=copy --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --link-mode=copy --python .venv/Scripts/python.exe keras tensorflow numpy pandas matplotlib scikit-learn scipy
```

```powershell
.venv/Scripts/python.exe scripts/fetch_resources.py
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Only forda
```

Pass `-Only all` (or omit `-Only`) to run the full pipeline including ablation, independent verification, and the Jena audit. Note that `results/search/runs/` is gitignored, so standalone `report`, `final`, `decisions`, or `verify_forda.py` runs on a fresh clone require running the search first to populate the run cache.

Keras 3.15.1 on the PyTorch backend (`KERAS_BACKEND=torch`), RTX 4060 Laptop GPU. Task 1 baselines:
`python -m src.classification.baseline` and `python -m src.forecasting.baseline`. The pipeline caches each
`(config, seed)` run and yields to other jobs under memory pressure, so it can be stopped and resumed.
Code: `src/classification/` (FordA), `src/forecasting/` (Jena), `src/common/`, `scripts/`.

## Checklist

- [x] **Task 1:** both official examples reproduced, with diagnostics
- [x] **Task 2:** FordA Transformer improved: 28 controlled stages (72 unique configurations; 99 stage-options incl. incumbents), 8 changes adopted, 5-seed test evaluation
- [x] **Task 3:** benchmark tables and figures
- [x] **Task 4:** reflections
- [x] Extra: legitimacy controls, independent recomputation, leakage test, decision audit, leave-one-out ablation, Jena protocol audit

---

## Task 1 — Baseline Reproduction

### FordA Transformer

| Variant | Params | Val Acc | Test Acc | Macro-F1 | ROC-AUC | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official baseline | 29,258 | 0.5160 | 0.5159 | 0.3403 | 0.5000 | 1107 s (58 ep) |

**Why it fails.** `LayerNormalization` is applied to a single-channel tensor, so `(x − mean)/std` is
identically `0` (checked under both the torch and TensorFlow backends). Each encoder block outputs `x + constant`,
and average pooling of a z-normalized series is ≈ 0 for every sample, so the classifier predicts the majority class
for all 1,320 test series. See [`docs/architecture.md`](docs/architecture.md) §3–4.

**Why keras.io shows ~85%.** An earlier version of the example pooled with `data_format="channels_first"`,
averaging the size-1 channel axis instead of time, which hands the MLP head the raw series. Reproducing it:

| Control | Params | Test Acc |
| :--- | ---: | :---: |
| Page version (`channels_first` pooling) | 93,130 | 0.845 |
| Same, Transformer encoder removed | 64,386 | **0.870** |

The parameter count matches the page exactly, and removing the encoder *improves* accuracy: the published number
measures the MLP head, not attention.

### Jena Climate LSTM

| Variant | Params | Val MSE (norm) | Val RMSE (°C) | Val MAE (°C) | Persistence RMSE | 24 h Diurnal RMSE | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official baseline | 5,153 | 0.12099 | 3.004 | 2.356 | 5.664 | 3.382 | 426 s (10 ep) |

It trains and beats naive forecasts, but has no test split, reports only normalized MSE, and its validation period
contains 18 uncleaned `-9999` wind-speed rows (see the Jena audit below).

---

## Task 2 — Improving the FordA Transformer

**Method.** A validation-only greedy coordinate search ([`docs/search_methodology.md`](docs/search_methodology.md)):
- each stage changes one design axis around the current best model;
- options close to the best are re-run on 3–5 seeds, where each seed is a new initialization **and** a new
  train/validation split;
- a change is adopted only if its multi-seed mean beats the current model.

There were three rounds: a pass over 17 axes; a re-test of 7 early axes under the repaired model, plus an Occam
step; and spectral tokenizers motivated by the classical FFT control. The search code never reads test data.
Every option and seed is listed in [`docs/search_log.md`](docs/search_log.md).

### Results (5 seeds per milestone, test set of 1,320 series)

| Milestone | Modification adopted | Why (theory / evidence) | Params | Val acc | **Test acc** | ROC-AUC | Paired-t p vs prev |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: |
| Baseline | Official Keras example | 1-channel LayerNorm ≡ 0 | 29,258 | 0.507 | 0.516 ± 0.000 | 0.495 | — |
| M1 | Patch tokens `Conv1D(32, k=32, s=16)` | Pointwise tokens + mean pooling only see the bag of values (value-histogram control = chance) | 543,922 | 0.610 | 0.606 ± 0.004 | 0.648 | 1.4e-6 |
| M2 | **Post-norm** residual layout | Official layout never normalizes the residual stream; training stalls (factor diagnostic) | 543,922 | 0.929 | 0.939 ± 0.001 | 0.981 | 1.2e-8 |
| M3 | 1 encoder block (was 4) | Depth overfits 2,880 training series | 140,134 | 0.934 | 0.941 ± 0.006 | 0.981 | 0.40 |
| M4 | `d_model` 32 → 128 | Wider token features | 550,150 | 0.937 | 0.941 ± 0.002 | 0.982 | 0.90 |
| M5 | 300 epochs, patience 30 | Official patience 10 stopped still-improving runs | 550,150 | 0.941 | 0.944 ± 0.002 | 0.983 | 0.0061 |
| M6 | Head size 256 → 32 (Occam) | Statistically tied; 6× fewer parameters | 88,710 | 0.941 | 0.944 ± 0.003 | 0.983 | 1.0 |
| M7 | **Waveform + STFT spectral tokens** | Class signal is spectral: log-\|FFT\| + logistic regression scores 0.903 on validation | 107,432 | 0.962 | 0.962 ± 0.004 | 0.990 | 0.0013 |
| M8 | Random time-shift augmentation | Label-preserving for a stationary spectral signal | 107,432 | 0.966 | **0.968 ± 0.003** | **0.992** | 0.097 |

`Paired-t p vs prev` tests the 5-seed paired test-accuracy difference (`df = 4`); [`results/search/final.json`](results/search/final.json) also records seed-42 and 5-seed-vote exact McNemar p-values.

![Final milestones](results/figures/search/final_milestones.png)

**Which changes carry the result.** A paired per-seed audit of every decision
([`docs/decision_audit.md`](docs/decision_audit.md)) separates them:
- **Strong (p < 0.01):** patch tokens (M1), post-norm (M2) and spectral tokens (M7) carry the result (the
  ablation below qualifies post-norm).
- **Weak (p = 0.18–0.40), within seed noise:** 1 block (M3), `d_model` 128 (M4), the longer budget (M5) and time
  shift (M8) were adopted on these gains.
- **Tie by design:** the Occam step (M6) took a statistically tied option at 6× fewer parameters.

Validation and test agree at every milestone, so the search did not overfit its validation splits.

**Leave-one-out ablation.** To settle the weak adoptions, we pre-registered a rule (committed before any result):
remove one component from M8 at a time, on the same 5 seeds; keep it if validation accuracy drops, revert it only
if removing it does not hurt **and** gives a simpler model ([rule](docs/search_methodology.md)).

| Removed from M8 | Params | Val acc | Δ val (M8 − ablated) | Δ test (reported only) | Rule |
| :--- | ---: | :---: | :--- | :--- | :--- |
| *(nothing: M8)* | 107,432 | 0.966 | — | — | — |
| STFT spectral branch | 88,710 | 0.940 | **+0.025 ± 0.006** (p = 0.011) | +0.027 (p = 0.0001) | keep |
| Waveform branch *(informative)* | 86,824 | 0.940 | **+0.026 ± 0.003** (p = 0.0008) | +0.030 (p = 0.0001) | — |
| Training budget (→ 150 epochs / patience 10) | 107,432 | 0.959 | +0.006 ± 0.002 (p = 0.043) | +0.007 (p = 0.07) | keep |
| Post-norm (→ official layout) | 107,432 | 0.960 | +0.006 ± 0.003 (p = 0.11) | +0.006 (p = 0.13) | keep |
| `d_model` 128 (→ 32) | 24,392 | 0.960 | +0.005 ± 0.003 (p = 0.13) | +0.005 (p = 0.19) | keep |
| Time-shift augmentation | 107,432 | 0.962 | +0.004 ± 0.002 (p = 0.18) | +0.006 (p = 0.10) | keep |
| Head size 32 (→ 256) | 568,872 | 0.965 | +0.001 ± 0.003 (p = 0.79) | +0.004 (p = 0.16) | keep |
| 1 encoder block (→ 4) | 310,580 | 0.969 | −0.003 ± 0.002 (p = 0.24) | −0.006 (p = 0.06) | keep (4 blocks is not simpler) |

No component met the reversion criterion, so **M8 stays the final model**. What the ablation shows:
- **The fused tokenizer is the result.** Removing either the spectral or the waveform branch costs about 2.5 points
  (p ≤ 0.011); every other component is worth under 1 point.
- **Post-norm was a fix for its stage, not a permanent requirement.** In S03 it unblocked training (0.62 → 0.92),
  but in the final model the official layout also trains (0.960). The factor diagnostic had already shown that
  several changes each unblock learning; later changes (not isolated individually) removed the stall too.
- **Depth reverses once the tokens change.** Round 2 found depth 2–3 hurt (p = 0.021) with waveform-only tokens;
  with spectral tokens, 4 blocks scores slightly *higher* (Δ val −0.003, p = 0.24, 4 of 5 seeds). The rule keeps
  1 block because 4 blocks has 2.9× the parameters and the gain is within noise. We report it as an interaction
  the greedy search could not see, not as a missed improvement (its test score was not used for any decision).
- **`d_model` 32 keeps most of the accuracy at 23% of the parameters** (val 0.960, test 0.963 with 24k parameters).

The Hardware column of [`results/search/ablation_table.md`](results/search/ablation_table.md) shows which runs were
trained on Colab (L4/T4) because the local GPU was shared. Re-training M8 itself on Colab L4 (Ada, TF32) with the same seeds moved validation by −0.006
and −0.003 (98% identical test predictions), so differences under ~0.005 on those rows are within hardware noise.
Note that T4 (Turing, no TF32) was not separately hardware-checked, and 2 of 5 `d_model=32` seeds hit the 300-epoch cap while still improving (best epochs 289 and 280).
The only decision that could flip is `d_model` (Δ +0.005, all on T4, and 32 is simpler): treating the L4 gap as a
fixed offset leaves Δ ≈ +0.001, so the rule still keeps 128, but only just.

![Ablation](results/figures/search/ablation.png)

**Final model (M8):** input `(500, 1)` → time-shift augmentation (training only) → per frame (32 samples, stride
16, 30 frames): linear waveform patch embedding ‖ layer-normalized log-magnitude STFT → `Dense(128)` → 1 post-norm
encoder block (4 heads × key_dim 32, `ff_dim = 4`, dropout 0.25) → global average pooling → `Dense(128, relu)` →
`Dense(2, softmax)`; Adam 1e-4, batch 64, ≤ 300 epochs, early stopping (patience 30). Choices that look unusual
(`ff_dim = 4`, no positional encoding, 4 unused samples per series) are justified in
[`docs/design_decisions.md`](docs/design_decisions.md).

**What did not help.** Positional encodings (both kinds hurt: the class signal is shift-invariant), more heads,
wider feed-forward blocks, depth > 1, max pooling, dropout, other learning rates and schedules, AdamW, batch size,
label smoothing, CNN stems, and scale/jitter augmentation. With spectral tokens, jitter **collapsed** training to
chance: added noise lifts the floor of quiet frequency bins, the log magnifies it, and the model never sees that
floor at evaluation. Whether an augmentation preserves the label depends on the representation.

### Verification

| Check | Result |
| :--- | :--- |
| Engine re-runs the official baseline | identical: 58 epochs, val 0.5160 |
| Train/test leakage: exact and near duplicates | 0 / 0 |
| Leakage: time-shifted window overlap vs a phase-randomized surrogate null | indistinguishable (p99 0.922 vs 0.919): none |
| Label shuffle (final model, permuted labels) | test 0.488 (chance) |
| Determinism (same config and seed trained twice) | 100% identical test predictions (near-deterministic: ~`1e-3` loss drift after ep 7; 1/721 val diff, 0.956 vs 0.957) |
| 1-NN Euclidean on our data | 0.663 (UCR-reported ~0.665) |
| Independent recomputation of all 45 test runs, means, votes, McNemar p and README numbers | 19/19 checks pass ([`docs/verification.md`](docs/verification.md)) |

---

## Task 3 — Benchmark Summary (FordA test accuracy)

| Model | Params | Test Acc | Source |
| :--- | ---: | :---: | :--- |
| Official Keras Transformer (current) | 29,258 | 0.516 | ours, 5 seeds |
| 1-NN Euclidean | — | 0.663 | ours |
| keras.io page version (`channels_first` pooling) | 93,130 | 0.845 | ours, seed 42 |
| Page version, encoder removed (MLP on raw series) | 64,386 | 0.870 | ours, seed 42 |
| Log-\|FFT\| + logistic regression | — | 0.902 | ours |
| FCN / ResNet | — | 0.904 / 0.920 | Fawaz et al. 2019 (dl-4-tsc, 10 runs) |
| InceptionTime / HIVE-COTE | — | 0.961 / 0.964 | Ismail Fawaz et al. 2020 / Lines et al. 2018 |
| **Ours: spectral-token Transformer (M8)** | **107,432** | **0.968 ± 0.003** (vote 0.973) | ours, 5 seeds |

Published numbers come from other protocols (e.g. training on all 3,601 TRAIN series, where we hold out 20% for
validation). They are context, not a controlled comparison.

## Jena Climate LSTM — Protocol Audit (extra)

We rebuilt the forecasting pipeline leak-free: a chronological 70/15/15 split, normalization from the training
period only, and windows that never cross a boundary ([`docs/jena_audit.md`](docs/jena_audit.md)). Findings:

- All 18 `-9999` wind-speed rows fall in the **validation** period. Uncleaned, they give a linear model a 33 °C
  validation RMSE; the official example also leaks 78 training labels across the train/validation boundary.
- Under the leak-free protocol the official LSTM (`clean_wv=False`) scores **2.04 °C** test MAE (3 seeds) against **2.12 °C**
  for ridge regression (`clean_wv=True`; test has zero sentinels) on the same windows: it barely beats a linear model, which the example never checks.
- The CSV's timestamps have 7 irregularities (gaps up to 74 h, two backward jumps), so 1.3% of row-offset windows
  had the wrong horizon. Protocol v2 drops them; the references moved by ≤ 0.013 °C and the LSTM by 0.029 °C.
- Shuffling the training windows looked useless at the official constant learning rate: shuffled runs peaked at
  epoch 1–2 and then degraded. That is an interaction a one-axis search cannot see (exploratory, protocol v1).

Task 2 asks for one improved baseline, so the Jena track ends at this audit. A short exploratory search under the
first protocol version is archived in `results/forecast_search/archive_v1/` and summarized in the audit doc.

---

## Task 4 — Reflection

**Which model did you find easier to understand, and why?**
The LSTM. Its input (120 hourly steps × 7 weather variables) and output (temperature 13 h later, in °C) map directly
onto physical quantities, it has one recurrent layer and a linear head, and it behaves as expected out of the box.
The Transformer looks simpler on paper, but its behaviour hinges on details that are easy to miss: which axis
`LayerNormalization` normalizes, whether the residual stream is ever normalized, which axis is pooled, and what a
token *is*. The official example's ~85% came from a pooling-axis quirk that bypassed the encoder, and the current
version cannot learn at all. Understanding it meant checking tensor shapes and running controls, not just reading code.

**What improvement did you try, and what did you learn from it?**
We tested 28 controlled stages (72 unique configurations) on the FordA Transformer and adopted 8, taking test accuracy from 0.516
to 0.968 with 107k parameters. Three lessons:

1. **Representation and optimisation matter more than capacity.** The decisive gains came from what a token is
   (patches, then waveform + spectrum) and from normalizing the residual stream (post-norm: 0.61 → 0.94 at that stage, though the ablation shows later
   changes made it far less critical). Heads,
   width, depth, dropout and optimisers were statistical ties.
2. **Controls point to the right modification.** A log-spectrum + logistic regression baseline scored 0.903 on
   validation, which said the class signal is spectral. Building that into the tokenizer gave the largest late
   gain, confirmed by the ablation, and it also explained why positional encodings hurt.
3. **Rigour changes conclusions.** Single-seed differences of 1–2 points were usually noise, and a paired audit
   showed four of our own adoptions were within seed noise. Selecting on validation only, confirming on several
   seeds, and testing components by ablation are what separate real improvements from lucky ones.

---

## Documentation

[`docs/README.md`](docs/README.md) indexes everything:
- [architecture & diagnostics](docs/architecture.md)
- [search methodology & pre-registered rule](docs/search_methodology.md)
- [decision audit](docs/decision_audit.md)
- [design decisions & threats to validity](docs/design_decisions.md)
- [verification](docs/verification.md)
- [Jena audit](docs/jena_audit.md)
- [full search log](docs/search_log.md)
