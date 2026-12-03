# Time Series Modelling Benchmark: Classification (Transformer) & Forecasting (LSTM)

**CMPE 401 — Instructor-defined Project 2**

A structured, reproducible benchmark of two official Keras time-series examples:
1. **Time-series classification (Transformer encoder)** on the **FordA** automotive engine-noise dataset.
2. **Time-series forecasting (LSTM)** on the **Jena Climate** weather dataset.

**Headline result (Task 2, FordA Transformer).** The official example does not learn in current
Keras (test accuracy `0.516` = majority class). A validation-only, multi-seed search over 27 controlled
modifications produced a 107k-parameter Transformer with **test accuracy `0.968 ± 0.003`** (5 seeds;
`0.973` as a 5-seed vote), above the classical log-spectrum baseline (`0.902`) and in the range of
published FordA results. Every decision was made on validation data only, and label-shuffle,
leakage and determinism controls all pass.

## Repository Layout

```text
.
├── docs/                          # Spec, architecture & diagnostics, methodology, search logs
├── reference/keras_official/      # Official Keras example scripts and notebooks
├── results/
│   ├── figures/                   # Task 1 figures; search/ (FordA) and forecast_search/ (Jena)
│   ├── metrics/                   # Task 1 baseline metrics (JSON)
│   ├── search/                    # FordA search: state.json, leaderboard, controls, final table
│   └── forecast_search/           # Jena search: baselines, state, final table
├── scripts/
│   ├── fetch_resources.py         # Idempotent downloader for official scripts & datasets
│   └── run_pipeline.ps1           # Resumable Task 2 pipeline (search -> controls -> final)
├── src/
│   ├── common/                    # Seeding, timing, plotting, generic greedy search
│   ├── classification/            # FordA: baseline, engine, search, controls, final, report
│   └── forecasting/               # Jena: baseline, engine, search, report/final
├── pyproject.toml
└── README.md
```

## Quickstart Setup

### 1. Environment (Python 3.12 + GPU via PyTorch Keras backend)

```powershell
uv venv --python 3.12
uv pip install --link-mode=copy --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --link-mode=copy --python .venv/Scripts/python.exe keras tensorflow numpy pandas matplotlib seaborn scikit-learn scipy ipykernel nbformat
```

Set `KERAS_BACKEND=torch` to run Keras 3 on the local CUDA GPU (tested on an NVIDIA GeForce RTX 4060
Laptop GPU, `torch 2.14.1+cu126`, `keras 3.15.1`).

### 2. Fetch official scripts & datasets

```powershell
.venv/Scripts/python.exe scripts/fetch_resources.py
```

### 3. Reproduce

```powershell
.venv/Scripts/python.exe -m src.classification.baseline
```

```powershell
.venv/Scripts/python.exe -m src.forecasting.baseline
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1
```

The pipeline caches every finished `(config, seed)` run in `results/*/runs/` (git-ignored), so it
resumes where it stopped: FordA search → controls → 5-seed final test evaluation → Jena search → Jena final.

## Project Checklist

- [x] Repository scaffold, reproducible resource fetcher, and CUDA environment verified
- [x] **Task 1:** Reproduce both official Keras baselines (FordA Transformer & Jena Climate LSTM)
- [x] **Task 2:** Controlled modifications to the FordA Transformer (27 stages, 8 adopted, 5-seed test evaluation)
- [x] **Task 3:** Benchmark summary tables and figures (FordA)
- [x] **Task 4:** Reflection answers
- [ ] **Track B (extra):** Jena Climate LSTM search (engine, leak-free protocol and baselines done; search running)

---

## Task 1 — Baseline Reproduction

### FordA Transformer (classification)

| Variant | Params | Val Acc | Test Acc | Macro-F1 | ROC-AUC | Train Time | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Official baseline (`src/classification/baseline.py`) | 29,258 | 0.5160 | 0.5159 | 0.3403 | 0.5000 | 1107.0 s (58 ep) | Predicts the majority class for all 1,320 test series |

**Observation.** `LayerNormalization` is applied to tensors with a single channel, so `(x − mean)/std`
is identically `0` (verified under both the torch and TensorFlow backends). Each encoder block therefore
outputs `x + constant`, and global average pooling of a z-normalized series is ≈ 0 for every sample.
The model cannot see its input. Details: [`docs/architecture.md`](docs/architecture.md) §3–4.

**Why does keras.io report ~85%?** The page's results were produced by an earlier version that pooled with
`data_format="channels_first"`, which averages the size-1 channel axis instead of time and hands the
MLP head the whole raw series. We reproduced that version as a control:

| Control | Params | Test Acc |
| :--- | ---: | :---: |
| Page version (`channels_first` pooling) | 93,130 | 0.845 |
| Same, with the Transformer encoder removed | 64,386 | **0.870** |

The parameter count matches the page exactly, and removing the encoder *improves* accuracy: the
published number measures the MLP head, not attention.

- Figures: [`task1_forda_baseline_curves.png`](results/figures/task1_forda_baseline_curves.png), [`task1_forda_baseline_cm.png`](results/figures/task1_forda_baseline_cm.png) · Metrics: [`task1_forda_baseline.json`](results/metrics/task1_forda_baseline.json)

### Jena Climate LSTM (forecasting)

| Variant | Params | Val MSE (norm) | Val RMSE (°C) | Val MAE (°C) | Persistence RMSE (°C) | 24h Diurnal RMSE (°C) | Train Time | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Official baseline (`src/forecasting/baseline.py`) | 5,153 | 0.12099 | 3.004 | 2.356 | 5.664 | 3.382 | 426.4 s (10 ep) | `LSTM(32) → Dense(1)`, 120 h lookback, +12 h target; still improving at epoch 10 |

**Observation.** The LSTM beats persistence and the 24 h diurnal naive forecast, but the example has no
test split, reports only normalized MSE, and its validation period contains 18 wind-speed rows equal to
`-9999` (all on 13 Jul 2015), which are never cleaned.

- Figures: [`task1_jena_baseline_loss.png`](results/figures/task1_jena_baseline_loss.png), [`task1_jena_baseline_predictions.png`](results/figures/task1_jena_baseline_predictions.png) · Metrics: [`task1_jena_baseline.json`](results/metrics/task1_jena_baseline.json)

---

## Task 2 — Improving the FordA Transformer

### Method

A **validation-only greedy coordinate search**: each stage changes one design axis around the current
best model; options near the best are re-run on 3–5 seeds (each seed is a new initialization *and* a new
train/validation split); a change is adopted only if its multi-seed mean beats the incumbent. Three rounds:
a full pass over 17 axes, a re-test of early axes under the repaired model plus an Occam parsimony step,
and a round of spectral tokenizers motivated by our controls. The test set was never read by the search
code. Full protocol and red-team checklist: [`docs/search_methodology.md`](docs/search_methodology.md);
every option tried, with per-seed numbers: [`docs/search_log.md`](docs/search_log.md).

### Results (5 seeds per milestone, test set of 1,320 series)

| Milestone | Modification adopted | Why (theory / evidence) | Params | Val acc | **Test acc** | ROC-AUC | McNemar p vs prev |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: |
| Baseline | Official Keras example | 1-channel LayerNorm ≡ 0 | 29,258 | 0.507 | 0.516 ± 0.000 | 0.495 | — |
| M1 | Patch tokens `Conv1D(32, k=32, s=16)` | Pointwise tokens + mean pooling only see the bag of values (value-histogram control = chance) | 543,922 | 0.610 | 0.606 ± 0.004 | 0.648 | 4e-7 |
| M2 | **Post-norm** residual layout | Official layout never normalizes the residual stream; training stalls (factor diagnostic) | 543,922 | 0.929 | 0.939 ± 0.001 | 0.981 | 2e-100 |
| M3 | 1 encoder block (was 4) | Depth overfits 2,880 training series | 140,134 | 0.934 | 0.941 ± 0.006 | 0.981 | 0.25 |
| M4 | `d_model` 32 → 128 | Wider token features | 550,150 | 0.937 | 0.941 ± 0.002 | 0.982 | 0.022 |
| M5 | 300 epochs, patience 30 | Official patience 10 stopped still-improving runs | 550,150 | 0.941 | 0.944 ± 0.002 | 0.983 | 0.25 |
| M6 | Head size 256 → 32 (Occam) | Statistically tied; 6× fewer parameters | 88,710 | 0.941 | 0.944 ± 0.003 | 0.983 | 0.79 |
| M7 | **Waveform + STFT spectral tokens** | Class signal is spectral: log-\|FFT\| + logistic regression scores 0.903 on validation | 107,432 | 0.962 | 0.962 ± 0.004 | 0.990 | 0.0095 |
| M8 | Random time-shift augmentation | Label-preserving for a stationary spectral signal | 107,432 | 0.966 | **0.968 ± 0.003** | **0.992** | 0.47 |

McNemar tests compare seed-42 test predictions of consecutive milestones. The large, significant gains
come from three changes: tokenization (M1), normalization layout (M2) and spectral tokens (M7). The
others are individually small but were confirmed on validation across seeds. Validation and test
accuracy agree closely at every milestone, so the 27-stage search shows no sign of overfitting the
validation split.

![Final milestones](results/figures/search/final_milestones.png)

![Search progress](results/figures/search/search_progress.png)

More figures: [per-stage sensitivity](results/figures/search/stage_sensitivity.png) ·
[accuracy vs. size/cost](results/figures/search/efficiency.png) ·
[final training curves](results/figures/search/final_curves.png) ·
[final confusion matrix](results/figures/search/final_cm.png) ·
tables: [`final_table.md`](results/search/final_table.md), [`leaderboard.csv`](results/search/leaderboard.csv)

**Final model (M8):** input `(500, 1)` → time-shift augmentation (training only) → per frame (32 samples,
stride 16, 30 frames): linear waveform patch embedding ‖ layer-normalized log-magnitude STFT → `Dense(128)`
→ 1 post-norm encoder block (4 heads × key_dim 32, `ff_dim=4`, dropout 0.25) → global average pooling →
`Dense(128, relu)` → `Dense(2, softmax)`; Adam 1e-4, batch 64, up to 300 epochs with early stopping (patience 30).

### What did *not* help (validation, multi-seed)

Positional encodings (sinusoidal and learned both hurt: the class signal is shift-invariant), more heads,
wider feed-forward blocks, depth > 1, max/mixed pooling, dropout, learning rates 3e-4 and 1e-3, LR schedules,
AdamW, batch size, label smoothing, CNN stems (no better at 1.5–2× the parameters), and amplitude
scale/jitter augmentation. With spectral tokens, jitter **collapsed** training to chance: white noise lifts the
floor of low-energy frequency bins, the log compresses that into a large shift, and the model never sees that
floor at evaluation. Whether an augmentation preserves the label depends on the representation.

### Legitimacy controls ([`results/search/controls.json`](results/search/controls.json))

| Check | Result |
| :--- | :--- |
| Train/test leakage (nearest-neighbour scan) | 0 exact, 0 near duplicates |
| Label shuffle (final model trained on permuted labels) | val 0.481 / test 0.488 (chance) |
| Determinism (same config and seed trained twice) | 100% identical test predictions |
| Data pipeline sanity: 1-NN Euclidean | 0.663 (in line with the UCR-reported ~0.665) |
| Classical spectral baseline: log-\|FFT\| + logistic regression | 0.902 |
| Permutation-invariant ceiling: value-histogram classifier | 0.514 (chance) |

### Independent verification ([`docs/verification.md`](docs/verification.md))

A second layer of checks re-implements everything with different code paths from the pipeline:
[`scripts/verify_forda.py`](scripts/verify_forda.py) re-parses the raw data, recomputes all 45 test
accuracies, means, votes and exact McNemar p-values from stored predictions, cross-checks every README
number, and tests for **time-shifted window overlap** between TEST and TRAIN against a phase-randomized
surrogate null (**19/19 checks pass**). [`scripts/reimpl_torch.py`](scripts/reimpl_torch.py) rebuilds the
final model in pure PyTorch (same 107,432 parameters) to confirm the headline accuracy without Keras.

---

## Task 3 — Benchmark Summary (FordA test accuracy)

| Model | Params | Test Acc | Source |
| :--- | ---: | :---: | :--- |
| Official Keras Transformer (current) | 29,258 | 0.516 | ours, 5 seeds |
| 1-NN Euclidean | — | 0.663 | ours |
| keras.io page version (`channels_first` pooling) | 93,130 | 0.845 | ours, seed 42 |
| Page version with encoder removed (MLP on raw series) | 64,386 | 0.870 | ours, seed 42 |
| Log-\|FFT\| + logistic regression | — | 0.902 | ours |
| FCN / ResNet | — | 0.904 / 0.920 | Fawaz et al. 2019 (dl-4-tsc, 10 runs) |
| InceptionTime / HIVE-COTE | — | 0.961 / 0.964 | published UCR results |
| **Ours: spectral-token Transformer (M8)** | **107,432** | **0.968 ± 0.003** (vote 0.973) | ours, 5 seeds |

Published numbers come from other protocols (e.g. training on all 3,601 TRAIN series, whereas we hold out
20% for validation) and are context, not a controlled comparison.

## Track B (extra) — Jena Climate LSTM

A second, leak-free search is in progress: chronological 70/15/15 train/val/test split, normalization from
the training period only, sentinel cleaning, and 15 stages (time features, window shuffling, residual
"delta" target, schedules, lookback, GRU/LSTM, width, stacking, bidirectionality, loss). Naive references on
the same test windows: persistence `4.24 °C`, 24 h diurnal `2.51 °C`, **ridge regression `2.12 °C` MAE**.
A useful LSTM has to beat the linear model, which the official example never checks. Results will be
added to `docs/search_log_jena.md` when the search completes.

---

## Task 4 — Reflection

**Which model did you find easier to understand, and why?**
The LSTM. Its input (120 hourly steps × 7 weather variables) and output (temperature about 12–13 h later, in °C)
map directly onto physical quantities, it has one recurrent layer and a linear head, and it behaves as expected
out of the box: it trains and it beats naive forecasts. The Transformer looks simpler on paper (a short encoder
block), but its behaviour depends on details that are easy to miss: which axis `LayerNormalization` normalizes,
whether the residual stream is ever normalized, which axis is pooled, and what a token *is*. The official
example's ~85% turned out to come from a pooling-axis quirk that bypassed the encoder entirely, and its current
version cannot learn at all. Understanding the Transformer meant checking tensor shapes and running controls,
not just reading the code.

**What improvement did you try, and what did you learn from it?**
We ran 27 controlled modifications on the FordA Transformer and adopted 8, taking test accuracy from 0.516 to
0.968 with 107k parameters. Three lessons stand out:

1. **Representation and optimisation matter more than capacity.** The biggest gains came from what a token is
   (patches, then waveform + spectrum) and from normalizing the residual stream (post-norm: 0.61 → 0.94). Heads,
   width, depth, dropout and optimisers were statistical ties, and the final model is *smaller* than the
   intermediate ones.
2. **Controls point to the right modification.** A one-line log-spectrum + logistic regression baseline scored
   0.903 on validation, which said the class signal is spectral. Building that into the tokenizer produced the largest late gain,
   and it explained why positional encodings hurt.
3. **Rigor changes conclusions.** Single-seed differences of 1–2 points were usually noise (validation SE ≈ 1 pp),
   so we confirmed on 5 seeds and selected on validation only. A naive greedy search would also have mis-ordered
   the fixes: the tokenizer stage ran while the official norm layout still blocked training, so we re-tested it
   in a second round.

---

## Documentation

See [`docs/README.md`](docs/README.md):
- [`docs/project_spec.md`](docs/project_spec.md): task breakdown
- [`docs/architecture.md`](docs/architecture.md): classification vs. forecasting, verified diagnostics, factor diagnostic
- [`docs/experiment_plan.md`](docs/experiment_plan.md): original plan
- [`docs/search_methodology.md`](docs/search_methodology.md): Task 2 protocol and red-team checklist
- [`docs/search_log.md`](docs/search_log.md): every FordA stage, option and seed
