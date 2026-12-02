# Time Series Modelling Benchmark: Classification (Transformer) & Forecasting (LSTM)

**CMPE 401 — Instructor-defined Project 2**

A structured, reproducible benchmark comparing two deep learning paradigms for sequence data:
1. **Time-Series Classification (Transformer Encoder)** on the **FordA** automotive engine sensor dataset.
2. **Time-Series Forecasting (LSTM)** on the **Jena Climate** meteorological dataset.

## Repository Layout

```text
.
├── docs/                          # Engineering specifications, architecture, and experiment plan
├── notebooks/                     # Interactive analysis and visualization notebooks
├── reference/keras_official/      # Official Keras baseline scripts and notebooks
├── results/
│   ├── figures/                   # Training curves, confusion matrices, forecast plots
│   └── metrics/                   # Structured JSON/CSV benchmark metrics
├── scripts/
│   └── fetch_resources.py         # Idempotent downloader for official scripts & datasets
├── src/
│   ├── common/                    # Shared seeding, metrics, and GPU/backend utilities
│   ├── classification/            # FordA Transformer baseline & controlled variants
│   └── forecasting/               # Jena Climate LSTM baseline & controlled variants
├── pyproject.toml                 # Python 3.12 dependency specification
└── README.md
```

## Quickstart Setup

### 1. Environment (Python 3.12 + GPU via PyTorch Keras Backend)

```powershell
uv venv --python 3.12
uv pip install --link-mode=copy --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --link-mode=copy --python .venv/Scripts/python.exe keras tensorflow numpy pandas matplotlib seaborn scikit-learn scipy ipykernel nbformat
```

Set `KERAS_BACKEND=torch` before running experiments to execute Keras 3 models on the local CUDA GPU (tested on NVIDIA GeForce RTX 4060 Laptop GPU, `torch 2.14.1+cu126`, `keras 3.15.1`).

### 2. Fetch Official Scripts & Datasets

```powershell
.venv/Scripts/python.exe scripts/fetch_resources.py
```

This populates `reference/keras_official/` and downloads FordA (`data/ford_a/`) and Jena Climate (`data/jena_climate/`).

## Project Checklist

- [x] Repository scaffold, reproducible resource fetcher, and CUDA environment verified
- [x] **Task 1:** Reproduce both official Keras baselines (FordA Transformer & Jena Climate LSTM)
- [x] **Task 2:** Implement and benchmark at least three controlled modifications (FordA search complete, 3 rounds / 27 stages; final 5-seed test evaluation pending)
- [ ] **Track B (extra):** Jena Climate LSTM search (engine, protocol and baselines ready; search pending)
- [ ] **Task 3:** Populate benchmark summary tables and figures
- [ ] **Task 4:** Complete reflection answers in the benchmark summary

## Benchmark Summary (Task 1 Baselines Recorded)

### Time-Series Classification — FordA (Transformer)

Run via `KERAS_BACKEND=torch .venv/Scripts/python.exe -m src.classification.baseline`.

| Variant | Params | Val Acc | Test Acc | Macro-F1 | ROC-AUC | Train Time | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Official Baseline (`src/classification/baseline.py`) | 29,258 | 0.5160 | 0.5159 | 0.3403 | 0.5000 | 1107.0 s (58 ep) | 4 blocks, 4 heads, `head_size=256`, `ff_dim=4`; collapses to majority class (`681/1320`) due to 1-channel `LayerNormalization` |

- Figures: [`results/figures/task1_forda_baseline_curves.png`](results/figures/task1_forda_baseline_curves.png), [`results/figures/task1_forda_baseline_cm.png`](results/figures/task1_forda_baseline_cm.png)
- Metrics JSON: [`results/metrics/task1_forda_baseline.json`](results/metrics/task1_forda_baseline.json)

### Time-Series Forecasting — Jena Climate (LSTM)

Run via `KERAS_BACKEND=torch .venv/Scripts/python.exe -m src.forecasting.baseline`.

| Variant | Params | Val MSE (norm) | Val RMSE (°C) | Val MAE (°C) | Persistence RMSE (°C) | 24h Diurnal RMSE (°C) | Train Time | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Official Baseline (`src/forecasting/baseline.py`) | 5,153 | 0.12099 | 3.004 | 2.356 | 5.664 | 3.382 | 426.4 s (10 ep) | `LSTM(32) -> Dense(1)`, 120 h lookback, +12 h target; still improving at Epoch 10 |

- Figures: [`results/figures/task1_jena_baseline_loss.png`](results/figures/task1_jena_baseline_loss.png), [`results/figures/task1_jena_baseline_predictions.png`](results/figures/task1_jena_baseline_predictions.png)
- Metrics JSON: [`results/metrics/task1_jena_baseline.json`](results/metrics/task1_jena_baseline.json)

## Task 2 — FordA Transformer: Controlled Modifications (status: search complete)

A validation-only greedy coordinate search (one design axis per stage, finalists confirmed
on 3–5 seeds, each seed a different train/val split; test set never used for selection).
Protocol and red-team checklist: [`docs/search_methodology.md`](docs/search_methodology.md);
every stage's numbers: [`docs/search_log.md`](docs/search_log.md).

Adopted modifications (validation accuracy, multi-seed mean; **test results pending the final 5-seed evaluation**):

| Step | Modification | Why (theory) | Val acc | Params |
| :--- | :--- | :--- | :---: | ---: |
| Baseline | Official Keras example | 1-channel LayerNorm ≡ 0 → encoder outputs `x + const`; GAP of z-normalized series ≈ 0 | 0.517 | 29,258 |
| S01 | Patch tokens (`Conv1D(32, k=32, s=16)`) | Pointwise tokens + GAP are permutation-invariant (value-histogram control = chance) | 0.620 | 543,922 |
| S03 | Post-norm residual layout | Official layout never normalizes the residual stream → optimisation stalls (factor diagnostic) | 0.924 | 543,922 |
| S07 | 1 encoder block (was 4) | Deeper stacks overfit 2,880 training series | 0.930 | 140,134 |
| S08 | `d_model` 32 → 128 | Wider token features | 0.935 | 550,150 |
| S17 | 300 epochs / patience 30 | Official patience 10 stopped still-improving runs | 0.940 | 550,150 |
| R2 | Head size 256 → 32 (Occam) | Statistically tied, 6× fewer parameters | 0.941 | 88,710 |
| R3 | Waveform + STFT spectral tokens | FFT + logistic regression = 0.902 test: the class signal is spectral | 0.962 | 107,432 |
| R3 | Random time-shift augmentation | Shift is label-preserving for a stationary spectral signal | **0.966** | 107,432 |

![Search progress](results/figures/search/search_progress.png)

Legitimacy controls already run ([`results/search/controls.json`](results/search/controls.json)):
no train/test duplicates; 1-NN Euclidean `0.663` (close to the UCR-reported value);
log-|FFT| + logistic regression `0.902`; value-histogram classifier `0.514` (chance).
Pending: label-shuffle, determinism, and the pre-2024 `channels_first` page-version reproduction.

### Resume / reproduce

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1
```

Finished runs are cached per `(config, seed)` in `results/*/runs/` (git-ignored), so the
pipeline resumes where it stopped: FordA controls → 5-seed final test evaluation → Jena search → Jena final.

## Documentation

See [`docs/README.md`](docs/README.md) for full engineering documentation:
- [`docs/project_spec.md`](docs/project_spec.md)
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/experiment_plan.md`](docs/experiment_plan.md)
- [`docs/search_methodology.md`](docs/search_methodology.md)
- [`docs/search_log.md`](docs/search_log.md)
