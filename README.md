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
- [ ] **Task 1:** Reproduce both official Keras baselines (FordA Transformer & Jena Climate LSTM)
- [ ] **Task 2:** Implement and benchmark at least three controlled modifications
- [ ] **Task 3:** Populate benchmark summary tables and figures
- [ ] **Task 4:** Complete reflection answers in the benchmark summary

## Benchmark Summary (Pending Execution)

### Time-Series Classification — FordA (Transformer)

| Variant | Params | Val Acc | Test Acc | Test F1 | Train Time | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Official Baseline | — | — | — | — | — | 4 blocks, 4 heads, `head_size=256`, `ff_dim=4` |

### Time-Series Forecasting — Jena Climate (LSTM)

| Variant | Params | Val MSE (norm) | Val RMSE (°C) | Persistence RMSE (°C) | Train Time | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Official Baseline | — | — | — | — | — | `LSTM(32) -> Dense(1)`, 120 h lookback, +12 h target |

## Documentation

See [`docs/README.md`](docs/README.md) for full engineering documentation:
- [`docs/project_spec.md`](docs/project_spec.md)
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/experiment_plan.md`](docs/experiment_plan.md)
