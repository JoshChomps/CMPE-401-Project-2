# CMPE 401 — Project 2: Time-Series Classification (Transformer) & Forecasting (LSTM)

Benchmark and experiment setup for two Keras time-series workflows: sequence classification on **FordA** using a Transformer model and multi-step weather forecasting on **Jena Climate** using an LSTM model [cite: 5, 7].

## What This Covers

- **Baseline Reproduction (`Task 1`)**: Running both reference time-series setups (FordA Transformer classification and Jena Climate LSTM forecasting) and recording baseline behavior/metrics under `results/metrics/` [cite: 5, 7].
- **Model Improvements & Search (`Task 2`)**: Controlled modifications and ablation/search runs (`scripts/colab_ablation.py`, `results/search/`, `results/forecast_search/`) to test how architecture/training choices affect performance [cite: 5].
- **Data Verification & Audits**: Dataset and pipeline checks (`scripts/verify_forda.py`, `scripts/test_data_pipeline.py`, `docs/jena_audit.md`, `docs/verification.md`, `docs/decision_audit.md`) [cite: 5].
- **Benchmark Summary & Reflection (`Tasks 3–4`)**: Organized results, figures, and answers to the project reflection questions [cite: 5].

## Repo Layout

- `src/classification/` — FordA Transformer classification code [cite: 5, 7]
- `src/forecasting/` — Jena Climate LSTM forecasting code [cite: 5, 7]
- `src/common/` — Shared data/training helpers [cite: 5]
- `scripts/` — Pipeline runners (`run_pipeline.ps1`), resource fetching (`fetch_resources.py`), ablations (`colab_ablation.py`), and checks (`verify_forda.py`, `test_data_pipeline.py`) [cite: 5]
- `notebooks/` — Notebook versions/workflows [cite: 5]
- `results/` — Metrics (`results/metrics/`), search/ablation logs (`results/search/`, `results/forecast_search/`), verification outputs, and figures [cite: 5]
- `docs/` — Architecture, design decisions, experiment plan, search logs, and audit notes [cite: 5]

## Running Things

Set up the environment from `pyproject.toml`:

```bash
uv sync
```

Run checks, resource fetching, or ablations from the repo root:

```bash
uv run python scripts/fetch_resources.py --help
uv run python scripts/verify_forda.py
uv run python scripts/test_data_pipeline.py
uv run python scripts/colab_ablation.py --help
```

## Task 4 Reflection (Needs Your Input)

> TODO (Josh): Replace these placeholders with your actual answers before submitting:
> 1. **Which model did you find easier to understand and why?** (Transformer classification on FordA vs. LSTM forecasting on Jena Climate—what made sense right away, and what was harder to trace [cite: 5, 7]?)
> 2. **What improvement(s) did you try, and what did you learn from it?** (Which modifications you made, what changed in the metrics/runs, and what you took away from the results and checks [cite: 5]?)
