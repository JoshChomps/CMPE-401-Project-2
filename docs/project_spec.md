# Project Specification (CMPE 401 Project 2)

## 1. Title & Scope

**Understand, Organize Time Series Modelling Benchmark for Classification and Forecasting**

This project benchmarks, reproduces, analyzes, and improves two official Keras time-series deep learning examples:

1. **Time-Series Classification (Transformer)** on the **FordA** automotive engine sensor dataset.
2. **Time-Series Forecasting (LSTM)** on the **Jena Climate** weather dataset.

## 2. Learning Objectives

1. Distinguish between time-series classification and time-series forecasting.
2. Contrast Transformer-based and LSTM-based sequence architectures.
3. Reproduce and execute both official Keras examples cleanly.
4. Explain dataset structure, model inputs/outputs, training loops, and evaluation metrics.
5. Perform controlled benchmarks by varying hyperparameters or architectural choices.
6. Implement at least three meaningful improvements to one of the two baselines.
7. Present results, comparisons, and reflections in a clean repository with a structured `README.md`.

## 3. Official Resources

| Task | Dataset | Official Keras Page | Official Reference File (Local) |
| :--- | :--- | :--- | :--- |
| Classification (Transformer) | FordA (UCR Archive) | [timeseries_classification_transformer](https://keras.io/examples/timeseries/timeseries_classification_transformer/) | `reference/keras_official/timeseries_classification_transformer.py` |
| Forecasting (LSTM) | Jena Climate (2009–2016) | [timeseries_weather_forecasting](https://keras.io/examples/timeseries/timeseries_weather_forecasting/) | `reference/keras_official/timeseries_weather_forecasting.py` |

Local copies of both `.py` scripts and `.ipynb` notebooks are fetched reproducibly via `scripts/fetch_resources.py`.

## 4. Required Project Tasks

### Task 1 — Reproduce the Baseline
For **both** provided examples:
- Execute the code end-to-end successfully.
- Train the baseline models and save checkpoints/metrics.
- Record training dynamics, validation behavior, test/evaluation metrics, and observations.

### Task 2 — Improvement Task
Choose **at least one** of the two baselines and apply **at least three meaningful modifications** under controlled experimental conditions. Example axes include:
- Transformer: number of encoder blocks, attention head size (`key_dim`), number of heads, dropout rates, feed-forward dimension, positional encoding, or normalization layout.
- LSTM: hidden state size, stacked LSTM layers, input sequence length / history window, learning rate, or batch size.

### Task 3 — Benchmark / README Organization
Organize baselines, controlled variations, metrics, figures, and architectural reflections into a clear benchmark-style `README.md` backed by `docs/`.

### Task 4 — Required Reflection Questions
Provide clear, evidence-backed answers in the summary:
1. *Which model did you find easier to understand and why?*
2. *What improvement did you try, and what did you learn from it?*
