# Project Specification (CMPE 401 Project 2)

A paraphrased summary of the instructor's handout (not committed: course material). Where this summary
adds detail the handout does not ask for, it is marked *(our addition)*.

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
6. Make a reasonable improvement to one of the two baselines (Task 2 asks for at least three meaningful modifications).
7. Organize results and baselines into a clean README-style project on GitHub.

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
- Train the provided baseline models.
- Record the observations. *(Our addition: training curves, validation behaviour and test/evaluation metrics.)*

### Task 2 — Improvement Task
Choose **one** of the two baselines and make **at least three meaningful modifications**. The handout's examples:
- Transformer: number of Transformer blocks, attention head size or number of heads, dropout.
- LSTM: hidden size, stacking two LSTM layers, input sequence length.
- Either: different batch sizes or learning rates.

*(Our addition: every modification is tested under controlled, validation-only conditions; see `search_methodology.md`.)*

### Task 3 — Benchmark / README Organization
Organize the project and its reflection into a structured, benchmark-style summary (here: `README.md`, backed by `docs/`).

### Task 4 — Required Reflection Questions
Answer both questions in the summary:
1. *Which model did you find easier to understand and why?*
2. *What improvement did you try, and what did you learn from it?*
