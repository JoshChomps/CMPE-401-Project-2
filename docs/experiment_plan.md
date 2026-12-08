# Experiment Plan

This plan covers the required CMPE 401 tasks (Tasks 1–4) plus optional high-rigor verification experiments.

> **Status (final).** This is the plan written before the experiments. Done: Phase 1; Phase 2 Track A (as a
> 28-stage greedy search, see `search_methodology.md`; planned change A2, positional encoding, was tested and rejected); Phase 3
> items 1, 3 and 4. Dropped as out of scope: Track B (Jena improvements; the Jena work became a protocol
> audit, `jena_audit.md`) and Phase 3 item 2 (cross-architecture parity study). The plan's change IDs (A1–A3,
> B1–B3) are not the milestone names M1–M8 used in the README.

## Phase 1: Baseline Reproduction (Task 1)

1. **FordA Transformer Classification Baseline**
   - Script: exact logic from `reference/keras_official/timeseries_classification_transformer.py` (fixed seed for reproducibility).
   - Configuration: `head_size=256`, `num_heads=4`, `ff_dim=4`, `num_transformer_blocks=4`, `mlp_units=[128]`, `dropout=0.25`, `mlp_dropout=0.4`, `lr=1e-4`, `batch_size=64`, `epochs=150`, `EarlyStopping(patience=10, restore_best_weights=True)`.
   - Record: parameter count, epoch count stopped, train/val/test accuracy, ROC-AUC / F1, wall-clock time, training curves, confusion matrix.

2. **Jena Climate LSTM Forecasting Baseline**
   - Script: exact logic from `reference/keras_official/timeseries_weather_forecasting.py`.
   - Configuration: 7 selected features (`p`, `T`, `VPmax`, `VPdef`, `sh`, `rho`, `wv`), `past=720` (120 h), `step=6` (1 h sampling, sequence length `120`), `future=72` (the example says +12 h; the label is actually 13 h after the last input, see `jena_audit.md`), `LSTM(32) -> Dense(1)`, `lr=1e-3`, `batch_size=256`, `epochs=10`, `EarlyStopping(patience=5)`.
   - Record: parameter count, train/val MSE, MAE & RMSE in both normalized units and physical degrees Celsius (`°C`), wall-clock time, loss curves, and sample forecast plots.

## Phase 2: Controlled Improvements (Task 2 — Minimum 3 Modifications)

Every modification isolates one controlled change relative to its baseline (or builds sequentially with each step benchmarked independently):

### Track A — FordA Transformer Improvements (Targeting Verified Bottlenecks)
- **A1 (Fix 1-channel LayerNorm / Feature Embedding):** Project the 1D scalar input (`channels=1`) to a `d_model`-dimensional embedding (`Conv1D(d_model, kernel_size=1)`) before the Transformer encoder blocks so `LayerNormalization(axis=-1)` normalizes across a genuine feature vector rather than a single scalar channel.
- **A2 (Positional Encoding):** Add learned or sinusoidal positional encodings so self-attention can distinguish temporal order (baseline attention is permutation-equivariant without positional information).
- **A3 (Architecture & Regularization Tuning):** Vary encoder depth (`num_transformer_blocks`), attention capacity (`num_heads`, `head_size`), feed-forward width (`ff_dim`), and dropout (`dropout`, `mlp_dropout`) or add a learning-rate schedule (`CosineDecay` / `ReduceLROnPlateau`).

### Track B — Jena Climate LSTM Improvements (Optional / Comparison)
- **B1 (Data Hygiene):** Clean `-9999.0` wind velocity sentinel values prior to computing normalization statistics.
- **B2 (Temporal Feature Engineering & Shuffling):** Add cyclical time-of-day and day-of-year encodings (`sin`/`cos`) and enable window shuffling on the training dataset.
- **B3 (Sequence Architecture):** Compare stacked `LSTM(64, return_sequences=True) -> LSTM(32)`, larger hidden state, or longer/shorter lookback windows (`past` = 3 days vs. 5 days vs. 7 days).

## Phase 3: Advanced Verification & Extra-Credit Extensions

1. **Non-Trivial Naive Forecasting Benchmarks (Jena Climate):**
   - Compare the LSTM against a **Persistence Baseline** ($\hat{y}(t+13\text{h}) = T(t)$) and a **24 h Diurnal Naive Baseline** ($\hat{y}(t+13\text{h}) = T(t-11\text{h})$, the temperature 24 h before the target) on an unseen chronological **holdout test split** (e.g., 70% train / 15% val / 15% test).
2. **Cross-Architecture Parity Study:**
   - Benchmark a lightweight LSTM/GRU on FordA and a Causal/Encoder Transformer on Jena Climate to test whether self-attention or recurrence better fits each inductive bias under matched parameter budgets.
3. **Multi-Seed Statistical Verification:**
   - Run 3–5 random seeds per configuration, reporting `mean ± std` and paired significance tests (e.g., McNemar's test on FordA test predictions; paired t-test / Diebold-Mariano-style error comparison on Jena forecasts).
4. **Compute & Efficiency Frontier:**
   - Log trainable parameters, GPU training time per epoch, and inference latency (`ms/sample`) alongside accuracy/RMSE to plot the accuracy-vs-compute Pareto frontier.
