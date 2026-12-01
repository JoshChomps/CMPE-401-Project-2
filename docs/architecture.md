# Architecture & Baseline Diagnostics

## 1. Classification vs. Forecasting Comparison

| Dimension | FordA Classification (Transformer) | Jena Climate Forecasting (LSTM) |
| :--- | :--- | :--- |
| **Problem Type** | Binary time-series classification | Continuous single-target regression (+12 h ahead) |
| **Dataset** | FordA (UCR archive, automotive engine noise) | Jena Climate (Max Planck Institute, 2009–2016) |
| **Verified Size** | Train: `3,601` series (`-1`: `1,846`, `1`: `1,755`); Test: `1,320` series (`-1`: `681`, `1`: `639`); `0` NaNs | `420,551` rows × `15` columns (`01.01.2009 00:10:00` → `01.01.2017 00:00:00`, 10-min cadence); `0` NaNs |
| **Input Tensor** | `(batch, 500, 1)` — univariate 500-step waveform | `(batch, 120, 7)` — 7 meteorological features sampled hourly (`step=6`) over `past=720` rows (120 h) |
| **Target Tensor** | `(batch,)` — integer class `{0, 1}` mapped from `{-1, 1}` | `(batch, 1)` — normalized `T (degC)` at `future=72` rows (+12 h) |
| **Core Mechanism** | Self-attention + `Conv1D` feed-forward blocks + `GlobalAveragePooling1D` | Recurrent `LSTM(32)` hidden state → `Dense(1)` |
| **Loss & Metric** | `sparse_categorical_crossentropy`, `sparse_categorical_accuracy` | `mse` on z-scored temperature (`train std ≈ 8.635 °C`) |

## 2. Pipeline Diagrams

```text
FordA Transformer Classifier:
  Input (B, 500, 1)
    └─► 4× [ MultiHeadAttention(heads=4, key_dim=256) -> Dropout(0.25) -> LayerNorm -> +Res
             -> Conv1D(4, k=1, relu) -> Dropout(0.25) -> Conv1D(1, k=1) -> LayerNorm -> +Res ]
    └─► GlobalAveragePooling1D -> Dense(128, relu) -> Dropout(0.4) -> Dense(2, softmax)

Jena Climate LSTM Forecaster:
  Raw CSV (420,551 × 15) -> 7 selected features -> z-score using first 71.5% (300,693 rows)
    └─► timeseries_dataset_from_array(seq_len=120, sampling_rate=6, offset=792, batch=256)
    └─► Input (B, 120, 7) -> LSTM(32) -> Dense(1)
```

## 3. Verified Baseline Diagnostics & Structural Findings

Empirical checks on the official scripts and datasets identified several subtle behaviors that motivate controlled improvements and rigorous verification:

1. **FordA — 1-Channel `LayerNormalization` Collapse (Verified in Task 1A):**
   - `transformer_encoder` applies `layers.LayerNormalization(epsilon=1e-6)` directly on tensors of shape `(batch, 500, 1)`.
   - Because `LayerNormalization` defaults to `axis=-1` (the channel dimension of size `1`), `(x - mean) / sqrt(var + eps)` evaluates to `0.0` identically across all `500` timesteps (verified empirically: `min = max = abs_max = 0.0` on random `(4, 500, 1)` inputs).
   - Consequently, the normalized residual branch outputs only the learned scalar bias `beta`. On the trained Task 1A baseline (`29,258` params, `58` epochs), probing the first `LayerNormalization` layer yielded `output_std = 4.66e-10` and `max_abs_diff_from_beta = 0.0`. Because FordA series are zero-mean per sequence, `GlobalAveragePooling1D` after residual addition reduces every sample to an identical constant vector, causing the classifier to predict the majority class (`0`) for all `1,320` test samples (`test_accuracy = 0.5159`, `ROC-AUC = 0.5000`, confusion matrix `[[681, 0], [639, 0]]`).

2. **FordA — Absence of Positional Encoding & Random Split Variance:**
   - Self-attention without positional embeddings and `GlobalAveragePooling1D` is permutation-equivariant over time steps, so temporal order is not explicitly encoded.
   - The official script shuffles `x_train` with an unseeded `np.random.permutation` before `validation_split=0.2`, making validation loss and early-stopping checkpoints non-deterministic across runs unless seeded.

3. **Jena Climate — Wind Velocity Sentinel Anomalies (Verified):**
   - While there are `0` `NaN` entries, `wv (m/s)` contains `18` rows equal to `-9999.0` and `max. wv (m/s)` contains `20` rows equal to `-9999.0`.
   - Because `wv (m/s)` is one of the 7 selected input features, `-9999.0` distorts the training mean/standard deviation and injects extreme z-score spikes into sliding windows unless cleaned prior to normalization.

4. **Jena Climate — Evaluation & Split Limitations (Verified in Task 1B):**
   - The official example optimizes and reports MSE only in standardized units (`T (degC)` training std `≈ 8.635 °C`, so `1.0` normalized RMSE `≈ 8.635 °C`), rather than physical `°C` error (`MAE`, `RMSE`).
   - It uses only a train/validation split (`300,693` train rows / `119,858` val rows -> `118,352` validation windows) without an untouched chronological test split, trains with `shuffle=False` (Keras logs a warning ignoring `shuffle=True` on `tf.data.Dataset`), and omits trivial persistence / diurnal naive baselines.
   - In Task 1B (`5,153` params, `10` epochs), the baseline reached `val_mse_norm = 0.12099` (`RMSE = 3.004 °C`, `MAE = 2.356 °C`), outperforming the 13h persistence baseline (`RMSE = 5.664 °C`, `MAE = 4.394 °C`) and the 24h diurnal-naive baseline (`RMSE = 3.382 °C`, `MAE = 2.591 °C`), while still steadily decreasing at Epoch 10.
