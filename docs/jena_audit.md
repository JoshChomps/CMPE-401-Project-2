# Jena Climate LSTM — Protocol Audit

Task 2 asks for one improved baseline; that is the FordA Transformer. For the Jena LSTM we audited the
official example's evaluation protocol, rebuilt it leak-free, and measured the official model and simple
references under it. The §3 table is reproduced by `python -m src.forecasting.report` (cached runs are reused).

## 1. Problems in the official protocol

| Issue | Evidence | Consequence |
| :--- | :--- | :--- |
| No test split | Data split 71.5% train / 28.5% validation; early stopping and reporting both use validation | Reported numbers are selection-biased |
| Train-to-val label boundary leakage | Official script slices `y_train = features.iloc[past+future : past+future+train_split]`, extending 78 rows into `val_data` | 78 training windows use targets from the validation period (`engine.py` keeps windows strictly inside each split) |
| Only normalized MSE reported | `1.0` normalized RMSE ≈ 8.6 °C | Hard to interpret physically |
| Uncleaned `-9999` wind-speed sentinels | 18 rows, 13 Jul 2015 09:10–12:00, all in the **validation** period | Training statistics are clean, but validation windows carry z-scores near −10⁴; a ridge regression on uncleaned windows scores **33.3 °C** validation RMSE |
| No linear reference | Only persistence/diurnal naive forecasts are compared | Cannot tell whether the LSTM learns more than a linear map |
| Irregular timestamps (found by `scripts/test_data_pipeline.py`) | 7 irregular steps: 5 gaps (largest **74 h**, in the test period) and 2 **backward** jumps (a day recorded twice in 2010; 30 h in 2014). Windows are built by row offset, so 1.3% of windows per split span an irregularity; 78 test windows actually forecast 87 h ahead, and 390 training windows have a label *before* their last input | Measured impact on reported MAE ≤ 0.013 °C (persistence and ridge, all vs regular-only windows), far below every difference we interpret. Fix: keep only windows whose timestamps span exactly 132 h (`t[label] − t[s] = 792 × 10 min`). **Fixed in protocol v2** (see §2): such windows are dropped and the run hash is versioned |
| Horizon stated as "+12 h" | Label row is `s + past + future`, last input row `s + past − step` | The actual gap is 78 rows = **13 h** (we keep the official definition and state it) |

## 2. Leak-free protocol (`src/forecasting/engine.py`)

Chronological 70 / 15 / 15 train / validation / test split; normalization statistics from the training
period only; windows built inside each split so none crosses a boundary; **protocol v2:** every step from
a window's first input row to its label row must be exactly 10 minutes, which drops the 1.3% of windows
that span one of the 7 timestamp irregularities (3,960 train, 792 validation, 792 test windows).
**Protocol v3:** training batches are fed in chronological order, as in the official `tf.data` pipeline, unless a
run sets `shuffle`. Up to v2, `model.fit` shuffled the order of our `PyDataset` batches every epoch (Keras'
default `shuffle=True`), so the "official" LSTM was partly shuffled and scored 2.04 °C test MAE. The
protocol version is part of each run's hash, so runs from different versions never mix; MAE and RMSE in °C; selection on
validation MAE only; test reported.

## 3. References and the official model under this protocol

| Forecaster | Protocol | Val MAE (°C) | Val RMSE | **Test MAE (°C)** | Test RMSE | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Persistence (last observed T) | v3 | 4.544 | 5.833 | 4.246 | 5.460 | v1: 4.554 / 4.236 |
| 24 h diurnal naive | v3 | 2.613 | 3.431 | 2.509 | 3.264 | T exactly 24 h before the target |
| Ridge regression on the 120 × 7 window | v3 | 2.174 | 2.824 | **2.118** | 2.706 | sentinels cleaned; v1: 2.187 / 2.120 |
| Official `LSTM(32)`, 10 epochs, chronological batches | v3 | 2.419 | 3.086 | **2.383** | 3.030 | seeds 42–44 (2.387 / 2.402 / 2.361); all 3 seeds ran the full 10 epochs |
| Same, training windows shuffled every epoch | v3 | 2.141 | 2.763 | **2.027** | 2.570 | seeds 42–44 (2.032 / 2.041 / 2.009); early stopping at epoch 6–7 |

The references do not depend on training order, so v2 → v3 leaves them unchanged (v1 → v2 moved them by ≤ 0.013 °C). Trained as the official example trains it, in chronological order, the official LSTM (`clean_wv=False`) is **0.265 °C worse** than ridge regression (`clean_wv=True`) on test MAE and only 0.126 °C better than the 24 h diurnal naive forecast. Shuffling the training windows every epoch is worth 0.356 °C and puts the same model 0.091 °C ahead of ridge. The old v2 number (2.043, with Keras shuffling batch order) sits close to the shuffled row, as expected. (On validation, `clean_wv=False` slightly penalizes the LSTM due to the 18 validation sentinels; on test there are zero sentinels, so the test comparison is exact. Notice also that test MAE is ~0.1–0.3 °C lower than val MAE across *all* forecasters including persistence because each 15% chronological slice covers ~1.2 years with different seasonal/winter mixes.) The official example cannot reveal either result: it never compares against a linear model and never shuffles its training windows.

## 4. Exploratory search stages (protocol v1, archived; validation MAE, lower is better)

These runs predate the v3 fix, so Keras shuffled the batch order of every run, including the "official"
incumbent. J02 therefore compared window-level shuffling against an already batch-shuffled model, which is why
its gain was small; §3 measures the real effect of shuffling (0.356 °C test MAE).

| Stage | Option | Seeds | Val MAE | Decision / note |
| :--- | :--- | :---: | :---: | :--- |
| J01 clean sentinels | official (incumbent) | 42–44 | 2.174 | |
| | `clean_wv=True` | 42–44 | 2.156 | gain 0.018 < 0.02 threshold → **kept official** (only 18 rows are affected) |
| J02 shuffle windows | `shuffle=True` | 42–44 | 2.162 | gain 0.012 → **kept official**; but best epoch was 1–2 and runs stopped at epoch 6–7: at the official constant LR 1e-3, shuffled training converges fast and then degrades. That is an LR × shuffle interaction a one-axis search cannot see; not re-tested |
| J03 budget & schedule (partial) | 30 epochs, constant LR | 42–44 | 2.169 | early stopping fires at epoch 7–11 either way (seeds 43–44 reproduce the 10-epoch runs exactly: deterministic) |
| | 30 epochs, ReduceLROnPlateau | 42–43 | 2.098 | test 1.993 / 1.966 |
| | 30 epochs, cosine decay | 42 | 2.079 | test 1.981 |

The partial J03 screen points to **learning-rate decay** as the largest lever seen (about −0.08 °C
validation MAE versus the official setup). Because it was only screened on one or two seeds under protocol v1,
I treat it as a lead rather than a confirmed result.

## 5. Scope

The Jena track stops at this audit: the assignment asks for one improved baseline, and the FordA Transformer
is that baseline. The exploratory stages above were run before that decision and under protocol v1; their
state, log and figure are archived in `results/forecast_search/archive_v1/`.
