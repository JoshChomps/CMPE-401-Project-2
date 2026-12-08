# Time-Series Deep Learning Benchmark: Transformer Classification & LSTM Forecasting

**Author:** Josh ([@JoshChomps](https://github.com/JoshChomps)) · **CMPE 401 · Instructor-defined Project 2** · Python 3.12 · Keras 3.15 (PyTorch backend)

This project reproduces two official Keras time-series examples, works out why each behaves the way it does,
and improves one of them under a controlled protocol that selects on validation data only:

| | **Classification** | **Forecasting** |
| :--- | :--- | :--- |
| Keras example | [Transformer on FordA](https://keras.io/examples/timeseries/timeseries_classification_transformer/) | [LSTM on Jena Climate](https://keras.io/examples/timeseries/timeseries_weather_forecasting/) |
| Role in this project | **Improvement task** (Task 2) | Reproduced, then audited |
| Official result here | 0.516 test accuracy: it predicts one class for every series | 2.38 °C test MAE, worse than ridge regression (2.12 °C) |
| My result | **test accuracy `0.968 ± 0.003`** (5 seeds), 107k parameters | Leak-free protocol and fair baselines |

**In short:** in current Keras, the official FordA Transformer cannot learn at all. A one-channel
`LayerNormalization` outputs zeros, so the model always predicts the majority class. I diagnosed why, fixed it,
and then improved the model step by step. Each change was tested on several seeds before it was adopted. The
final model reaches **96.8% test accuracy**, above a classical spectral baseline (90.2%) and in the range of
published FordA results. Leakage, label-shuffle, determinism and independent-recomputation checks all pass.

---

## Contents

1. [The two problems](#1-the-two-problems)
2. [Key findings](#2-key-findings)
3. [Task 1: Reproducing the baselines](#3-task-1-reproducing-the-baselines)
4. [Task 2: Improving the FordA Transformer](#4-task-2-improving-the-forda-transformer)
5. [Task 3: Benchmark summary](#5-task-3-benchmark-summary)
6. [Extra: Jena Climate protocol audit](#6-extra-jena-climate-protocol-audit)
7. [Task 4: Reflection](#7-task-4-reflection)
8. [Limitations](#8-limitations)
9. [Reproducing the results](#9-reproducing-the-results)
10. [Repository layout](#10-repository-layout)
11. [Documentation and references](#11-documentation-and-references)

**Where each assignment requirement is answered**

| Requirement | Section |
| :--- | :--- |
| Task 1: run both examples, train the baselines, record observations | [§3](#3-task-1-reproducing-the-baselines) |
| Task 2: at least three meaningful modifications to one baseline | [§4](#4-task-2-improving-the-forda-transformer): 8 modifications adopted out of 28 controlled stages |
| Task 3: benchmark-style summary | [§5](#5-task-3-benchmark-summary) |
| Task 4: the two reflection questions | [§7](#7-task-4-reflection) |
| Source code, trained models, results | [§9](#9-reproducing-the-results), [§10](#10-repository-layout), `models/`, `results/` |

<details>
<summary><b>Where each learning objective is covered</b></summary>

| Objective | Section |
| :--- | :--- |
| 1. Classification vs forecasting | [§1](#1-the-two-problems) |
| 2. Transformer vs LSTM | [§1](#1-the-two-problems), [§7](#7-task-4-reflection) |
| 3. Reproduce and run the official examples | [§3](#3-task-1-reproducing-the-baselines) |
| 4. Explain the dataset, inputs, outputs, training and metrics | [§1](#1-the-two-problems), [`docs/architecture.md`](docs/architecture.md) |
| 5. A small benchmark through controlled changes | [§4](#4-task-2-improving-the-forda-transformer), [§5](#5-task-3-benchmark-summary) |
| 6. A reasonable improvement to one baseline | [§4](#4-task-2-improving-the-forda-transformer) |
| 7. A clean README-style project on GitHub | this README, [§10](#10-repository-layout) |

</details>

---

## 1. The two problems

The two examples differ in two ways. One **classifies** a whole series, the other **forecasts** a future value.
One uses **attention** over the whole sequence, the other a **recurrent** hidden state.

| | FordA: classification | Jena Climate: forecasting |
| :--- | :--- | :--- |
| Data | 4,921 engine-noise recordings (UCR archive): 3,601 train, 1,320 test, two balanced classes | 420,551 weather readings every 10 min, 2009–2016, 14 variables |
| Input | `(500, 1)`: one 500-sample waveform | `(120, 7)`: 120 hourly steps of 7 weather variables |
| Output | Class probabilities: is there an engine fault? | Air temperature 13 h after the last input (one number) |
| Official model | 4 Transformer encoder blocks (4 heads) → average pooling → MLP | `LSTM(32)` → `Dense(1)` |
| Loss / metric | Cross-entropy / accuracy (I add macro-F1 and ROC-AUC) | MSE on standardized temperature (I add MAE and RMSE in °C) |

Tensor shapes, preprocessing and pipeline diagrams are in [`docs/architecture.md`](docs/architecture.md).

## 2. Key findings

1. **The official FordA Transformer does not learn.** `LayerNormalization` over a single channel computes
   `(x − mean)/std` over one value, which is always 0. Every sample then reaches the classifier as the same vector,
   so the model predicts the majority class: 0.516 test accuracy.
2. **The ~85% on keras.io never came from attention.** An older version pooled over the wrong axis and handed the
   raw series straight to the MLP head. Deleting the Transformer from that version *raises* accuracy to 0.870.
3. **What a token is matters most.** Three changes carry almost all of the improvement: patch tokens, a post-norm
   residual layout, and adding spectral (STFT) features to each token. Heads, width, depth, dropout and the choice
   of optimizer made no measurable difference.
4. **Single-seed gains are mostly noise.** A paired audit of my own decisions found four of eight adoptions within
   seed noise. A pre-registered leave-one-out ablation then confirmed the final model.
5. **A linear model beats the official Jena LSTM** (ridge regression 2.12 vs LSTM 2.38 °C test MAE). The official
   example cannot show this because it has no test split and no linear baseline. Shuffling the training windows,
   which the example never does, brings the same LSTM to 2.03 °C. Its validation period also contains 18 uncleaned
   `-9999` sensor readings.

---

## 3. Task 1: Reproducing the baselines

Both official examples were run end to end with fixed seeds. Metrics are in
[`results/metrics/`](results/metrics/) and figures in [`results/figures/`](results/figures/).

### FordA Transformer

| Variant | Params | Val acc | Test acc | Macro-F1 | ROC-AUC | Train time |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| Official baseline (seed 42) | 29,258 | 0.516 | 0.516 | 0.340 | 0.500 | 1,107 s (58 epochs) |

**Observation: it never learns.** Training and validation accuracy sit at the class ratio for all 58 epochs, and
the confusion matrix puts every test series in one class. (Re-run on 5 seeds in §4, it averages 0.507
validation and 0.516 test accuracy.) I traced this to `LayerNormalization` on a tensor with
one channel: normalizing over a single value gives exactly 0, under both the PyTorch and TensorFlow backends. Each
encoder block therefore adds only a constant. Average pooling of a zero-mean series is ≈ 0 for every sample, so
the classifier sees the same input every time.

**Why keras.io reports ~85%.** An earlier version of the example pooled with `data_format="channels_first"`. That
averages the size-1 channel axis instead of time, which passes the raw 500-sample series to the MLP head. I
reproduced it:

| Control | Params | Test acc |
| :--- | ---: | :---: |
| Page version (`channels_first` pooling) | 93,130 | 0.845 |
| Same, Transformer encoder removed | 64,386 | **0.870** |

The parameter count matches the page exactly, and removing the encoder *helps*. The published number measures an
MLP, not attention.

### Jena Climate LSTM

| Variant | Params | Val MSE (standardized) | Val RMSE | Val MAE | Persistence RMSE | 24 h diurnal naive RMSE | Train time |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official baseline (seed 42) | 5,153 | 0.121 | 3.00 °C | 2.36 °C | 5.66 °C | 3.38 °C | 426 s (10 epochs) |

**Observation: it works out of the box.** The LSTM trains smoothly, validation loss is still falling at epoch 10,
and it beats both naive forecasts: persistence (the temperature now) and the 24 h diurnal naive forecast (the
temperature 24 h before the target time). The example does have gaps
I address in [§6](#6-extra-jena-climate-protocol-audit). It has no test split. It reports error only in
standardized units. Its validation period contains uncleaned `-9999` wind-speed readings.

---

## 4. Task 2: Improving the FordA Transformer

### How changes were tested

I improved the model one design choice at a time (a greedy coordinate search):

- **One axis per stage.** Each stage varies one choice (tokenizer, normalization layout, depth, width, learning rate,
  …) around the current best model.
- **Several seeds.** Promising options are re-run on 3–5 seeds. Each seed gets a new initialization *and* a new
  train/validation split.
- **Validation only.** An option is adopted only if its multi-seed validation mean beats the current model. The
  search code never reads the test set, which is used once, at the end.

The search ran in three rounds: 17 design axes; a re-test of 7 of them on the repaired model; then spectral tokens,
suggested by a classical control. That is 28 stages and 72 distinct configurations. Every option and seed is listed
in [`docs/search_log.md`](docs/search_log.md), and the protocol is in
[`docs/search_methodology.md`](docs/search_methodology.md).

Every modification the handout suggests for the Transformer, or for either model, is one of these stages:

| Handout suggestion | Stage | Options tested | Outcome |
| :--- | :--- | :--- | :--- |
| Number of Transformer blocks | S07, R2 | 1, 2, 3, 4, 6 | Adopted 1 block instead of 4 (M3) |
| Attention head size | S04, R2 | 16, 32, 64, 256 | Adopted 32 instead of 256: same accuracy, 6× fewer parameters (M6) |
| Number of heads | S05 | 2, 4, 8 | Kept 4 |
| Dropout | S10 | 0, 0.1, 0.25, 0.4 | Kept 0.25: the others were within seed noise |
| Learning rate | S11, R2, R3 | 1e-4, 3e-4, 1e-3 | Kept 1e-4 |
| Batch size | S14 | 32, 64, 128 | Kept 64 |

![Validation accuracy by search stage](results/figures/search/search_progress.png)

### Results (5 seeds per milestone, test set of 1,320 series)

| Milestone | Modification adopted | Why | Params | Val acc | **Test acc** | ROC-AUC | Paired-t p vs prev |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: |
| Baseline | Official Keras example | 1-channel LayerNorm outputs 0 | 29,258 | 0.507 | 0.516 ± 0.000 | 0.495 | — |
| M1 | Patch tokens `Conv1D(32, k=32, s=16)` | Single-sample tokens plus mean pooling see only the distribution of values, which scores at chance | 543,922 | 0.610 | 0.606 ± 0.004 | 0.648 | 1.4e-6 |
| M2 | **Post-norm** residual layout | The official layout never normalizes the residual stream, and training stalls | 543,922 | 0.929 | 0.939 ± 0.001 | 0.981 | 1.2e-8 |
| M3 | 1 encoder block (was 4) | Depth overfits 2,880 training series | 140,134 | 0.934 | 0.941 ± 0.006 | 0.981 | 0.40 |
| M4 | `d_model` 32 → 128 | Wider token features | 550,150 | 0.937 | 0.941 ± 0.002 | 0.982 | 0.90 |
| M5 | 300 epochs, patience 30 | Official patience of 10 stopped runs that were still improving | 550,150 | 0.941 | 0.944 ± 0.002 | 0.983 | 0.0061 |
| M6 | Head size 256 → 32 | Statistical tie, 6× fewer parameters (simplest option kept) | 88,710 | 0.941 | 0.944 ± 0.003 | 0.983 | 1.0 |
| M7 | **Waveform + STFT spectral tokens** | The class signal is spectral: log-\|FFT\| + logistic regression scores 0.903 on validation | 107,432 | 0.962 | 0.962 ± 0.004 | 0.990 | 0.0013 |
| M8 | Random time-shift augmentation | Shifting does not change the label of a stationary spectral signal | 107,432 | 0.966 | **0.968 ± 0.003** | **0.992** | 0.097 |

*Paired-t p* compares each milestone's five per-seed test accuracies with the previous milestone's (df = 4).
[`results/search/final_table.md`](results/search/final_table.md) also gives macro-F1, the 5-seed majority vote
(0.973 for M8) and exact McNemar p-values. Validation and test accuracy agree at every milestone, so the search did
not overfit its validation splits.

![Test accuracy of each adopted modification](results/figures/search/final_milestones.png)

### Which changes matter

A paired per-seed audit of every decision ([`docs/decision_audit.md`](docs/decision_audit.md)) sorts them into
three groups:

- **Strong (p < 0.01):** patch tokens (M1), post-norm (M2) and spectral tokens (M7).
- **Within seed noise (p = 0.18–0.40):** 1 block (M3), `d_model` 128 (M4), longer training (M5) and time shift (M8).
- **A tie by design:** M6 took a statistically tied option because it has 6× fewer parameters.

To settle the weak group, I ran a **leave-one-out ablation**. I removed one component from M8 at a time, on the
same 5 seeds, under a rule committed before any result came in. A component is reverted only if removing it does
not hurt validation accuracy *and* gives a simpler model.

| Removed from M8 | Params | Δ val acc (M8 − ablated) | p | Rule |
| :--- | ---: | :--- | :---: | :--- |
| STFT spectral branch | 88,710 | **+0.025** | 0.011 | keep |
| Waveform branch *(for information only)* | 86,824 | **+0.026** | 0.0008 | — |
| Longer training (→ 150 epochs, patience 10) | 107,432 | +0.006 | 0.043 | keep |
| Post-norm (→ official layout) | 107,432 | +0.006 | 0.11 | keep |
| `d_model` 128 (→ 32) | 24,392 | +0.005 | 0.13 | keep |
| Time-shift augmentation | 107,432 | +0.004 | 0.18 | keep |
| Head size 32 (→ 256) | 568,872 | +0.001 | 0.79 | keep |
| 1 encoder block (→ 4) | 310,580 | −0.003 | 0.24 | keep: 4 blocks is not simpler |

No component met the reversion rule, so **M8 is the final model**. The ablation adds three findings:

- **The fused tokenizer is the result.** Removing either the spectral or the waveform branch costs about 2.5 points.
  Every other component is worth under 1 point.
- **Post-norm fixed its stage, but is no longer required.** It unblocked training at stage S03 (0.62 → 0.92). In the
  final model the official layout also trains (0.960), because later changes removed the stall too.
- **Depth interacts with the tokens.** With waveform-only tokens, extra blocks hurt. With spectral tokens, 4 blocks
  scores slightly higher, but within noise and at 2.9× the parameters, so the rule keeps 1 block.

Full ablation figures, test deltas, and a note on which rows ran on Colab GPUs are in
[`results/search/ablation_table.md`](results/search/ablation_table.md). Re-training M8 on a Colab L4 moved
validation accuracy by 0.003–0.006, so differences that small are within hardware noise.

### The final model (M8)

```text
input (500, 1)
  → random time shift (training only)
  → 30 frames of 32 samples, stride 16; each frame → [linear waveform embedding ‖ layer-normalized log-|STFT|]
  → Dense(128)
  → 1 post-norm Transformer encoder block (4 heads × key_dim 32, ff_dim 4, dropout 0.25)
  → global average pooling → Dense(128, relu) → Dense(2, softmax)
Adam 1e-4 · batch 64 · up to 300 epochs · early stopping (patience 30)        107,432 parameters
```

Some choices look unusual: `ff_dim = 4`, no positional encoding, and 4 unused samples per series. Each is justified
in [`docs/design_decisions.md`](docs/design_decisions.md).

<p align="center"><img src="results/figures/search/final_curves.png" width="720" alt="M8 training curves"></p>

<details>
<summary><b>What did not help</b></summary>

- **Positional encodings** (both learned and sinusoidal) hurt. The class signal is shift-invariant, so position
  information only adds noise.
- **More heads, wider feed-forward blocks, more than one block, max pooling, removing dropout** were ties or worse.
- **Other learning rates and schedules, AdamW, batch size, label smoothing, CNN stems** made no difference within
  seed noise.
- **Jitter augmentation collapsed training to chance with spectral tokens.** Added noise raises the floor of quiet
  frequency bins, the log magnifies it, and the model never sees that floor at evaluation. Whether an augmentation
  preserves the label depends on the representation.

</details>

### Verification

| Check | Result |
| :--- | :--- |
| This project's engine re-runs the official baseline | Identical: 58 epochs, val 0.5160 |
| Train/test leakage: exact and near-duplicate series | 0 / 0 |
| Leakage: overlap of time-shifted windows vs a phase-randomized null | Indistinguishable (p99 0.922 vs 0.919) |
| Label shuffle (final model trained on permuted labels) | Test 0.488: chance, as expected |
| Determinism (same config and seed trained twice) | 100% identical test predictions |
| 1-NN Euclidean sanity check | 0.663 (UCR reports ~0.665) |
| Independent recomputation of all 45 test runs, means, votes, p-values and this README's tables | 19/19 checks pass ([`docs/verification.md`](docs/verification.md)) |

---

## 5. Task 3: Benchmark summary

FordA test accuracy (1,320 series):

| Model | Params | Test acc | Source |
| :--- | ---: | :---: | :--- |
| Official Keras Transformer (current version) | 29,258 | 0.516 | this project, 5 seeds |
| 1-NN Euclidean distance | — | 0.663 | this project |
| keras.io page version (`channels_first` pooling) | 93,130 | 0.845 | this project, seed 42 |
| Page version with the encoder removed (MLP on the raw series) | 64,386 | 0.870 | this project, seed 42 |
| Log-\|FFT\| + logistic regression | — | 0.902 | this project |
| FCN / ResNet | — | 0.904 / 0.920 | Fawaz et al. 2019 |
| InceptionTime / HIVE-COTE | — | 0.961 / 0.964 | Ismail Fawaz et al. 2020 / Lines et al. 2018 |
| **Spectral-token Transformer (M8, this project)** | **107,432** | **0.968 ± 0.003** (vote 0.973) | this project, 5 seeds |

Published numbers use other protocols (for example, training on all 3,601 series, where I hold out 20% for
validation). They are context, not a controlled comparison.

Jena Climate, +13 h temperature, leak-free protocol from [§6](#6-extra-jena-climate-protocol-audit):

| Forecaster | Test MAE | Test RMSE |
| :--- | :---: | :---: |
| Persistence (temperature now) | 4.25 °C | 5.46 °C |
| 24 h diurnal naive (temperature 24 h before the target) | 2.51 °C | 3.26 °C |
| Official `LSTM(32)`, 3 seeds | 2.38 °C | 3.03 °C |
| Ridge regression on the 120 × 7 window | 2.12 °C | 2.71 °C |
| Official `LSTM(32)` with training windows shuffled every epoch, 3 seeds | **2.03 °C** | **2.57 °C** |

---

## 6. Extra: Jena Climate protocol audit

Task 2 asks for one improved baseline, so the Jena track stops at an audit. I rebuilt the forecasting pipeline
without leakage: a chronological 70/15/15 train/validation/test split, normalization statistics from the training
period only, and windows that never cross a split boundary. Details are in
[`docs/jena_audit.md`](docs/jena_audit.md). Findings:

- **Corrupt readings sit in validation.** All 18 `-9999` wind-speed rows fall in the official validation period.
  Left uncleaned, they push a linear model's validation RMSE to 33 °C. The official split also leaks 78 training
  labels across the train/validation boundary.
- **A linear model beats the official LSTM.** Under the clean protocol, ridge regression scores 2.12 °C test MAE and
  the official LSTM 2.38 °C. The example never compares against a linear model, so it cannot show this.
- **Training order matters more than the model.** The official pipeline feeds training windows in chronological
  order. Shuffling them every epoch brings the same LSTM to 2.03 °C, ahead of ridge. (An earlier version of my
  engine let Keras shuffle the batch order by default, which made the official LSTM look better than it is. I
  found and fixed this; all Jena numbers here come from the corrected engine.)
- **The timestamps are irregular.** There are 7 irregularities (gaps of up to 74 h and two backward jumps), so 1.3%
  of windows had the wrong forecast horizon. The final protocol drops them. This moved the reference models by at
  most 0.013 °C.

A short exploratory LSTM search, run under an earlier protocol version, is archived in
[`results/forecast_search/archive_v1/`](results/forecast_search/archive_v1/).

---

## 7. Task 4: Reflection

**Which model did you find easier to understand, and why?**

The LSTM. Its input (120 hourly steps × 7 weather variables) and output (temperature 13 h later, in °C) map
directly onto physical quantities. It has one recurrent layer and a linear head, and it behaved as expected out of
the box. The Transformer looks simpler on paper, but its behaviour hinges on details that are easy to miss: which
axis `LayerNormalization` normalizes, whether the residual stream is ever normalized, which axis is pooled, and what
a token *is*. The published ~85% came from a pooling quirk that bypassed the encoder, and the current version cannot
learn at all. Understanding it meant checking tensor shapes and running controls, not just reading the code.

**What improvement did you try, and what did you learn from it?**

I tested 28 controlled stages (72 configurations) on the FordA Transformer and adopted 8 changes. Test accuracy
went from 0.516 to 0.968 with 107k parameters. Three lessons:

1. **Representation and optimization matter more than capacity.** The decisive gains came from what a token is
   (patches, then waveform plus spectrum) and from normalizing the residual stream. Heads, width, depth, dropout and
   optimizers were statistical ties.
2. **Simple controls point to the right modification.** A log-spectrum plus logistic regression scored 0.903, which
   said the class signal is spectral. Building that into the tokenizer gave the largest late gain, and it also
   explained why positional encodings hurt.
3. **Rigour changes conclusions.** Single-seed differences of 1–2 points were usually noise, and a paired audit
   showed four of my own adoptions were within seed noise. Selecting on validation only, confirming on several
   seeds and ablating components are what separate real improvements from lucky ones.

---

## 8. Limitations

- **Greedy search misses some interactions.** It changes one axis at a time. The ablation found one interaction it
  could not see (depth × tokenizer), and `ff_dim` was not re-tested after spectral tokens were added.
- **Each seed has one train/validation split.** Splits from different seeds overlap, so the paired t-tests slightly
  understate the variance (Nadeau & Bengio, 2003). The strong results are also backed by the ablation.
- **Validation is used for early stopping and for selection,** which makes validation scores optimistic. Validation
  and test agree at every milestone, so the effect is small.
- **I train on 80% of the FordA training set.** Published results train on all of it, so the comparison in §5 is
  context, not a controlled comparison.
- **Some ablation rows ran on Colab GPUs.** Differences under about 0.005 on those rows are within hardware noise.
- **The Jena LSTM was audited, not improved.** Its numbers come from one chronological split and 3 seeds.
- **Timings are indicative.** The local GPU was shared with unrelated jobs, so parameter counts are the reliable
  measure of cost.

Every unusual choice and remaining threat to validity is listed with its evidence in
[`docs/design_decisions.md`](docs/design_decisions.md).

---

## 9. Reproducing the results

### Environment

Tested on Windows 11 with Python 3.12, Keras 3.15.1 on the PyTorch backend (torch 2.14 + CUDA 12.6), and an
RTX 4060 Laptop GPU. The code sets `KERAS_BACKEND=torch` itself.

```powershell
uv venv --python 3.12
```

```powershell
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu126
```

```powershell
uv pip install --python .venv/Scripts/python.exe keras tensorflow numpy pandas matplotlib scikit-learn scipy
```

TensorFlow is needed for the Jena Task 1 baseline, whose `keras.utils.timeseries_dataset_from_array` returns a `tf.data` pipeline. On Linux or macOS, use `.venv/bin/python` and the
torch build for your platform.

### Data

Downloads FordA, Jena Climate and the two official Keras example scripts into `data/` and `reference/`:

```powershell
.venv/Scripts/python.exe scripts/fetch_resources.py
```

### Commands

| What | Command | Output |
| :--- | :--- | :--- |
| Task 1 FordA baseline | `python -m src.classification.baseline` | `results/metrics/task1_forda_baseline.json`, figures |
| Task 1 Jena baseline | `python -m src.forecasting.baseline` | `results/metrics/task1_jena_baseline.json`, figures |
| Task 2 search, controls, final 5-seed test, figures, audit, ablation | `scripts/run_pipeline.ps1 -Only forda` | `results/search/`, `results/figures/search/` |
| Independent checks | `scripts/run_pipeline.ps1 -Only verify` | `results/verification/`, `docs/verification.md` |
| Jena protocol audit | `scripts/run_pipeline.ps1 -Only jena` | `results/forecast_search/` |

Run `python` from `.venv`, from the repository root. To run the pipeline script, use
`powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Only forda`. With no `-Only`, it runs
everything. On other platforms, run the `python -m …` steps listed inside the script in order.

### Trained models

**The final model's weights are committed.** [`models/forda_m8/`](models/forda_m8/) holds M8's weights for all five
seeds (42–46) and a manifest with the full configuration. Scoring them needs only the FordA data:

```powershell
.venv/Scripts/python.exe -m src.classification.export --score
```

It rebuilds the model, loads each seed's weights, scores the 1,320 test series, and checks each accuracy against the
saved run. `python -m src.classification.export` retrains the five seeds and saves the weights again.

The committed weights come from a fresh retraining with the same seeds, because the original runs saved
predictions, not weights. They score **0.967 ± 0.003** test accuracy (5-seed vote 0.973), against 0.968 ± 0.003
reported. Seed 42 reproduces its reported predictions exactly; the other seeds agree on 98.5–99.9% of test series,
which is the GPU's run-to-run non-determinism.

The other models (the baseline, M1–M7 and the ablation rows) are not committed, but can be regenerated exactly:

- **The search caches every `(config, seed)` run** under `results/search/runs/`: configuration, metrics, full
  training history and test predictions. Re-running any step reuses the cache, and the pipeline can be stopped and
  resumed.
- **Every milestone's configuration** is listed in [`results/search/final_table.md`](results/search/final_table.md),
  and the committed [`results/search/state.json`](results/search/state.json) records every stage's decision.
- **Cost.** One M8 seed trains in 7–23 minutes on the laptop GPU. The whole FordA track (280 runs, including the
  ablation) took about 17 GPU-hours.
- **Fresh clones.** The run cache is not committed, so `final`, `report`, `decisions` and `verify_forda.py` on a
  fresh clone need the search to run first. `run_pipeline.ps1` does this in order.
- **Colab.** [`scripts/colab_ablation.py`](scripts/colab_ablation.py) is a Colab-only script. It was used to run
  ablation rows on a Colab GPU while the local GPU was busy.

---

## 10. Repository layout

```text
├── src/
│   ├── classification/   FordA: baseline, training engine, greedy search, controls,
│   │                     final evaluation, decision audit, ablation, reporting, weight export
│   ├── forecasting/      Jena: baseline, leak-free engine, protocol audit report
│   └── common/           greedy-search core, statistics, plotting, utilities
├── scripts/
│   ├── fetch_resources.py      download datasets and the official Keras examples
│   ├── run_pipeline.ps1        resumable end-to-end pipeline
│   ├── verify_forda.py         independent recomputation and README cross-check
│   ├── test_data_pipeline.py   data and training pipeline tests
│   └── colab_ablation.py       Colab runner for ablation rows
├── models/forda_m8/      final model weights (5 seeds) and manifest
├── reference/keras_official/   unmodified official example scripts and notebooks
├── results/
│   ├── metrics/            Task 1 baseline metrics
│   ├── search/             FordA search state, leaderboard, final and ablation tables, controls
│   ├── forecast_search/    Jena audit results (and the archived exploratory search)
│   ├── verification/       independent check results
│   └── figures/            all figures used in this README
└── docs/                   methodology, audits, design decisions, full search log
```

## 11. Documentation and references

**Project documentation** ([index](docs/README.md)):
[assignment](docs/project_spec.md) ·
[architecture and baseline diagnostics](docs/architecture.md) ·
[search methodology](docs/search_methodology.md) ·
[full search log](docs/search_log.md) ·
[decision audit](docs/decision_audit.md) ·
[design decisions and threats to validity](docs/design_decisions.md) ·
[verification](docs/verification.md) ·
[Jena audit](docs/jena_audit.md)

**References**

- T. Ntakouris (2021), [*Timeseries classification with a Transformer model*](https://keras.io/examples/timeseries/timeseries_classification_transformer/), Keras examples.
- P. Attri, Y. Sharma, K. Takach, F. Shah (2020), [*Timeseries forecasting for weather prediction*](https://keras.io/examples/timeseries/timeseries_weather_forecasting/), Keras examples.
- H. A. Dau et al. (2019), "The UCR time series archive," *IEEE/CAA J. Autom. Sinica* (FordA dataset).
- H. Ismail Fawaz et al. (2019), "Deep learning for time series classification: a review," *Data Min. Knowl. Disc.*
- H. Ismail Fawaz et al. (2020), "InceptionTime: Finding AlexNet for time series classification," *Data Min. Knowl. Disc.*
- J. Lines, S. Taylor, A. Bagnall (2018), "Time series classification with HIVE-COTE," *ACM Trans. Knowl. Discov. Data*.
- Max Planck Institute for Biogeochemistry, Jena weather station dataset (2009–2016).

**License.** This project's code and documentation are under the [MIT License](LICENSE). The official Keras
examples in `reference/keras_official/` keep their Apache-2.0 license, and the datasets keep their sources' terms.
