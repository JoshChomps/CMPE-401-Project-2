# Time-Series Deep Learning Benchmark: Transformer Classification & LSTM Forecasting

**Author:** Josh ([@JoshChomps](https://github.com/JoshChomps)) · **CMPE 401 · Instructor-defined Project 2** · Python 3.12 · Keras 3.15 (PyTorch backend)

This project reproduces two official Keras time-series examples, looks into why each behaves the way it does,
and improves the FordA Transformer through controlled validation-only experiments:

| | **Classification** | **Forecasting** |
| :--- | :--- | :--- |
| Keras example | [Transformer on FordA](https://keras.io/examples/timeseries/timeseries_classification_transformer/) | [LSTM on Jena Climate](https://keras.io/examples/timeseries/timeseries_weather_forecasting/) |
| Role in this project | **Improvement task** (Task 2) | Reproduced, then audited |
| Official result here | 0.516 test accuracy: it predicts one class for every series | 2.38 °C test MAE, worse than ridge regression (2.12 °C) |
| My result | **test accuracy `0.968 ± 0.003`** (5 seeds), 107k parameters | Leak-free protocol and fair baselines |

**Summary:** In current Keras, the official FordA Transformer doesn't learn at all—a one-channel
`LayerNormalization` collapses to zeros, so the network just predicts the majority class for every sample.
After tracking that down and fixing it, I worked through a set of multi-seed, validation-only improvements
that bring the model to **96.8% test accuracy** (well past a classical 90.2% spectral baseline and in line
with published FordA numbers). All leakage, label-shuffle, determinism, and independent recomputation checks pass.

### The models at work

**FordA.** Each series is 500 samples of engine noise, and the label says whether a fault is present. The final
model (committed weights, seed 42) classifies held-out test series. The examples were picked at random with a fixed
seed: three correct ones per class and three of its 41 errors. The classes are not separable by eye. The model's
median confidence is 99.9% on the series it gets right and 83% on the ones it gets wrong, though a quarter of its
errors are still made at 95% confidence or more.

<p align="center"><img src="results/figures/showcase/forda_predictions.png" width="900" alt="Final FordA model predictions on random test series"></p>

**Jena Climate.** Each forecast predicts the temperature 13 h ahead from the previous 120 h of weather readings.
This plot shows the first two weeks of the held-out test period. All three models follow the daily cycle but
miss the sharp night-time drops. In this stretch the official LSTM also overshoots several daytime peaks. Over the
full test set, ridge regression beats it, 2.12 °C MAE against 2.38 °C (§6).

<p align="center"><img src="results/figures/showcase/jena_forecast.png" width="900" alt="Jena 13-hour-ahead forecasts against the actual temperature"></p>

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

The two examples cover opposite sides of sequence modelling: FordA **classifies** an entire recording using
self-attention over the sequence, while Jena Climate **forecasts** a single future temperature using a
recurrent hidden state.

| | FordA: classification | Jena Climate: forecasting |
| :--- | :--- | :--- |
| Data | 4,921 engine-noise recordings (UCR archive): 3,601 train, 1,320 test, two balanced classes | 420,551 weather readings every 10 min, 2009–2016, 14 variables |
| Input | `(500, 1)`: one 500-sample waveform | `(120, 7)`: 120 hourly steps of 7 weather variables |
| Output | Class probabilities: is there an engine fault? | Air temperature 13 h after the last input (one number) |
| Official model | 4 Transformer encoder blocks (4 heads) → average pooling → MLP | `LSTM(32)` → `Dense(1)` |
| Loss / metric | Cross-entropy / accuracy (I add macro-F1 and ROC-AUC) | MSE on standardized temperature (I add MAE and RMSE in °C) |

Tensor shapes, preprocessing and pipeline diagrams are in [`docs/architecture.md`](docs/architecture.md).

## 2. Key findings

1. **The official FordA Transformer fails to learn.** Applying `LayerNormalization` across a single channel computes
   `(x − mean)/std` on one number, which is always 0. Every sample reaches the classifier head as the same constant
   vector, leaving test accuracy stuck at the majority class (0.516).
2. **The ~85% figure on keras.io came from a pooling quirk, not attention.** An earlier version of the tutorial
   pooled over the channel axis instead of time, handing the raw series straight to the MLP head. Removing the
   Transformer encoder from that version actually raises test accuracy from 0.845 to 0.870.
3. **Token representation drove almost all of the gain.** Patch tokens, a post-norm residual layout, and adding
   STFT spectral features to each frame did the heavy lifting; changing heads, width, depth, dropout, or the
   optimizer barely moved the needle.
4. **Single-seed gains are easy to over-interpret.** A paired audit of my own search decisions showed that four
   of the eight adopted changes fell within seed noise, which is why I ran a pre-registered leave-one-out ablation
   to verify the final model.
5. **The official Jena LSTM trails a plain linear model** (2.38 °C vs 2.12 °C test MAE for ridge regression).
   The tutorial hides this because it has no test split and no linear baseline. Simply shuffling the training
   windows each epoch drops the same LSTM to 2.03 °C. The official validation split also has 18 uncleaned
   `-9999` wind-speed entries.

---

## 3. Task 1: Reproducing the baselines

Both official examples were run end to end with fixed seeds. Metrics are in
[`results/metrics/`](results/metrics/) and figures in [`results/figures/`](results/figures/).

### FordA Transformer

| Variant | Params | Val acc | Test acc | Macro-F1 | ROC-AUC | Train time |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| Official baseline (seed 42) | 29,258 | 0.516 | 0.516 | 0.340 | 0.500 | 1,107 s (58 epochs) |

The baseline never gets off the ground: training and validation accuracy stay flat at the class prior for all
58 epochs, and the confusion matrix puts every test sample into one class. (Across 5 seeds in §4 it averages
0.507 validation and 0.516 test accuracy.) Traced down, the cause is `LayerNormalization` running on a
single-channel tensor—normalizing across size 1 gives exactly 0 under both the PyTorch and TensorFlow backends,
so every encoder block only adds a learned constant. Since FordA series are zero-mean, global average pooling
reduces every input to roughly the same constant before the classifier.

**Why keras.io reports ~85%.** An earlier version of the example pooled with `data_format="channels_first"`. That
averages the size-1 channel axis instead of time, which passes the raw 500-sample series to the MLP head. I
reproduced it:

| Control | Params | Test acc |
| :--- | ---: | :---: |
| Page version (`channels_first` pooling) | 93,130 | 0.845 |
| Same, Transformer encoder removed | 64,386 | **0.870** |

The parameter count matches the keras.io page down to the parameter, and taking the encoder out actually
improves accuracy—so the published ~85% reflects the MLP head rather than the Transformer blocks.

### Jena Climate LSTM

| Variant | Params | Val MSE (standardized) | Val RMSE | Val MAE | Persistence RMSE | 24 h diurnal naive RMSE | Train time |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official baseline (seed 42) | 5,153 | 0.121 | 3.00 °C | 2.36 °C | 5.66 °C | 3.38 °C | 426 s (10 epochs) |

Unlike FordA, the LSTM trains smoothly out of the box, with validation loss still dropping at epoch 10 and
errors well below both persistence (current temperature) and the 24 h diurnal baseline (temperature 24 h before
the target). Even so, the official script has a few evaluation gaps that I clean up in
[§6](#6-extra-jena-climate-protocol-audit): there is no held-out test split, error is only reported in
standardized units, and the validation window includes 18 uncleaned `-9999` wind-speed readings.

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
| `d_model` 128 (→ 32) | 24,392 | +0.005 (local re-run: +0.004) | 0.13 (0.083) | keep |
| Time-shift augmentation | 107,432 | +0.004 | 0.18 | keep |
| Head size 32 (→ 256) | 568,872 | +0.001 | 0.79 | keep |
| 1 encoder block (→ 4) | 310,580 | −0.003 | 0.24 | keep: 4 blocks is not simpler |

None of the components triggered the reversion rule, so **M8 stays as the final model**. A few things stood out
from the ablation:

- **Both branches of the tokenizer carry the accuracy.** Dropping either the STFT branch or the waveform branch
  loses roughly 2.5 points, while every other change is worth less than a point on its own.
- **Post-norm mattered at S03, less so at the end.** It was what unblocked training back at S03 (0.62 → 0.92),
  yet in M8 the official layout trains fine too (0.960) because later architectural changes also cleared the
  optimization stall.
- **Depth behaves differently with spectral tokens.** On waveform-only tokens, adding blocks hurt validation;
  with fused spectral tokens, 4 blocks edged ahead (Δ val −0.003, p = 0.24). That row ran on a Colab L4, which
  scored M8 itself about 0.004 lower than the local GPU did, so on local hardware 4 blocks may lead by more. It also
  costs 2.9× the parameters, and the pre-registered rule keeps the simpler model, so M8 keeps 1 block.

Full ablation figures, test deltas, and a note on which rows ran on Colab GPUs are in
[`results/search/ablation_table.md`](results/search/ablation_table.md). Re-training M8 on a Colab L4 moved
validation accuracy by 0.003–0.006, so differences that small are within hardware noise. The paired t-tests on
those rows pair a local M8 run with an ablation run on another GPU, so their p-values include the hardware
difference; that matters most for the training-budget row (p = 0.043, 3 of 5 seeds on a T4, which was not
hardware-checked). The decisions do not rest on these p-values: the rule keeps a component when its mean Δ is
positive.

The `d_model` row is the only decision a hardware offset could have flipped (all five seeds ran on a T4, and 32 is the
simpler option), so I re-ran it on the local GPU afterwards with
[`scripts/dmodel_local_check.py`](scripts/dmodel_local_check.py). M8 still leads by +0.0044 ± 0.0019 on validation
(p = 0.083), against +0.0053 on the T4, so `d_model` stays at 128. The T4 was not biased: each seed stopped at the
same epoch on both GPUs, and 99.4–99.8% of test predictions are identical.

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

<p align="center">
  <img src="results/figures/task1_forda_baseline_cm.png" width="44%" alt="Official baseline confusion matrix">
  <img src="results/figures/search/final_cm.png" width="44%" alt="Final model M8 confusion matrix">
</p>
<p align="center"><em>Test confusion matrices (seed 42, 1,320 series; Class 1 = positive, Class −1 = negative). Left: official baseline (0% recall). Right: M8.</em></p>

#### Error profile and deployment tradeoffs

Looking at the four regions (`TN`, `FP`, `FN`, `TP`) tells you more than headline accuracy alone:

- **What the counts show:** On seed 42, the official baseline collapses to `TN = 681`, `FP = 0`, `FN = 639`, `TP = 0`—perfect specificity only because it predicts the negative class for everything, missing 100% of positive cases. M8 (seed 42) gets `TN = 651` (95.6%), `FP = 30` (4.4%), `FN = 11` (1.7%), and `TP = 628` (98.3%). That asymmetry holds across seeds (four of five seeds have fewer false negatives than false positives): across all 5 seeds, M8 averages `TN = 654.6`, `FP = 26.4`, `FN = 16.0`, `TP = 623.0` (97.5% recall, 96.1% specificity, 95.9% precision), and the 5-seed majority vote reaches `TN = 657`, `FP = 24`, `FN = 12`, `TP = 627` (98.1% recall, 96.5% specificity, 96.3% precision).
- **Balancing FP vs. FN by application:** In fault diagnostics like FordA—or in medical screening and safety monitoring—a false negative (missing a real engine symptom or condition) is much costlier than a false positive (triggering a secondary check or inspection). At the default 0.5 threshold, M8 already leans toward higher recall, and with a `0.992` ROC-AUC an operator can lower the decision threshold further to push FN even closer to zero without retraining. In contrast, for continuous high-volume monitoring (like a factory-floor alert stream or consumer wearable) where a ~3.9% false-positive rate would cause alarm fatigue, you would raise the threshold to favour precision/specificity or require consecutive positive windows before alerting.
- **Where this architecture fits (and where it doesn't):** Because M8 fuses 32-sample waveform patches with log-magnitude STFT frames, drops positional encoding, and pools globally at 107k parameters, it is well suited to stationary or quasi-stationary 1D sensor tasks where the signal lives in frequency content and local transient shape—such as motor, bearing, or turbine vibration monitoring, industrial acoustics, or continuous physiological audio/rhythm screening (heart/lung sounds, spectral EEG bands). It would be a poor fit where sequence order or exact timestamps matter (speech, multi-stage fault progression, or pinpointing *when* an event happened) or for isolated single-sample spikes that global average pooling washes out.

<details>
<summary><b>What did not help</b></summary>

- **Positional encodings** (both learned and sinusoidal) hurt. The class signal is shift-invariant, so position
  information only adds noise.
- **More heads, wider feed-forward blocks, more than one block, max pooling, removing dropout** were ties or worse.
- **Other learning rates and schedules, AdamW, batch size, label smoothing, CNN stems** made no difference within
  seed noise.
- **Jitter augmentation collapsed training to chance once STFT tokens were added.** Additive Gaussian noise lifts
  the floor of quiet high-frequency bins, the log transform magnifies that shift, and the model never sees that
  noise floor at test time—a good reminder that an augmentation that looks fine on raw waveforms can break a
  log-spectral input.

</details>

### Verification

| Check | Result |
| :--- | :--- |
| This project's engine re-runs the official baseline | Identical: 58 epochs, val 0.5160 |
| Train/test leakage: exact and near-duplicate series | 0 / 0 |
| Leakage: overlap of time-shifted windows vs a phase-randomized null | Indistinguishable (p99 0.922 vs 0.919) |
| Label shuffle (final model trained on permuted labels) | Test 0.488: chance, as expected |
| Determinism (same config and seed trained twice) | Near-deterministic: seed 42 gave 100% identical test predictions (val 0.956 vs 0.957); re-exported seeds 43–46 agree on 98.5–99.9% (§9) |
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

Published numbers come from different training protocols (for instance, training on all 3,601 series rather than
holding out 20% for validation), so treat them as ballpark context rather than a head-to-head comparison.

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

- **Corrupt wind-speed values sit in validation.** All 18 `-9999` wind-speed rows fall inside the official
  validation period; left uncleaned, they blow a linear model's validation RMSE up to 33 °C. The official split
  also leaks 78 training labels across the train/validation boundary.
- **Ridge regression beats the official LSTM.** Under the clean split, ridge gets 2.12 °C test MAE versus
  2.38 °C for the official LSTM—something the tutorial never catches because it omits a linear baseline.
- **Shuffling the training windows matters more than the architecture.** Because the official `tf.data` pipeline
  feeds windows in chronological order, the LSTM underperforms; shuffling windows each epoch drops the exact same
  model to 2.03 °C, ahead of ridge. (An earlier draft of my engine left Keras's default batch shuffling on, which
  made the official LSTM look better than it was—I caught and fixed that, and all Jena numbers here use the
  corrected engine.)
- **Seven timestamp irregularities in the CSV.** Gaps of up to 74 h and two backward jumps meant 1.3% of raw
  row-offset windows had the wrong forecast horizon. Dropping those in the final protocol shifted the reference
  models by at most 0.013 °C.

A short exploratory LSTM search, run under an earlier protocol version, is archived in
[`results/forecast_search/archive_v1/`](results/forecast_search/archive_v1/).

---

## 7. Task 4: Reflection

**Which model did you find easier to understand, and why?**

Definitely the LSTM. Its inputs (120 hourly readings across 7 weather variables) and output (temperature 13 h
later, in °C) map directly to physical quantities, and the architecture itself is just one recurrent layer into
a linear output that works right away. The Transformer looks clean in a diagram, but getting it to actually work
came down to low-level details that are easy to gloss over when skimming code: which axis `LayerNormalization`
reduces over, whether the residual stream ever gets normalized, which axis is pooled, and how the raw waveform
is turned into tokens. Once I realized the tutorial's ~85% only happened because a pooling quirk bypassed the
encoder—and that the current script couldn't learn at all—I had to verify tensor shapes and run small controls
rather than taking the code at face value.

**What improvement did you try, and what did you learn from it?**

I ran 28 controlled stages (72 configurations) on the FordA Transformer and kept 8 changes, moving test accuracy
from 0.516 to 0.968 with 107k parameters. A few main takeaways from going through that:

1. **Input representation and optimization mattered much more than model size.** Almost all of the real gain
   came from changing what a token represents (waveform patches first, then fused waveform + STFT frames) and
   fixing residual normalization. Sweeping heads, width, depth, dropout, and optimizers mostly produced ties.
2. **Cheap baselines save a lot of guesswork.** Running a plain log-spectrum + logistic regression control gave
   0.903 on validation, which pointed straight to the class signal being spectral. Putting STFT features into the
   tokenizer gave the biggest jump late in the search and also explained why positional encodings hurt.
3. **Multi-seed checks and ablations keep you honest.** On a single seed, 1–2 point swings were frequently just
   split noise, and auditing my own stages showed four of the eight adoptions weren't statistically strong on
   their own. Keeping selection strictly on validation, checking across multiple seeds, and running a
   leave-one-out ablation at the end was the only way to tell which changes actually held up.

---

## 8. Limitations

- **Greedy search misses some interactions.** It changes one axis at a time. The ablation found one interaction it
  could not see (depth × tokenizer), and `ff_dim` was not re-tested after spectral tokens were added.
- **Each seed has one train/validation split.** Splits from different seeds overlap, so the paired t-tests slightly
  understate the variance (Nadeau & Bengio, 2003). The strong results are also backed by the ablation.
- **Validation is used for early stopping and for selection,** which makes validation scores optimistic. Validation
  and test agree at every milestone, so the effect is small.
- **I train on 80% of the FordA training set.** Most published FordA benchmarks train on all 3,601 series, so the
  literature rows in §5 are reference points rather than an apples-to-apples benchmark.
- **Some ablation rows ran on Colab GPUs.** Differences under about 0.005 on those rows are within hardware noise,
  and their paired p-values mix hardware with the ablation. The `d_model` row, the only decision a hardware
  offset could flip, was re-run locally and still keeps 128 (§4).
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
| Prediction figures at the top of this README | `python -m src.showcase` | `results/figures/showcase/` |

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

The other models (the baseline, M1–M7 and the ablation rows) are not committed, but can be regenerated to within the same run-to-run noise:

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
│   ├── common/           greedy-search core, statistics, plotting, utilities
│   └── showcase.py       prediction figures from the committed weights and cached runs
├── scripts/
│   ├── fetch_resources.py      download datasets and the official Keras examples
│   ├── run_pipeline.ps1        resumable end-to-end pipeline
│   ├── verify_forda.py         independent recomputation and README cross-check
│   ├── test_data_pipeline.py   data and training pipeline tests
│   ├── dmodel_local_check.py   local re-run of the d_model ablation row (hardware check)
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
