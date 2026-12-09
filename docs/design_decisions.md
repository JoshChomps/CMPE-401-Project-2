# Design Decisions & Threats to Validity

Every choice below is intentional. This document lists the ones a reviewer might read as mistakes, the
evidence behind each, and what remains uncertain. Numbers are validation accuracy (the only selection
signal) unless marked *test*.

## 1. Final FordA architecture: choices that look unusual

| Choice | Why it looks odd | Why it is intentional | Evidence |
| :--- | :--- | :--- | :--- |
| `ff_dim = 4` at `d_model = 128` | A 32× bottleneck in the feed-forward block; Transformers normally use 4 × d_model | It is the official value, and widening it never helped once the residual stream was normalized (though `ff_dim × spectral tokens` was not re-tested after Round 3, an acknowledged greedy-search limit like the depth reversal) | S06 (d=32): 4 / 32 / 64 / 128 tie (0.924 / 0.920 / 0.922 / 0.920); R2 (d=128): 128 and 512 do not beat 4 (paired Δ −0.004, p = 0.27) |
| **No positional encoding** | Attention + mean pooling is permutation-invariant over tokens, so the model is a *bag of frames* | Each token already spans 32 samples (local waveform + its spectrum); FordA's class signal is spectral and shift-invariant | Positions *hurt* in both rounds: R2 learned PE −0.015 (p = 0.012), sinusoidal −0.037 (shared seed-42 screen); value-histogram control shows pointwise tokens without positions are useless, but 32-sample tokens are not pointwise |
| 1 encoder block | Shallow for a "Transformer" | Deeper stacks overfit 2,880 training series | R2 depth 2 −0.011 (p = 0.021), depth 3 −0.014 (means 0.929 / 0.927 vs 0.941); the S07 adoption itself was weak (p = 0.19). Ablation: with spectral tokens, 4 blocks scores slightly higher (Δ val −0.003, p = 0.24) at 2.9× the parameters; the rule keeps 1 block, and the reversal is reported as a depth × tokenizer interaction |
| LayerNorm over the 17 STFT bins of each frame | Removes each frame's overall loudness | Stabilizes the log-spectrum scale; loudness is still carried by the waveform branch, which is not normalized | The fused tokenizer beats both branches alone (see ablation) |
| Linear (no activation) patch embedding | Most CNN stems use non-linearities | Mirrors ViT/PatchTST patch projection; non-linear CNN stems were tested and did not help | R2 conv stems 0.935 vs 0.941 at 1.5–2× parameters |
| Circular time-shift augmentation | Wrapping creates a seam discontinuity | For a stationary engine-noise window the label does not depend on alignment; the seam is one sample in 500 | R3: +0.004 (p = 0.18, weak); ablation: removing it costs 0.004 val (p = 0.18), kept by the rule |
| 30 frames of 32 samples, stride 16 | `floor((500 − 32)/16) + 1 = 30` frames cover samples 0–495; the last 4 samples are unused | Keeps patch and STFT tokens aligned one-to-one without padding artefacts; 0.8% of each series is dropped | Applies identically to train/val/test |
| Post-norm FFN: dropout inside the FFN only | The original Transformer also applies dropout to the sub-layer output before the residual add | Keeps the official example's FFN (`Conv1D(ff) → Dropout → Conv1D(d)`) unchanged so only the norm placement differs between layouts | S03 compares layouts with identical FFNs |
| No jitter / scale augmentation | Common in time-series work | With log-spectral tokens, jitter lifts the noise floor of weak bins that the model never sees at test time (train/eval shift) | R3 scale+jitter collapsed to 0.516 (val loss rose from epoch 1 while train loss fell) |
| Training on 80% of TRAIN | Published FordA results train on all 3,601 series | The held-out 20% is the only selection signal; refitting on 100% after selection is possible but would add an untestable step | Reported as a protocol difference wherever published numbers appear |

## 2. Selection protocol: known weaknesses and how they are handled

| Threat | Status | Handling |
| :--- | :--- | :--- |
| **Noise winners**: greedy adoption with `MIN_GAIN = 0.002`, below the seed noise (sd ≈ 0.01) | Real: 4 adoptions had paired p = 0.18–0.40 ([decision audit](decision_audit.md)) | Settled by a rule committed before any result: the leave-one-out ablation keeps every component (budget, `d_model` and time shift Δ val +0.004 to +0.006, `d_model` confirmed on the local GPU; depth kept because 4 blocks is not simpler); only the two tokenizer branches are individually significant at p ≤ 0.011 ([table](../results/search/ablation_table.md)) |
| Path dependence of greedy search | Real: S01 judged tokenizers while the official norm layout blocked training | Round 2 re-tested 7 early axes under the repaired model; S01's choice held |
| Validation used for early stopping **and** selection | Makes validation scores optimistic | Test is never used for either; the final model's val (0.966) and test (0.968) agree, as they do at every milestone |
| Test-set exposure | The classical controls (1-NN, FFT-LR) and the determinism control computed test numbers before the final evaluation | No model-selection code reads test. The R3 motivation was originally phrased with the FFT-LR **test** figure (0.902); its **validation** figure is 0.903, so the decision did not depend on test data |
| Multiple comparisons in the final significance tests | 8 uncorrected tests | On the 5-seed paired t-test of test accuracy across milestones, M1 (`1.4e-6`), M2 (`1.2e-8`), M5 (`0.0061`), and M7 (`0.0013`) all survive Bonferroni (`α = 0.05/8 = 0.00625`). Note: random 80/20 splits overlap (~64% shared train, ~20% shared val), so repeated-split paired t-tests slightly understate variance relative to independent draws (Nadeau & Bengio 2003); M7 is therefore also backed by the 5-seed ablation (`p ≤ 0.011`) |
| One train/val split per seed | Selection noise | Each seed uses a different split; finalists confirmed on 3–5 splits |
| GPU non-determinism | Could make single runs unrepeatable | Near-deterministic: same-seed retraining shows ~`1e-3` loss drift after epoch 7 and a 1/721 val difference (`0.956` vs `0.957`), while producing 100% identical test predictions for seed 42. Re-exporting seeds 43–46 reproduced 98.5–99.9% of their test predictions |
| Ablation rows trained on Colab GPUs | A different GPU gives a different realization of the same seed | Re-training M8 on a Colab L4 moved val by −0.003 to −0.006, so smaller differences on Colab rows are treated as noise; the one decision that close (`d_model`, run on a T4) did not change when I re-ran it locally (Δ val +0.0044, p = 0.083) |
| Shared GPU/CPU with unrelated jobs | Timing noise | Parameter counts are the cost measure; seconds per epoch are indicative only |
| TF32 matmul (search) vs FP32 (Task 1) | Tiny numeric differences | The engine reproduces the Task 1 baseline exactly (58 epochs, val 0.5160) |

## 3. Jena Climate protocol choices (audit)

| Choice | Why |
| :--- | :--- |
| Chronological 70/15/15 split with a test period | The official example has no test split; a random split would leak future weather into training |
| Normalization from the training period only | Using later periods' statistics leaks information |
| Target = temperature 13 h after the last observed input (official offset) | The official code labels row `s + past + future`; the last input row is `s + past − step`, i.e. 78 rows = 13 h. I keep the official definition and state it explicitly |
| MAE and RMSE in °C, selection on validation MAE | The official example reports only normalized MSE (1.0 ≈ 8.6 °C); MAE in °C is interpretable, and the test split is read only for reporting |
| Ridge regression as a required reference | A linear model on the same window reaches 2.12 °C test MAE and beats the official LSTM (2.38 °C), so beating persistence alone is not evidence of a useful LSTM |
| Drop windows that span a timestamp irregularity (protocol v2) | The CSV has 7 irregular steps; row-offset windows across them had wrong horizons (1.3% of windows, ≤ 0.013 °C MAE impact). v2 requires every step in a window to be 10 min and versions the run hash so v1 and v2 runs never mix |
| Train in chronological batch order (protocol v3) | Keras' `fit(shuffle=True)` default had been reshuffling my `PyDataset` batches every epoch, while the official `tf.data` pipeline does not shuffle. v3 passes `shuffle=False` and shuffles only when a run sets `shuffle`. It moved the official LSTM from 2.04 to 2.38 °C test MAE, so it decides the headline result; references do not depend on training order and are unchanged. Guarded by `scripts/test_data_pipeline.py` |
