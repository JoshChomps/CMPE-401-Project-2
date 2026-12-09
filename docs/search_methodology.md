# Task 2 Methodology: Controlled, Validation-Only Search on the FordA Transformer

This document defines how every Task 2 modification is tested, why the protocol is
trustworthy, and which threats to validity remain. The stage-by-stage numbers are in
[`search_log.md`](search_log.md) (auto-generated); the code is in
`src/classification/{engine,search,controls,report}.py`.

## 1. Why FordA / the Transformer

Task 2 requires at least three modifications to **one** baseline. The FordA Transformer
is the more informative choice: the official model does not learn at all in Keras 3
(Task 1A: test accuracy `0.5159` = majority class), and the cause is an identifiable
architectural defect (1-channel `LayerNormalization` ≡ 0, see
[`architecture.md`](architecture.md) §3.1). Improvements therefore test real
hypotheses about sequence modelling rather than tuning noise.

## 2. Experimental protocol (identical for every run)

| Element | Setting | Why |
| :--- | :--- | :--- |
| Data | Official UCR `FordA_TRAIN` (3,601) / `FordA_TEST` (1,320) | Standard benchmark split; enables literature comparison |
| Validation | TRAIN permuted with the run seed, last 20% held out (2,880 / 721) | Byte-identical to the official `validation_split=0.2` |
| Training | Up to 150 epochs, `EarlyStopping(val_loss, patience=10, restore_best_weights)` | Official protocol for every variant until stage S17, which tested the training budget itself and adopted 300 epochs / patience 30 for all later stages |
| Selection metric | Validation accuracy at the restored epoch | Test set must never drive a decision |
| Test set | Evaluated after every run, **stored but never read by the search code** | Reported post hoc only |
| Seeds | Screen with seed 42; finalists re-run with seeds 43–44 (Round 1) or 43–46 (Rounds 2–3) | Each seed = new init **and** new train/val split |
| Caching | Runs keyed by `(sha1(config), seed)` | Resumable; identical configs are never re-trained |

### Greedy coordinate search

Each stage changes **one design axis** around the current best configuration (the
*incumbent*), so every decision is a controlled one-factor comparison:

1. Screen every option (incumbent included) with seed 42, on the same split.
2. Options within **0.015** of the best screen score (~1.3 binomial standard errors
   on 721 validation series) and the incumbent are re-run with seeds 43 and 44 (43–46 in Rounds 2–3).
3. The option with the highest multi-seed mean validation accuracy wins, **unless** its
   gain over the incumbent is < 0.002, in which case the incumbent is kept: a change
   has to earn its place.

Stage order follows the dependency chain implied by theory: the representation first
(tokenizer, positions, normalization), then capacity (heads, FFN, depth, width,
pooling), then optimization and regularization (dropout, LR, schedule, weight decay,
batch size, augmentation, label smoothing).

### Three rounds

| Round | Stages | Purpose | Seeds per finalist |
| :--- | :--- | :--- | :---: |
| 1 | S01–S17 | One pass over every axis, starting from the official baseline | 3 |
| 2 | R2_* | Re-test early axes under the repaired model (greedy search is path-dependent: S01 judged tokenizers while the official norm layout still blocked training); end with an **Occam step** | 5 |
| 3 | R3_* | Evidence-driven: the FFT control showed the class signal is spectral, so test spectrogram (STFT) tokens and a waveform + spectrum hybrid | 5 |

**Occam step.** When several options are statistically tied, the smallest model whose
mean is no worse than the incumbent's by more than `MIN_GAIN` wins. This is applied
only to capacity axes (head size) after S04 showed key_dim 32 ≈ 256.

**Spectral tokens.** `STFTTokens` computes a Hann-windowed log-magnitude STFT with the
same frame size/stride as the patch tokenizer (`keras.ops.stft`), so each token is
one frame's spectrum (17 bins for 32-sample frames). The `patch_stft` hybrid
concatenates the linear waveform patch embedding with the (layer-normalized)
spectrum of the same frame and projects both to `d_model`: magnitude carries the
frequency content; the waveform branch keeps phase/transient shape that the
magnitude spectrum discards.

### Pre-registered final-model rule (written 2026-12-02, committed before any ablation result)

The decision audit ([`decision_audit.md`](decision_audit.md)) shows that four adopted changes
(1 block, `d_model` 128, 300/30 training budget, time-shift augmentation) won by less than the
seed noise (paired-t p = 0.18–0.40). Greedy adoption with a small `MIN_GAIN` can keep noise winners,
so the final model is settled by a **leave-one-out ablation** of M8 under this rule, fixed in advance:

1. For each adopted component C, train A_C = M8 with only C reverted, on seeds 42–46 (paired with M8).
2. Δ_C = mean over seeds of val_acc(M8) − val_acc(A_C).
3. If Δ_C > 0 → **keep** C. If Δ_C ≤ 0 **and** A_C is simpler (fewer parameters or a smaller training
   budget) → **revert** C (the same Occam principle as R2). If Δ_C ≤ 0 and A_C is not simpler → keep C.
4. Apply all reversions together as M9 and train it on seeds 42–46. M9 becomes the final model if its
   mean validation accuracy is ≥ M8's − 0.002 (`MIN_GAIN`); otherwise M8 stays final.
5. Test accuracy is reported for every ablation but is **not** an input to steps 1–4.

**Outcome.** All seven rows ran on seeds 42–46 (split across the local GPU and Colab L4/T4 when the local GPU was busy; the per-run hardware is in the table). Step 3 keeps every component: Δ_C > 0 for six of them, and for depth (Δ = −0.003, p = 0.24) the ablated model with 4 blocks is not simpler. No reversion, so step 4 does not apply and **M8 is the final model**. Re-training M8 on Colab L4 (Ada, TF32) with its own seeds moved validation by −0.006 / −0.003, so Δ below ~0.005 on Colab rows is within hardware noise. Note that T4 (Turing, no TF32) was not separately hardware-checked, and 2 of 5 `d_model=32` seeds hit the 300-epoch cap while still improving (best epochs 289 and 280). The only decision a hardware gap could flip is `d_model`: its Δ (+0.005, all on T4) is about the size of the L4 − local gap, and 32 is the simpler option. Subtracting that gap as if it were a fixed offset would leave Δ ≈ +0.001, so I re-ran this row on the local GPU (`scripts/dmodel_local_check.py`, seeds 42–46): Δ = +0.0044 ± 0.0019 (p = 0.083) against +0.0053 on the T4, and the rule keeps 128. The T4 turned out unbiased for this row (local − T4 val +0.0008 ± 0.0013; same stopping epoch on every seed; 99.4–99.8% identical test predictions), and seeds 44–45 hit the epoch cap locally too (`results/search/dmodel_local_check.json`). The same offset runs the other way for depth: 4 blocks (all on L4) may lead M8 by about 0.007 on local hardware rather than 0.003, which changes nothing because the 4-block model is not simpler. The paired t-tests on off-local rows pair a local M8 run with a Colab run, so their p-values include the hardware difference; the training-budget row (p = 0.043; local ×2, T4 ×3) is the clearest case. Decisions use the sign of the mean Δ, not these p-values. Table: [`results/search/ablation_table.md`](../results/search/ablation_table.md).

## 3. Theory-driven hypotheses (with the data checks that back them)

| # | Hypothesis | Evidence before training |
| :--- | :--- | :--- |
| H1 | The official model cannot learn: LN over 1 channel outputs the constant `β`, so the encoder computes `x + const`, and GAP of a z-normalized series is ≈ 0 for every sample. | Probe: LN output std `0.0` under both torch and TF backends; FordA per-series mean ≤ `1e-8`, std `0.999` (controls). |
| H2 | Pointwise embedding alone is insufficient: without positions, self-attention + GAP is permutation-invariant, so the model can only use the **multiset of sample values**. | A logistic regression on 40-bin value histograms scores `0.514` test (chance). |
| H3 | Class information is mostly spectral and shift-invariant, so local-context tokens (conv / patch) should work, positions should matter little, and time-shift augmentation should be label-preserving. | Log-|FFT| + logistic regression scores `0.903` on validation (`0.902` test); 1-NN Euclidean (shape alignment) only `0.685` validation (`0.663` test). |
| H4 | Patch tokens (stride s) cut the sequence from 500 to ~500/s tokens: attention cost falls by ~s², which allows wider and deeper models within the same budget. | `O(L²)` attention; measured sec/epoch in `efficiency.png`. |

## 4. Red-team checklist (legitimacy controls)

| Threat | Control | Result |
| :--- | :--- | :--- |
| Train/test leakage | Nearest-train-neighbour distance for every test series | 0 exact, 0 near duplicates (min distance 9.77 vs median 31.6) |
| Test-set selection bias | Search code reads only `record["val"]`; leaderboard CSV omits test metrics | By construction |
| Validation overfitting from many comparisons | 3-/5-seed confirmation; MIN_GAIN rule; final multi-seed test evaluation | Val 0.966 vs test 0.968 for the final model; val ≈ test at every milestone |
| Seed luck | Mean ± sd over seeds; paired t-test (and McNemar) on test predictions for the final comparison | Final: 0.968 ± 0.003 (5 seeds); M1, M2, M5, M7 significant on 5-seed paired t |
| Label/evaluation bug | Label-shuffle control: final config trained on permuted labels must give ~50% | val 0.481 / test 0.488 |
| GPU non-determinism | Re-train the identical (config, seed) and compare predictions | Seed 42: 100% identical test predictions (near-deterministic: ~`1e-3` loss drift after ep 7; val 0.956 vs 0.957). Re-exporting seeds 43–46 reproduced 98.5–99.9% of their test predictions |
| Data pipeline correctness | 1-NN Euclidean on our split vs the UCR-published value (~0.665) | `0.663`, consistent |
| Class imbalance inflating accuracy | Class ratio train/val/test = 0.488 / 0.484 / 0.484; also report macro-F1 and ROC-AUC | Balanced |
| Augmentation leaking into evaluation | Augmentation is a model layer that is the identity when `training=False` (unit-checked) | Verified |
| Path dependence of greedy search | Stage order fixed in advance by theory; a second pass revisits key axes | Round 2 re-tested tokenizer/positions/norm/depth/FFN/LR/augmentation: S01's choice confirmed |
| Published-number reproduction | Re-run the keras.io page version (`channels_first` pooling) and the same without the encoder | 93,130 params, test 0.845 (page conclusion: ~0.85); without encoder 0.870 |

## 5. Known limitations

* **Greedy ≠ global.** Coordinate search can miss interactions (e.g. LR × batch size).
  Round 2 re-tests early axes under the repaired model, and the leave-one-out ablation re-tests every
  adopted component in the final model; interactions such as depth × tokenizer still surfaced only there.
* **Wall-clock time is indicative only.** The GPU (RTX 4060 Laptop) was shared with
  unrelated jobs during the search; parameter counts are the reliable cost measure.
* **TF32 matmul** is enabled for all search runs (not for the Task 1 baseline run).
* **Single validation split per seed.** 721 series give a standard error of ~1.1 pp
  at 90% accuracy; differences below ~1.5 pp at one seed are treated as noise.
* `params` counts include non-trainable sinusoidal buffers (500/s × d_model values).
