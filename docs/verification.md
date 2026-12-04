# Independent Verification of the FordA Results

The search pipeline's own controls ([`search_methodology.md`](search_methodology.md) §4) could share a
bug with the code they check. This document records a second, **independent** verification layer that
deliberately re-implements every check with different code paths.

| Script | What it re-implements | Output |
| :--- | :--- | :--- |
| [`scripts/verify_forda.py`](../scripts/verify_forda.py) | Data parsing (pandas, not `np.loadtxt`), split, metrics, exact McNemar (`math.comb`, not scipy), README parsing, leakage statistics | [`results/verification/forda_checks.json`](../results/verification/forda_checks.json) |
| [`scripts/reimpl_torch.py`](../scripts/reimpl_torch.py) | The final model (M8) in pure PyTorch: `torch.stft`, `nn.MultiheadAttention`, PyTorch default init, own training loop and early stopping, no Keras | built and parameter-checked; **not trained** (see §3) |

## 1. Checks (`verify_forda.py`): 19 / 19 pass

| Check | Result |
| :--- | :--- |
| TRAIN size and class counts equal the UCR archive (3,601: 1,846 / 1,755) | pass |
| TEST size and class counts equal the UCR archive (1,320: 681 / 639) | pass |
| Length 500, no NaN; SHA-256 of both files recorded | pass |
| Train/validation split is a partition of TRAIN (2,880 / 721) | pass |
| **No shifted-copy leakage** between TEST and TRAIN | pass (see §2) |
| All 45 stored test accuracies (9 milestones × 5 seeds) reproduce from raw predictions | pass |
| Every milestone's mean, 5-seed vote and McNemar p reproduce | pass (9 / 9) |
| Every number in the README Task 2 table (params, val, test mean ± sd) matches | pass |
| README headline (`0.968 ± 0.003`) matches the final milestone | pass |
| Label-shuffle control inside the 99% chance band (0.465–0.536) | pass (0.488) |

## 2. Shifted-copy leakage: a check that failed first, and why

FordA series are 500-sample windows of engine recordings. An exact-duplicate scan cannot detect a test
window that is a **time-shifted overlap** of a training window, so we computed, for every test series,
the maximum normalized circular cross-correlation over all 3,601 training series and all 500 lags.

The first version compared that maximum (best of 1.8 M candidates per test series, p99 `0.922`) with the
same statistic for single random train pairs (p99 `0.747`). It failed. **That comparison was unfair:** a
maximum over millions of candidates is naturally higher, and narrowband engine noise correlates strongly
with *any* signal sharing its dominant frequency once the lag is free.

The corrected null uses **phase-randomized surrogates**: each test series keeps its exact power spectrum but
gets random phases, so it cannot be a copy of anything, yet its harmonics still correlate at some lag.

| Statistic (best match over all train series and lags) | Real test series | Spectral surrogates |
| :--- | :---: | :---: |
| median | 0.748 | 0.733 |
| 99th percentile | 0.922 | 0.919 |
| maximum | 0.949 | 0.952 |

Real and surrogate distributions are indistinguishable, and none of the 25 strongest real pairs is a copy on
its overlapping (non-wrapped) segment (max Pearson `0.973`, below the `0.99` copy threshold). **No evidence of
leakage.** The high correlations come from the shared engine spectrum, not from copied windows. The lesson:
a leakage statistic needs a null model that matches the signal's spectral structure.

## 3. Pure-PyTorch reimplementation

The reimplementation has **107,432 parameters, identical to the Keras model**, which is a structural
equivalence check before any training.

**Not trained.** The runs were queued behind the shared-machine memory gate and the work was stopped before they started, so this check is incomplete. Run it with `powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Only verify`; results go to `results/verification/torch_reimpl.json`.

## 4. Data and training pipeline tests (`scripts/test_data_pipeline.py`): 18 / 18 pass

Targeted tests compare the real pipeline with small independent re-implementations:

| Test | Result |
| :--- | :--- |
| Permuted TRAIN rows keep their own labels (seeds 42, 46); TEST unpermuted; label map −1→0, 1→1 | pass |
| No exact or near-duplicate series **inside** TRAIN (would leak between our train and validation splits) | pass (closest pair 9.82, median 31.6) |
| STFT tokens equal a manual Hann-windowed log-\|rFFT\| of frames `[16i, 16i+32)` | pass (max diff 6e-6) |
| Waveform patch tokens and STFT frames align (30 each) | pass |
| Time shift is an exact per-sample circular roll and is off at inference; inference is deterministic | pass |
| Keras `EarlyStopping(restore_best_weights=True)` restores the best epoch even when `max_epochs` is reached | verified in the Keras 3.15.1 source (`on_train_end`) |
| Jena: train-period normalization, no window crosses a split, official offsets (label = row s + 792), 13 h horizon, delta target round-trips, sentinels removed, time features periodic | pass |
| Jena: no window spans a timestamp irregularity (7 in the CSV) | pass after the protocol v2 fix: 0 spanning windows; every kept window covers exactly 132 h ([`jena_audit.md`](jena_audit.md)) |
