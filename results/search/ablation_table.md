# Leave-one-out ablation of M8 (partial: stopped for time)

Computed from cached runs only (paired by seed; each seed fixes the train/val split). Validation decides
under the pre-registered rule in `docs/search_methodology.md`; test is reported only.

| Component removed from M8 | Seeds | Params without | Val acc without | Δ val (M8 − ablated) | Test acc without | Δ test | Per-component rule |
| :--- | :---: | ---: | :---: | :--- | :---: | :--- | :--- |
| *(none: full M8)* | 5/5 | 107,432 | 0.9656 | — | 0.9679 | — | — |
| STFT spectral branch (→ waveform patches only) | 5/5 | 88,710 | 0.9404 | +0.0252 ± 0.0056 (p = 0.011) | 0.9408 | +0.0271 ± 0.0019 (p = 0.00014) | keep |
| Time-shift augmentation | 5/5 | 107,432 | 0.9617 | +0.0039 ± 0.0024 (p = 0.18) | 0.9624 | +0.0055 ± 0.0025 (p = 0.097) | keep (Δ > 0) |
| Head size 32 (→ 256) | 2/5 | 568,872 | 0.9632 | +0.0049 (n = 2) | 0.9621 | +0.0042 (n = 2) | undecided (partial) |
| Training budget 300/30 (→ 150/10) | 0/5 | — | — | — | — | — | not run |
| `d_model` 128 (→ 32) | 0/5 | — | — | — | — | — | not run |
| 1 encoder block (→ 4) | 0/5 | — | — | — | — | — | not run |
| Post-norm (→ official layout) | 0/5 | — | — | — | — | — | not run (S03 already shows 0.620 → 0.924) |

Because four rows were not run, step 4 of the rule (training a combined simplified model M9) was **not
applied**; M8 remains the reported final model. Resume with
`powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Only ablation`.
