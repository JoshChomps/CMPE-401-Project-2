| Component removed from M8 | Params without | Val acc without | Δ val (M8 − ablated) | Test acc without | Δ test | Hardware | Rule decision |
| :--- | ---: | :---: | :--- | :---: | :--- | :--- | :--- |
| *(none: full M8)* | 107,432 | 0.9656 | — | 0.9679 | — | local | — |
| time-shift augmentation | 107,432 | 0.9617 | +0.0039 ± 0.0024 (p=0.18) | 0.9624 | +0.0055 ± 0.0025 (p=0.097) | local | keep |
| STFT spectral branch (-> waveform patches only) | 88,710 | 0.9404 | +0.0252 ± 0.0056 (p=0.011) | 0.9408 | +0.0271 ± 0.0019 (p=0.00014) | local | keep |
| head size 32 (-> 256) | 568,872 | 0.9648 | +0.0008 ± 0.0030 (p=0.79) | 0.9642 | +0.0036 ± 0.0021 (p=0.16) | local ×2, L4 ×3 | keep |
| training budget 300/30 (-> 150/10) | 107,432 | 0.9592 | +0.0064 ± 0.0022 (p=0.043) | 0.9609 | +0.0070 ± 0.0028 (p=0.071) | local ×2, T4 ×3 | keep |
| d_model 128 (-> 32) | 24,392 | 0.9603 | +0.0053 ± 0.0028 (p=0.13) | 0.9630 | +0.0048 ± 0.0030 (p=0.19) | T4 | keep |
| 1 encoder block (-> 4) | 310,580 | 0.9689 | -0.0033 ± 0.0024 (p=0.24) | 0.9735 | -0.0056 ± 0.0022 (p=0.06) | L4 | keep (ablation not simpler) |
| post-norm (-> official layout) | 107,432 | 0.9595 | +0.0061 ± 0.0030 (p=0.11) | 0.9624 | +0.0055 ± 0.0028 (p=0.13) | T4 | keep |
| *waveform branch removed (STFT tokens only)* (informative) | 86,824 | 0.9398 | +0.0258 ± 0.0028 (p=0.0008) | 0.9380 | +0.0298 ± 0.0020 (p=0.00011) | L4 | — |

No component met the reversion criterion: **M8 is the final model.**

Hardware check (M8 re-trained on Colab, same seed as its local run; Colab − local): seed 42 (L4): val -0.0055, test +0.0000, 98.5% identical test predictions; seed 43 (L4): val -0.0028, test +0.0030, 98.2% identical test predictions. A different GPU gives a different realization of the same seed, of about seed-noise size, so |Δ val| below ~0.005 on rows trained off the local machine is not distinguishable from hardware. Note: the hardware check used Colab L4 (Ada, TF32), whereas T4 (Turing, no TF32) was not separately checked, and 2 of 5 `d_model=32` seeds hit the 300-epoch cap while still improving (best epochs 289 and 280).

Local re-run of the `d_model` row (`scripts/dmodel_local_check.py`, NVIDIA GeForce RTX 4060 Laptop GPU, seeds 42–46), the only decision a hardware offset could flip: Δ val (M8 − d_model 32, both local) +0.0044 ± 0.0019 (p=0.083), Δ test +0.0048 ± 0.0039 (p=0.28), so the rule still keeps d_model 128. Local − T4 val +0.0008 ± 0.0013; each seed stopped at the same epoch on both GPUs and 99.4%–99.8% of test predictions are identical, so the T4 row was not biased. The cap note holds locally too (best epochs 289 and 296 of 300).
