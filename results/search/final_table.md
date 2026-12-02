| Milestone | Change adopted | Params | Val acc | Test acc (5 seeds) | Macro-F1 | ROC-AUC | 5-seed vote | McNemar p vs prev |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | Official Keras baseline | 29,258 | 0.5068 | 0.5159 Â± 0.0000 | 0.3403 | 0.4952 | 0.5159 | â€” |
| M1 | S01_tokenizer: embed=patch, d_model=32, patch_size=32, patch_stride=16 | 543,922 | 0.6097 | 0.6056 Â± 0.0044 | 0.6003 | 0.6483 | 0.6098 | 4.3e-07 |
| M2 | S03_norm_layout: embed=patch, d_model=32, patch_size=32, patch_stride=16, norm_layout=post | 543,922 | 0.9293 | 0.9385 Â± 0.0010 | 0.9385 | 0.9811 | 0.9439 | 1.7e-100 |
| M3 | S07_depth: embed=patch, d_model=32, patch_size=32, patch_stride=16, norm_layout=post, num_transformer_blocks=1 | 140,134 | 0.9343 | 0.9409 Â± 0.0060 | 0.9409 | 0.9806 | 0.9485 | 0.25 |
| M4 | S08_d_model: embed=patch, d_model=128, patch_size=32, patch_stride=16, norm_layout=post, num_transformer_blocks=1 | 550,150 | 0.9365 | 0.9414 Â± 0.0020 | 0.9413 | 0.9817 | 0.9462 | 0.022 |
| M5 | S17_training_budget: embed=patch, d_model=128, patch_size=32, patch_stride=16, norm_layout=post, num_transformer_blocks=1, max_epochs=300, early_stopping_patience=30 | 550,150 | 0.9406 | 0.9441 Â± 0.0018 | 0.9441 | 0.9826 | 0.9470 | 0.25 |
| M6 | R2_occam_head_size: embed=patch, d_model=128, patch_size=32, patch_stride=16, norm_layout=post, head_size=32, num_transformer_blocks=1, max_epochs=300, early_stopping_patience=30 | 88,710 | 0.9409 | 0.9441 Â± 0.0032 | 0.9441 | 0.9829 | 0.9447 | 0.79 |
| M7 | R3_spectral_tokens: embed=patch_stft, d_model=128, patch_size=32, patch_stride=16, norm_layout=post, head_size=32, num_transformer_blocks=1, max_epochs=300, early_stopping_patience=30 | 107,432 | 0.9617 | 0.9624 Â± 0.0035 | 0.9624 | 0.9899 | 0.9705 | 0.0095 |
| M8 | R3_augment: embed=patch_stft, d_model=128, patch_size=32, patch_stride=16, norm_layout=post, head_size=32, num_transformer_blocks=1, max_epochs=300, early_stopping_patience=30, aug_shift=True | 107,432 | 0.9656 | 0.9679 Â± 0.0032 | 0.9679 | 0.9923 | 0.9727 | 0.47 |
