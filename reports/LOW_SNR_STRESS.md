# Day 4 Low-SNR Random-Die Noise Stress Test

- Test set size (leak-free `split_grouped`): `25,944` wafers

| Model | 0% Noise Macro-F1 | 5% Noise Macro-F1 | 10% Noise Macro-F1 | 20% Noise Macro-F1 | Drop (0%->20%) | 20% Noise ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m0_lgbm_pure_physics` | 0.8792 | 0.8327 | 0.7421 | 0.5065 | -0.3727 | 0.0946 |
| `m1_coord_resnet_full` | 0.8911 | 0.8586 | 0.7956 | 0.5894 | -0.3017 | 0.0910 |
| `m2_hybrid_vit_full` | 0.8897 | 0.8432 | 0.7891 | 0.5800 | -0.3098 | 0.0819 |
