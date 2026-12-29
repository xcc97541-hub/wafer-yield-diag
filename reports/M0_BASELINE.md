# Day 2 M0 Baseline (Physics/Spectral Features + LightGBM) & Ablations

- Feature extraction elapsed: `0.0 s` (cached: `True`)

## Headline Comparison (Test Set)

| Experiment | Split | Feature Set | Macro-F1 | Defect Macro-F1 (8-cls) | Macro PR-AUC | Accuracy | ECE | Infer (ms/wafer) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m0_grouped_pure_physics` | `split_grouped` | `pure_physics` (56d) | **0.8792** | 0.8654 | 0.9427 | 0.9761 | 0.0094 | 0.0362 |
| `m0_grouped_with_size_shortcut` | `split_grouped` | `physics+dieSize` (60d) | **0.8925** | 0.8802 | 0.9463 | 0.9772 | 0.0089 | 0.0313 |
| `m0_naive_split_leakage_control` | `split_naive` | `pure_physics` (56d) | **0.8803** | 0.8665 | 0.9413 | 0.9773 | 0.0092 | 0.0377 |

## Per-Class Breakdown (`m0_grouped_pure_physics`, Leak-Free Test Set)

| Class | Support | Precision | Recall | F1 | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Center` | 644 | 0.9154 | 0.9410 | 0.9280 | 0.9829 |
| `Donut` | 83 | 0.8649 | 0.7711 | 0.8153 | 0.9131 |
| `Edge-Loc` | 779 | 0.7918 | 0.8934 | 0.8396 | 0.9286 |
| `Edge-Ring` | 1,453 | 0.9829 | 0.9883 | 0.9856 | 0.9994 |
| `Loc` | 539 | 0.7651 | 0.7736 | 0.7694 | 0.8650 |
| `Near-full` | 23 | 0.9200 | 1.0000 | 0.9583 | 0.9922 |
| `Random` | 130 | 0.8636 | 0.8769 | 0.8702 | 0.9554 |
| `Scratch` | 179 | 0.7765 | 0.7374 | 0.7564 | 0.8476 |
| `none` | 22,114 | 0.9927 | 0.9874 | 0.9900 | 0.9997 |

## Top 12 Features by Gain (`m0_grouped_pure_physics`)

| Rank | Feature | Gain |
| ---: | :--- | ---: |
| 1 | `cc_largest_fill_ratio` | 433,558.2 |
| 2 | `cc_largest_frac_of_fails` | 404,620.1 |
| 3 | `ring_fail_share_0` | 376,563.1 |
| 4 | `cc_largest_mean_r` | 371,427.2 |
| 5 | `ring_fail_share_2` | 286,948.7 |
| 6 | `ring_fail_rate_3` | 237,482.3 |
| 7 | `cc_largest_elongation` | 232,647.2 |
| 8 | `cc_largest_frac_of_valid` | 230,176.5 |
| 9 | `ring_fail_share_5` | 128,631.6 |
| 10 | `fail_rate` | 115,758.8 |
| 11 | `neighbor4_fail_excess` | 102,115.4 |
| 12 | `sector_max_to_mean` | 101,072.0 |
