# Day 3 PyTorch GPU Models (M1 Coord-ResNet-SE & M2 Hybrid ViT) & Ablations

- Hardware: `NVIDIA L4` (CUDA: `True`)

## Headline Test-Set Comparison (Leak-Free `split_grouped`)

| Experiment | Arch | Params | Coord | D4 | Loss | Macro-F1 | Defect-8 Macro-F1 | Macro PR-AUC | Accuracy | ECE | GPU bs=1 (ms) | GPU bs=256 (w/s) |
| :--- | :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1_coord_resnet_full` | `coord_resnet` | 1.97M | Y | Y | `cb_focal` | **0.8923** | 0.8799 | 0.9475 | 0.9799 | 0.0445 | 6.629 | 8,716 |
| `m1_ablation_no_coord` | `coord_resnet` | 1.97M | N | Y | `cb_focal` | **0.8993** | 0.8877 | 0.9577 | 0.9811 | 0.0408 | - | - |
| `m1_ablation_no_d4` | `coord_resnet` | 1.97M | Y | N | `cb_focal` | **0.8770** | 0.8627 | 0.9366 | 0.9788 | 0.0070 | - | - |
| `m1_ablation_plain_ce` | `coord_resnet` | 1.97M | Y | Y | `plain_ce` | **0.9006** | 0.8891 | 0.9568 | 0.9822 | 0.0020 | - | - |
| `m2_hybrid_vit_full` | `hybrid_vit` | 0.96M | Y | Y | `cb_focal` | **0.8896** | 0.8769 | 0.9437 | 0.9788 | 0.0515 | 4.738 | 52,053 |

## Per-Class Breakdown (`m1_coord_resnet_full`)

| Class | Support | Precision | Recall | F1 | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Center` | 644 | 0.9349 | 0.9596 | 0.9471 | 0.9877 |
| `Donut` | 83 | 0.8296 | 0.8795 | 0.8538 | 0.9356 |
| `Edge-Loc` | 779 | 0.8351 | 0.9166 | 0.8739 | 0.9476 |
| `Edge-Ring` | 1,453 | 0.9862 | 0.9862 | 0.9862 | 0.9995 |
| `Loc` | 539 | 0.8292 | 0.8108 | 0.8199 | 0.9079 |
| `Near-full` | 23 | 0.9167 | 0.9565 | 0.9362 | 0.9876 |
| `Random` | 130 | 0.8810 | 0.8538 | 0.8672 | 0.9366 |
| `Scratch` | 179 | 0.7446 | 0.7654 | 0.7548 | 0.8257 |
| `none` | 22,114 | 0.9933 | 0.9893 | 0.9913 | 0.9997 |

## Per-Class Breakdown (`m2_hybrid_vit_full`)

| Class | Support | Precision | Recall | F1 | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Center` | 644 | 0.9290 | 0.9550 | 0.9418 | 0.9868 |
| `Donut` | 83 | 0.8415 | 0.8313 | 0.8364 | 0.9166 |
| `Edge-Loc` | 779 | 0.8269 | 0.9012 | 0.8624 | 0.9413 |
| `Edge-Ring` | 1,453 | 0.9763 | 0.9931 | 0.9847 | 0.9994 |
| `Loc` | 539 | 0.8324 | 0.7922 | 0.8118 | 0.8929 |
| `Near-full` | 23 | 0.9200 | 1.0000 | 0.9583 | 1.0000 |
| `Random` | 130 | 0.8692 | 0.8692 | 0.8692 | 0.9490 |
| `Scratch` | 179 | 0.7217 | 0.7821 | 0.7507 | 0.8076 |
| `none` | 22,114 | 0.9932 | 0.9886 | 0.9909 | 0.9996 |
