# wafer-yield-diag

**End-to-End Semiconductor Wafer Map Defect Detection, Controlled Ablation & Low-SNR Stress Benchmark, and DuckDB SQL Yield Diagnostics Pipeline (`WM-811K`)**

> Every metric, audit count, latency figure, SQL table, and plot in this repository was produced from real runs on **WM-811K (`811,457` wafers / `46,293` lots)** on **NVIDIA L4 GPU + High-RAM**, backed by machine-generated JSON logs under `reports/metrics/` and 15 passing `pytest` unit/integration tests.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw WM-811K\n(LSWMD.pkl, 811,457 wafers)"] --> B["Day 1: PandasCompatUnpickler\n& Integrity/Leakage Audit"]
    B --> C["wafer_meta.parquet\n(Full 811K Metadata)"]
    B --> D["RaggedWaferStore (CSR)\n172,948 Original-Res Maps"]
    B --> E["Dual-Channel 64x64 Cache\n[valid_mask, fail_mask]"]

    D --> F["Day 2: 56-dim Physics/FFT/\nRadon/Morphology Features"]
    F --> G["M0 LightGBM\n+ Leakage & dieSize Ablations"]

    E --> H["Day 3: GPU VRAM FastTensorLoader\n+ Vectorized D4 Augmentation"]
    H --> I["M1 Coord-ResNet-SE (1.97M)\n+ No-Coord / No-D4 / Plain-CE"]
    H --> J["M2 Hybrid CNN-ViT (0.96M)\n+ GPU/CPU Latency Benchmark"]

    G & I & J --> K["Day 4: Low-SNR Noise Stress\n(0% / 5% / 10% / 20% Random Fails)"]
    C & I --> L["Day 4: 5 DuckDB SQL Queries\n(Lot Rollup / Causal SPC / FOUP / Pareto)"]
    I & D --> M["Day 5: Grad-CAM Attribution\n& BAD_CASE_ANALYSIS.md"]
```

---

## Verified Key Findings (Zero Fabricated Numbers)

### 1. Data Integrity & Leakage Audit (`reports/DATA_AUDIT.md`)
- **Dataset**: `811,457` wafers across `46,293` lots (`172,948` clean labeled wafers across `344` unique resolutions; `638,507` unlabeled wafers retained for SQL yield/drift monitoring; `2` degenerate tiny maps excluded; `0` invalid pixels; `989.5x` imbalance between `none` `147,429` and `Near-full` `149`).
- **Hidden Cross-Lot Duplicate Leakage Uncovered**:
  - Official `trianTestLabel` shares `0` lot names yet leaks **`91` exact non-trivial defect map hashes (`182` wafers)** across Training and Test.
  - Naive wafer-level random splitting (`split_naive`) leaks **`21,664` shared lot pairs** and **`40` defect hashes**.
  - Our **Union-Find Lot+Hash Grouped Proportional LPT Split (`split_grouped`)** achieves **`0` lot overlap**, **`0` non-trivial defect hash overlap**, and exact **`70.0% / 15.0% / 15.0%`** balance across all 9 classes (`121,057 / 25,947 / 25,944`).

### 2. Model Comparison & Controlled Ablations (Leak-Free Test Set, `n = 25,944`)

| Model / Ablation | Params / Feats | Split | Coord | D4 | Loss | 9-Cls Macro-F1 | 8-Defect Macro-F1 | Macro PR-AUC | Accuracy | ECE (↓) | GPU bs=1 (ms) | GPU bs=256 (w/s) | CPU bs=1 (ms) |
| :--- | :--- | :--- | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0 LightGBM (Pure Physics)` | 56d scale-inv | `grouped` | - | - | balanced | 0.8792 | 0.8654 | 0.9427 | 0.9761 | 0.0094 | - | - | **0.036** |
| `M0 LightGBM (+dieSize Shortcut)` | 60d (+4 dim) | `grouped` | - | - | balanced | 0.8925 | 0.8802 | 0.9463 | 0.9772 | 0.0089 | - | - | 0.031 |
| `M0 LightGBM (Naive Leak Control)` | 56d scale-inv | `naive` | - | - | balanced | 0.8803 | 0.8665 | 0.9413 | 0.9773 | 0.0092 | - | - | 0.038 |
| **`M1 Coord-ResNet-SE (Plain CE)`** | **1.97M** | `grouped` | Y | Y | `plain_ce` | **0.9006** | **0.8891** | 0.9568 | **0.9822** | **0.0020** | - | - | - |
| `M1 ResNet-SE (No CoordConv)` | 1.97M | `grouped` | N | Y | `cb_focal` | 0.8993 | 0.8877 | **0.9577** | 0.9811 | 0.0408 | - | - | - |
| `M1 Coord-ResNet-SE (Full)` | 1.97M | `grouped` | Y | Y | `cb_focal` | 0.8923 | 0.8799 | 0.9475 | 0.9799 | 0.0445 | 6.629 | 8,716 | 10.265 |
| `M1 Coord-ResNet-SE (No D4 Aug)` | 1.97M | `grouped` | Y | N | `cb_focal` | 0.8770 | 0.8627 | 0.9366 | 0.9788 | 0.0070 | - | - | - |
| **`M2 Hybrid CNN-Transformer`** | **0.96M** | `grouped` | Y | Y | `cb_focal` | 0.8896 | 0.8769 | 0.9437 | 0.9788 | 0.0515 | **4.738** | **52,053** | **3.802** |

**Four Non-Obvious Empirical Takeaways**:
1. **`dieSize` Shortcut Quantified (`+1.33%` Macro-F1)**: Adding just 4 raw wafer-dimension features (`H, W, aspect, log_valid_dies`) artificially inflates M0 Macro-F1 from `0.8792 -> 0.8925`, confirming resolution-shortcut bias in WM-811K.
2. **Dihedral $D_4$ Symmetry is the Strongest Inductive Bias (`-1.53%` to `-2.36%` without D4)**: Dropping $D_4$ rotation/flip augmentation drops test Macro-F1 to `0.8770` while train loss overfits to `0.0017`.
3. **Plain CE Beat CB-Focal on Both Clean Macro-F1 (`0.9006`) and Calibration (`ECE = 0.0020`, 22x better)**: Focal/weight reweighting pushed false positives out of the 85% `none` class and distorted posterior calibration.
4. **CoordConv vs Translation-Invariant `Scratch` (`+5.05%` Scratch F1 without CoordConv)**: Removing `(x, y, r)` improved `Scratch` F1 from `0.7548 -> 0.8053` (`Recall = 0.8436`), because `valid_die_mask` already gives circular boundary context while preserving convolutional translation equivariance for arbitrary-location scratches.
5. **M2 Hybrid ViT Throughput Advantage**: At half the parameters (`0.96M`), M2 runs **6.0x faster GPU batch throughput (`52,053 wafers/s`)** and **6.9x faster CPU batch throughput (`1,268 wafers/s`)**, and achieves **1.0000 PR-AUC on `Near-full`** and highest `Scratch` recall (`0.7821`) among full models.

![Model and Ablation Comparison](reports/figures/fig01_model_ablation_comparison.png)

### 3. Low-SNR Random-Die Noise Stress Test (`reports/LOW_SNR_STRESS.md`)

Injecting controlled random healthy-die failures (`1 -> 2`) on the `25,944` test wafers simulates elevated fab baseline defect density:

| Model | 0% Noise F1 | 5% Noise F1 | 10% Noise F1 | 20% Noise F1 | Drop (0%→20%) | 20% Noise ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0 LightGBM (Pure Physics)` | 0.8792 | 0.8327 | 0.7421 | 0.5065 | -0.3727 | 0.0946 |
| **`M1 Coord-ResNet-SE`** | **0.8911** | **0.8586** | **0.7956** | **0.5894** | **-0.3017** | 0.0910 |
| `M2 Hybrid CNN-Transformer` | 0.8897 | 0.8432 | 0.7891 | 0.5800 | -0.3098 | **0.0819** |

At `20%` injected random noise, deep spatial models outperform handcrafted physics/morphology features by **`+8.29%` Macro-F1** (`0.5894` vs `0.5065`), because random failures percolate across the 2D wafer grid and break connected-component morphology features (`cc_largest_fill_ratio`, `cc_largest_frac_of_fails`, `neighbor4_fail_excess`).

![Low-SNR Degradation and Calibration Drift](reports/figures/fig02_low_snr_degradation.png)

![Confusion Matrices](reports/figures/fig03_confusion_matrices.png)

### 4. DuckDB SQL Semiconductor Yield & Drift Diagnostics (`sql/` & `reports/SQL_YIELD_DIAGNOSTICS.md`)

Executed directly over all `811,457` wafers (`wafer_meta.parquet`) in ~1.5 seconds via DuckDB:
1. **FOUP Slot 1–25 Edge-Slot Yield Penalty (`sql/03_foup_slot_effect.sql`)**: Across `811,455` wafers in standard 25-wafer FOUPs, **Slot 25 (`TOP_EDGE`, `n = 32,049`) suffers a `-0.409` percentage-point yield drop (`z = -6.85σ`)** and the highest `Scratch` rate (`0.935%`, `+36%` above interior slots); **Slots 1–2 (`BOTTOM_EDGE`)** also drop `-0.131 pp` (`z = -2.22σ`) and `-0.198 pp` (`z = -3.34σ`).
2. **Yield Loss Pareto Decomposition (`sql/04_systematic_vs_random.sql`)**: Separating systematic excess die loss from product-specific random `none` baselines identifies **`Edge-Ring` as the #1 actionable yield killer (`2.74M` systematic excess lost dies, `93.38%` systematic share)**, followed by `Edge-Loc` (`621K`) and `Center` (`370K`).
3. **Causal 20-Lot Rolling SPC Drift Alerts (`sql/02_product_drift_spc.sql`)**: Strictly causal window (`ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING`) flags **`181` severe `<= -3σ` lot excursions** (e.g., `lot44555` on reticle `41x41` plunging from `95.2%` baseline to `13.5%`, `z = -156.6σ`).
4. **Unlabeled Pool Excursion Triage (`sql/05_unlabeled_monitoring.sql`)**: Automatically screens the `638,507` unlabeled wafers and routes catastrophic lots (`lot3297`, 25 wafers @ `0%` yield, `92,375` lost dies) into `IMMEDIATE_HOLD`.

![DuckDB SQL Yield Engineering Dashboard](reports/figures/fig04_sql_yield_diagnostics.png)

### 5. Honest Failure Analysis (`reports/BAD_CASE_ANALYSIS.md`)
Full visual and quantitative root-cause analysis of `521` test errors with Grad-CAM overlays ([fig05_bad_cases_gradcam.png](reports/figures/fig05_bad_cases_gradcam.png)), isolating WM-811K label noise (`ID 414449`, `ID 789973`), continuous radial boundaries, compound `Random + Edge-Loc` defects, and `64x64` thin-scratch dilution.

---

## Reproducibility & Repository Layout

```bash
# 1. Install package + dev/ML dependencies
pip install -e ".[ml,dev]"

# 2. Run all 15 unit & integration tests (data schema, physics sanity, PyTorch, DuckDB SQL)
pytest -v

# 3. Reproduce the full Day 1 -> Day 5 pipeline in one command
bash scripts/run_p1_all.sh
```

Or run directly on Google Colab GPU via [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb).

- `configs/`: YAML configs (`data.yaml`, `baseline_lgbm.yaml`, `train_torch.yaml`)
- `src/wafer_diag/`: Modular library (`utils/`, `data/`, `features/`, `models/`, `engine/`, `diagnostics/`)
- `sql/`: 5 production-style DuckDB SQL yield/SPC/FOUP/Pareto queries
- `scripts/`: Reproducible CLI entrypoints (`01_prepare_data.py` → `05_export_bad_cases.py`, `run_p1_all.sh`)
- `tests/`: 15 automated unit & integration tests
- `reports/`: Machine-generated JSON logs (`metrics/`), CSV query outputs (`sql_outputs/`), figures (`figures/`), `DATA_AUDIT.md`, `M0_BASELINE.md`, `TORCH_ABLATIONS.md`, `LOW_SNR_STRESS.md`, `SQL_YIELD_DIAGNOSTICS.md`, `BAD_CASE_ANALYSIS.md`, and `INTERVIEW_AND_RESUME_KIT.md`.
