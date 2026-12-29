# Bad Case & Failure Mode Root-Cause Analysis (`WM-811K` Leak-Free Test Set)

All numbers and wafer IDs in this report come strictly from the verified NVIDIA L4 run on the leak-free Lot+Hash grouped test set (`25,944` wafers; zero shared `lotName`, zero shared non-trivial defect hashes). Visual attribution overlays are stored in [fig05_bad_cases_gradcam.png](figures/fig05_bad_cases_gradcam.png).

---

## 1. Error Distribution Summary (`m1_coord_resnet_full`)

- **Total test wafers**: `25,944`
- **Total misclassifications**: `521` (`2.008%` error rate; `97.99%` accuracy; `0.8923` 9-class Macro-F1)
- **Top 10 Confusion Pairs** (from `reports/metrics/bad_cases.json`):

| Rank | Ground Truth | Predicted | Count | Share of All Errors | Primary Root Cause Category |
| ---: | :--- | :--- | ---: | ---: | :--- |
| 1 | `none` | `Edge-Loc` | 94 | 18.0% | CB-Focal over-weighting / weak edge speckles |
| 2 | `none` | `Loc` | 63 | 12.1% | CB-Focal over-weighting / small random clusters |
| 3 | `Edge-Loc` | `none` | 45 | 8.6% | Low-SNR sparse edge defects |
| 4 | `Loc` | `none` | 43 | 8.3% | Low-contrast local clusters |
| 5 | `Scratch` | `none` | 34 | 6.5% | Single-pixel thin scratches diluted by `64x64` resampling |
| 6 | `none` | `Scratch` | 30 | 5.8% | Coincidental linear alignment of random fails |
| 7 | `none` | `Center` | 27 | 5.2% | Mild center-area random fail fluctuations |
| 8 | `Loc` | `Edge-Loc` | 25 | 4.8% | Continuous radial boundary ambiguity (`r ~ 0.75-0.90`) |
| 9 | `Center` | `none` | 18 | 3.5% | Faint low-density center clusters |
| 10 | `Edge-Ring` | `Edge-Loc` | 16 | 3.1% | Partial/broken perimeter ring (`< 50%` angular coverage) |

**Key quantitative takeaway**: **`301 / 521` (`57.8%`)** of all errors lie strictly along the `none <-> {Edge-Loc, Loc, Scratch, Center}` **signal-to-noise detection threshold**, NOT confusion between distinct gross failure topologies (`Center` vs `Edge-Ring` is virtually zero!).

---

## 2. Visual Audit of 12 Exported Bad Cases (with Grad-CAM)

![Bad Case Grad-CAM Grid](figures/fig05_bad_cases_gradcam.png)

Inspecting the 12 exported high-confidence failures reveals **5 concrete engineering root causes** rather than random model noise:

### Root Cause A — Human Label Noise / Taxonomy Disagreement in WM-811K
- **`ID 414449` (`lot24641`, `52x51`, `fail_rate = 5.36%`) — `True: Donut -> Pred: Scratch (conf = 0.93)`**:
  The wafer exhibits a razor-thin 1-die-wide C-shaped mechanical arc (typical wafer-handler or CMP scratch track), not a diffuse radial donut band. Grad-CAM locks cleanly onto the thin curved arc. This is almost certainly an ambiguous/noisy human label in WM-811K.
- **`ID 789973` (`lot46668`, `51x30`, `fail_rate = 7.41%`) — `True: Loc -> Pred: Scratch (conf = 0.88)`**:
  Visually a textbook straight horizontal linear scratch spanning the left-center wafer, with Grad-CAM centered on the streak. Single-label fab annotation occasionally buckets prominent scratches under generic `Loc`.

### Root Cause B — Continuous Geometric Class Boundaries (`Loc` vs `Edge-Loc`, `Edge-Ring` vs `Edge-Loc`, `Loc` vs `Donut`)
- **`ID 70149` (`33x33`) — `True: Loc -> Pred: Edge-Loc (0.83)`** & **`ID 721295` (`25x26`) — `True: Edge-Loc -> Pred: Loc (0.82)`**:
  Both show localized clusters sitting directly adjacent to the wafer rim (`r ~ 0.8-1.0`). Without a hard fab-rule radial cutoff, `Loc` and `Edge-Loc` form a continuum.
- **`ID 796763` (`29x26`) — `True: Edge-Ring -> Pred: Edge-Loc (0.85)`**:
  A broken perimeter arc covering roughly ~45% of the rim. Depending on the engineer's angular-coverage threshold, partial arcs sit squarely on the `Edge-Ring / Edge-Loc` boundary.
- **`ID 278607` (`41x42`) — `True: Loc -> Pred: Donut (0.82)`**:
  A large horseshoe-shaped cluster concentrated at mid-radius (`r ~ 0.4-0.65`), visually mimicking a partial `Donut`.

### Root Cause C — Compound / Multi-Pattern Wafers Forced into Single-Label Taxonomy
- **`ID 694172` (`38x38`, `fail_rate = 28.3%`) — `True: Random -> Pred: Edge-Loc (0.95)`**
- **`ID 757634` (`39x37`, `fail_rate = 34.0%`) — `True: Random -> Pred: Edge-Loc (0.84)`**
- **`ID 775400` (`41x45`, `fail_rate = 28.8%`) — `True: Random -> Pred: Edge-Loc (0.80)`**
- **`ID 276162` (`41x42`, `fail_rate = 47.6%`) — `True: Edge-Loc -> Pred: Random (0.90)`**
  All four wafers exhibit **elevated global random die failure superimposed with a strong regional edge concentration**. Because WM-811K enforces mutually exclusive single labels, both `Random` and `Edge-Loc` are physically present simultaneously — a structural limitation best solved in production by **multi-label sigmoid heads** rather than softmax.

### Root Cause D — High-Resolution Downsampling Dilution (`Scratch` & Dense Fine-Grid Wafers)
- **`ID 329783` (`107x150`, `12,662` dies) — `True: Random -> Pred: Loc (0.85)`**:
  Downsampling a `107x150` map to `64x64` averages ~3.7 dies per pixel, smoothing high-frequency random speckle into a low-frequency density gradient on the left side that looks like `Loc`.
- Similarly, **`Scratch -> none` (`34` errors, `19%` of all test `Scratch` wafers)** is our hardest single defect class across all three model families (M0 Recall `0.737`, M1 Full `0.765`, M2 `0.782`). Single-die-wide scratches on large (`> 100x100`) maps lose pixel contrast under pure area-average downsampling. Adding a 3rd **`fail_max_pool` channel** (peak-preserving downsampling) or running a high-resolution Radon/Hough second-stage verifier on `none` predictions with high line-peak score is the highest-leverage next iteration.

### Root Cause E — Unexpected Negative / Honest Ablation Findings
We explicitly report three real empirical findings where naive intuition did **not** hold:
1. **Plain CE outperformed CB-Focal on clean Test Macro-F1 AND Calibration**:
   `m1_ablation_plain_ce` reached **`0.9006` Macro-F1** and **`0.0020` ECE**, beating `m1_coord_resnet_full` (`cb_focal`: `0.8923` Macro-F1, `0.0445` ECE — **22x worse calibration**). Under severe 989:1 imbalance, CB-Focal's gradient up-weighting inflated false positives from `none` (`94` `none -> Edge-Loc`, `63` `none -> Loc`) and shifted predicted probabilities away from true empirical frequencies. **Lesson**: train with well-calibrated CE (or apply post-hoc Temperature Scaling + class-specific precision-recall thresholds on the validation set) instead of blindly applying Focal Loss.
2. **Removing CoordConv (`no_coord`) improved `Scratch` F1 by `+5.05%` (`0.8053` vs `0.7548`)**:
   Explicit `(x, y, r)` coordinate channels break convolutional translation equivariance. While radial defects (`Center`, `Edge-Ring`) already receive implicit boundary coordinates from `valid_die_mask` (ch0), **translation-invariant `Scratch` lines can appear anywhere on the wafer**, so breaking translation equivariance slightly degraded Scratch generalization.
3. **20% Low-SNR Random Noise Causes 2D Percolation Collapse in Handcrafted Features**:
   At `20%` injected healthy-die failure noise, M0 LightGBM drops `-0.3727` Macro-F1 (`0.8792 -> 0.5065`), falling **`8.29%` behind M1 (`0.5894`)**. Because 8 of M0's Top-12 gain features rely on 8-connected components (`cc_largest_fill_ratio`, `cc_largest_frac_of_fails`, `neighbor4_fail_excess`), adding 20% random failures approaches the 2D site-percolation connectivity threshold, merging random noise into giant artificial clusters and destroying topological features.

---

## 3. Production Remediation Roadmap (If Deployed in a Real Fab YE Flow)

1. **Confidence-Gated Human-in-the-Loop Triage**: Use the calibrated `m1_ablation_plain_ce` model (`ECE = 0.0020`) to auto-classify high-confidence wafers (`conf >= 0.85`) and route low-confidence (`< 0.55`) or compound-pattern wafers (`top1 - top2 < 0.20`) to YE engineers (`sql/05_unlabeled_monitoring.sql` already implements the review queue column).
2. **3-Channel Peak-Preserving Input for Large Reticles**: Add `ch2 = max_pool(fail_mask)` alongside `[valid_area, fail_area]` to preserve 1-die-wide scratches on `> 100x100` maps.
3. **Multi-Label Formulation + Periodic Noise-Augmented Training**: Replace softmax with binary cross-entropy sigmoid heads to handle compound (`Random + Edge-Loc`) wafers, and include mild (`2%–8%`) random-die noise augmentation during training to flatten the low-SNR degradation curve.
