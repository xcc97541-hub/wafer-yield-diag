# DuckDB SQL Semiconductor Yield & Drift Diagnostics

## 1. Lot-Level Yield Rollup (`01_lot_yield_summary.sql`)
- Top-500 screened high-volume lots (`n_wafers >= 5`): `500` CRITICAL, `0` WARNING.

| lot_name | n_wafers | median_die_count | mean_wafer_yield | min_wafer_yield | std_wafer_yield | total_valid_dies | total_fail_dies | lot_die_fail_rate | n_labeled | n_systematic_defects | systematic_defect_rate | dominant_defect_type | alert_tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lot3297 | 25 | 3695 | 0.0 | 0.0 | 0.0 | 92375.0 | 92375.0 | 1.0 | 0.0 | 0.0 | - | - | CRITICAL |
| lot292 | 22 | 873 | 0.0 | 0.0 | 0.0 | 14531.0 | 14531.0 | 1.0 | 0.0 | 0.0 | - | - | CRITICAL |
| lot1860 | 7 | 1506 | 0.0 | 0.0 | 0.0 | 10542.0 | 10542.0 | 1.0 | 0.0 | 0.0 | - | - | CRITICAL |
| lot1823 | 5 | 1506 | 0.0 | 0.0 | 0.0 | 7530.0 | 7530.0 | 1.0 | 0.0 | 0.0 | - | - | CRITICAL |
| lot20503 | 6 | 838 | 0.0 | 0.0 | 0.0 | 5028.0 | 5028.0 | 1.0 | 0.0 | 0.0 | - | - | CRITICAL |
| lot23834 | 6 | 655 | 0.0 | 0.0 | 0.0 | 3930.0 | 3930.0 | 1.0 | 0.0 | 0.0 | - | - | CRITICAL |
| lot23829 | 6 | 655 | 0.0 | 0.0 | 0.0 | 3930.0 | 3930.0 | 1.0 | 0.0 | 0.0 | - | - | CRITICAL |
| lot23040 | 6 | 655 | 0.0 | 0.0 | 0.0 | 3930.0 | 3930.0 | 1.0 | 0.0 | 0.0 | - | - | CRITICAL |

## 2. Causal 20-Lot Rolling SPC Drift Alerts (`02_product_drift_spc.sql`)
- Flagged SPC excursions (top 300): `300` total, `181` at `<= -3 sigma`.

| product_grid | lot_name | lot_seq_num | n_wafers | lot_yield | rolling_mean_20 | rolling_std_20 | yield_drop | spc_z_score | lot_fail_dies | n_defects | spc_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 41x41 | lot44555 | 44555 | 17 | 0.13461 | 0.95166 | 0.00522 | -0.81705 | -156.637 | 19846.0 | 0.0 | SPC_3SIGMA_EXCURSION |
| 59x60 | lot15214 | 15214 | 3 | 0.3752 | 0.95146 | 0.00852 | -0.57626 | -67.632 | 5134.0 | 0.0 | SPC_3SIGMA_EXCURSION |
| 101x103 | lot20356 | 20356 | 25 | 0.47704 | 0.97321 | 0.0077 | -0.49617 | -64.412 | 106514.0 | 2.0 | SPC_3SIGMA_EXCURSION |
| 52x52 | lot15231 | 15231 | 9 | 0.59774 | 0.98502 | 0.00762 | -0.38729 | -50.844 | 7744.0 | 0.0 | SPC_3SIGMA_EXCURSION |
| 48x47 | lot14007 | 14007 | 16 | 0.72906 | 0.9822 | 0.00478 | -0.25314 | -50.628 | 7647.0 | 0.0 | SPC_3SIGMA_EXCURSION |
| 107x150 | lot19862 | 19862 | 25 | 0.41263 | 0.96246 | 0.01151 | -0.54984 | -47.777 | 185933.0 | 2.0 | SPC_3SIGMA_EXCURSION |
| 52x51 | lot24630 | 24630 | 25 | 0.74604 | 0.97298 | 0.00518 | -0.22694 | -43.811 | 13149.0 | 12.0 | SPC_3SIGMA_EXCURSION |
| 35x40 | lot26441 | 26441 | 18 | 0.56091 | 0.89408 | 0.01054 | -0.33318 | -31.602 | 8536.0 | 6.0 | SPC_3SIGMA_EXCURSION |

## 3. FOUP Slot 1–25 Positional Yield Effect (`03_foup_slot_effect.sql`)

| slot_zone | total_wafers | avg_slot_yield | avg_sys_defect_rate | avg_edge_ring_rate |
| --- | --- | --- | --- | --- |
| BOTTOM_EDGE (1-2) | 65179 | 0.90143 | 0.1481 | 0.0573 |
| INTERIOR (3-23) | 682030 | 0.90349 | 0.147 | 0.05585 |
| TOP_EDGE (24-25) | 64246 | 0.90032 | 0.15268 | 0.0559 |

## 4. Yield Loss Pareto: Systematic Excess vs Random Baseline (`04_systematic_vs_random.sql`)

| failure_type | n_wafers | total_valid_dies | total_fail_dies | mean_fail_rate | est_random_lost_dies | est_systematic_excess_lost_dies | share_of_total_fail_dies_pct | systematic_excess_ratio_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Edge-Ring | 9680 | 25178466.0 | 2934194.0 | 0.15131 | 194352.2 | 2739841.8 | 16.029 | 93.38 |
| Edge-Loc | 5189 | 6077101.0 | 970907.0 | 0.18285 | 349862.2 | 621044.8 | 5.304 | 63.97 |
| Random | 866 | 1031645.0 | 475955.0 | 0.48062 | 68540.4 | 407414.6 | 2.6 | 85.6 |
| Center | 4294 | 3987484.0 | 732198.0 | 0.2325 | 362332.9 | 369865.1 | 4.0 | 50.51 |
| Loc | 3593 | 4854220.0 | 530656.0 | 0.14995 | 261462.0 | 269194.0 | 2.899 | 50.73 |
| Donut | 555 | 764513.0 | 220197.0 | 0.27684 | 63450.9 | 156746.1 | 1.203 | 71.18 |
| Near-full | 149 | 122397.0 | 107249.0 | 0.87691 | 12319.2 | 94929.8 | 0.586 | 88.51 |
| Scratch | 1193 | 2398443.0 | 154388.0 | 0.10058 | 68618.1 | 85769.9 | 0.843 | 55.55 |
| none | 147429 | 135839763.0 | 12180063.0 | 0.10563 | 12180063.0 | 0.0 | 66.537 | 0.0 |

## 5. Unlabeled Pool Excursion Triage (`05_unlabeled_monitoring.sql`)
- Flagged unlabeled lots (top 200): `200` total, `200` `IMMEDIATE_HOLD`.

| lot_name | n_unlabeled_wafers | mean_yield | min_yield | total_fail_dies | n_high_fail_wafers | n_pred_defects | n_high_conf_defects | n_low_conf_review_queue | top_pred_defect | triage_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lot3297 | 25 | 0.0 | 0.0 | 92375.0 | 25.0 | 0.0 | 0.0 | 0.0 | - | IMMEDIATE_HOLD |
| lot292 | 22 | 0.0 | 0.0 | 14531.0 | 22.0 | 0.0 | 0.0 | 0.0 | - | IMMEDIATE_HOLD |
| lot1860 | 7 | 0.0 | 0.0 | 10542.0 | 7.0 | 0.0 | 0.0 | 0.0 | - | IMMEDIATE_HOLD |
| lot1823 | 5 | 0.0 | 0.0 | 7530.0 | 5.0 | 0.0 | 0.0 | 0.0 | - | IMMEDIATE_HOLD |
| lot20503 | 6 | 0.0 | 0.0 | 5028.0 | 6.0 | 0.0 | 0.0 | 0.0 | - | IMMEDIATE_HOLD |
| lot23829 | 6 | 0.0 | 0.0 | 3930.0 | 6.0 | 0.0 | 0.0 | 0.0 | - | IMMEDIATE_HOLD |
| lot23834 | 6 | 0.0 | 0.0 | 3930.0 | 6.0 | 0.0 | 0.0 | 0.0 | - | IMMEDIATE_HOLD |
| lot23040 | 6 | 0.0 | 0.0 | 3930.0 | 6.0 | 0.0 | 0.0 | 0.0 | - | IMMEDIATE_HOLD |
