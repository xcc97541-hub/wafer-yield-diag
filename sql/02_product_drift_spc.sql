-- 02_product_drift_spc.sql
-- Causal 20-lot rolling SPC (Statistical Process Control) yield-drift alerting per product reticle.

WITH lot_product AS (
    SELECT
        lot_name,
        TRY_CAST(REGEXP_EXTRACT(lot_name, '(\d+)', 1) AS BIGINT) AS lot_seq_num,
        CONCAT(CAST(map_h AS VARCHAR), 'x', CAST(map_w AS VARCHAR)) AS product_grid,
        COUNT(*) AS n_wafers,
        AVG(wafer_yield) AS lot_yield,
        SUM(n_fail_dies) AS lot_fail_dies,
        SUM(CASE WHEN is_defect THEN 1 ELSE 0 END) AS n_defects
    FROM wafer_meta
    WHERE NOT is_degenerate
      AND n_valid_dies > 0
    GROUP BY lot_name, product_grid
    HAVING COUNT(*) >= 3
),
major_products AS (
    SELECT product_grid
    FROM lot_product
    GROUP BY product_grid
    HAVING COUNT(*) >= 20
),
spc_window AS (
    SELECT
        lp.product_grid,
        lp.lot_name,
        lp.lot_seq_num,
        lp.n_wafers,
        lp.lot_yield,
        lp.lot_fail_dies,
        lp.n_defects,
        COUNT(*) OVER (
            PARTITION BY lp.product_grid
            ORDER BY lp.lot_seq_num, lp.lot_name
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS baseline_lot_cnt,
        AVG(lp.lot_yield) OVER (
            PARTITION BY lp.product_grid
            ORDER BY lp.lot_seq_num, lp.lot_name
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS rolling_mean_20,
        STDDEV_SAMP(lp.lot_yield) OVER (
            PARTITION BY lp.product_grid
            ORDER BY lp.lot_seq_num, lp.lot_name
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS rolling_std_20
    FROM lot_product lp
    INNER JOIN major_products mp ON lp.product_grid = mp.product_grid
),
scored AS (
    SELECT
        product_grid,
        lot_name,
        lot_seq_num,
        n_wafers,
        ROUND(lot_yield, 5) AS lot_yield,
        ROUND(rolling_mean_20, 5) AS rolling_mean_20,
        ROUND(rolling_std_20, 5) AS rolling_std_20,
        ROUND(lot_yield - rolling_mean_20, 5) AS yield_drop,
        ROUND(
            (lot_yield - rolling_mean_20) / NULLIF(GREATEST(rolling_std_20, 0.005), 0),
            3
        ) AS spc_z_score,
        lot_fail_dies,
        n_defects
    FROM spc_window
    WHERE baseline_lot_cnt >= 10
)
SELECT
    *,
    CASE
        WHEN spc_z_score <= -3.0 AND yield_drop <= -0.05 THEN 'SPC_3SIGMA_EXCURSION'
        WHEN spc_z_score <= -2.0 AND yield_drop <= -0.03 THEN 'SPC_2SIGMA_WARNING'
        ELSE 'IN_CONTROL'
    END AS spc_status
FROM scored
WHERE spc_z_score <= -2.0 AND yield_drop <= -0.03
ORDER BY spc_z_score ASC, yield_drop ASC
LIMIT 300;
