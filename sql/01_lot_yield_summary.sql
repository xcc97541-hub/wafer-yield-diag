-- 01_lot_yield_summary.sql
-- Lot-level yield, die-loss, and systematic defect rate rollup across full WM-811K.

WITH clean_wafers AS (
    SELECT
        wafer_id,
        lot_name,
        wafer_index,
        n_valid_dies,
        n_pass_dies,
        n_fail_dies,
        wafer_yield,
        fail_rate,
        is_labeled,
        is_defect,
        failure_type
    FROM wafer_meta
    WHERE NOT is_degenerate
      AND n_valid_dies > 0
),
lot_agg AS (
    SELECT
        lot_name,
        COUNT(*) AS n_wafers,
        CAST(ROUND(MEDIAN(n_valid_dies)) AS BIGINT) AS median_die_count,
        ROUND(AVG(wafer_yield), 5) AS mean_wafer_yield,
        ROUND(MIN(wafer_yield), 5) AS min_wafer_yield,
        ROUND(COALESCE(STDDEV_SAMP(wafer_yield), 0.0), 5) AS std_wafer_yield,
        SUM(n_valid_dies) AS total_valid_dies,
        SUM(n_fail_dies) AS total_fail_dies,
        ROUND(SUM(n_fail_dies) * 1.0 / NULLIF(SUM(n_valid_dies), 0), 5) AS lot_die_fail_rate,
        SUM(CASE WHEN is_labeled THEN 1 ELSE 0 END) AS n_labeled,
        SUM(CASE WHEN is_defect THEN 1 ELSE 0 END) AS n_systematic_defects,
        ROUND(
            SUM(CASE WHEN is_defect THEN 1 ELSE 0 END) * 1.0
            / NULLIF(SUM(CASE WHEN is_labeled THEN 1 ELSE 0 END), 0),
            5
        ) AS systematic_defect_rate,
        MODE(failure_type) FILTER (WHERE is_defect) AS dominant_defect_type
    FROM clean_wafers
    GROUP BY lot_name
)
SELECT
    *,
    CASE
        WHEN mean_wafer_yield < 0.70 OR COALESCE(systematic_defect_rate, 0.0) >= 0.50 THEN 'CRITICAL'
        WHEN mean_wafer_yield < 0.85 OR COALESCE(systematic_defect_rate, 0.0) >= 0.20 THEN 'WARNING'
        ELSE 'NORMAL'
    END AS alert_tier
FROM lot_agg
WHERE n_wafers >= 5
ORDER BY
    CASE
        WHEN mean_wafer_yield < 0.70 OR COALESCE(systematic_defect_rate, 0.0) >= 0.50 THEN 0
        WHEN mean_wafer_yield < 0.85 OR COALESCE(systematic_defect_rate, 0.0) >= 0.20 THEN 1
        ELSE 2
    END,
    mean_wafer_yield ASC,
    total_fail_dies DESC
LIMIT 500;
