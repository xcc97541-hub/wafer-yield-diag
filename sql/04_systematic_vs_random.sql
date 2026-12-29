-- 04_systematic_vs_random.sql
-- Yield loss Pareto decomposition: systematic excess die loss vs random baseline die loss.

WITH labeled_wafers AS (
    SELECT
        wafer_id,
        CONCAT(CAST(map_h AS VARCHAR), 'x', CAST(map_w AS VARCHAR)) AS product_grid,
        n_valid_dies,
        n_fail_dies,
        fail_rate,
        failure_type,
        is_defect
    FROM wafer_meta
    WHERE is_labeled
      AND NOT is_degenerate
      AND n_valid_dies > 0
),
product_random_baseline AS (
    SELECT
        product_grid,
        COUNT(*) AS product_wafers,
        COALESCE(
            AVG(fail_rate) FILTER (WHERE failure_type = 'none'),
            0.0
        ) AS baseline_random_fail_rate
    FROM labeled_wafers
    GROUP BY product_grid
),
decomposed AS (
    SELECT
        lw.failure_type,
        lw.n_valid_dies,
        lw.n_fail_dies,
        lw.fail_rate,
        pb.baseline_random_fail_rate,
        CASE
            WHEN lw.is_defect THEN LEAST(lw.fail_rate, pb.baseline_random_fail_rate) * lw.n_valid_dies
            ELSE lw.n_fail_dies * 1.0
        END AS random_baseline_lost_dies,
        CASE
            WHEN lw.is_defect THEN GREATEST(lw.fail_rate - pb.baseline_random_fail_rate, 0.0) * lw.n_valid_dies
            ELSE 0.0
        END AS systematic_excess_lost_dies
    FROM labeled_wafers lw
    INNER JOIN product_random_baseline pb ON lw.product_grid = pb.product_grid
),
totals AS (
    SELECT SUM(n_fail_dies) AS grand_total_fail_dies FROM decomposed
)
SELECT
    d.failure_type,
    COUNT(*) AS n_wafers,
    SUM(d.n_valid_dies) AS total_valid_dies,
    SUM(d.n_fail_dies) AS total_fail_dies,
    ROUND(AVG(d.fail_rate), 5) AS mean_fail_rate,
    ROUND(SUM(d.random_baseline_lost_dies), 1) AS est_random_lost_dies,
    ROUND(SUM(d.systematic_excess_lost_dies), 1) AS est_systematic_excess_lost_dies,
    ROUND(SUM(d.n_fail_dies) * 100.0 / NULLIF(t.grand_total_fail_dies, 0), 3) AS share_of_total_fail_dies_pct,
    ROUND(
        SUM(d.systematic_excess_lost_dies) * 100.0 / NULLIF(SUM(d.n_fail_dies), 0),
        2
    ) AS systematic_excess_ratio_pct
FROM decomposed d
CROSS JOIN totals t
GROUP BY d.failure_type, t.grand_total_fail_dies
ORDER BY est_systematic_excess_lost_dies DESC, total_fail_dies DESC;
