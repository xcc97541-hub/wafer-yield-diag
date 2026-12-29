-- 03_foup_slot_effect.sql
-- FOUP carrier slot (waferIndex 1..25) positional yield & defect-signature enrichment analysis.

WITH foup_wafers AS (
    SELECT
        wafer_index AS foup_slot,
        wafer_yield,
        fail_rate,
        is_labeled,
        is_defect,
        failure_type
    FROM wafer_meta
    WHERE NOT is_degenerate
      AND n_valid_dies > 0
      AND wafer_index BETWEEN 1 AND 25
),
global_stats AS (
    SELECT
        AVG(wafer_yield) AS global_mean_yield,
        STDDEV_SAMP(wafer_yield) AS global_std_yield
    FROM foup_wafers
),
slot_agg AS (
    SELECT
        foup_slot,
        CASE
            WHEN foup_slot IN (1, 2) THEN 'BOTTOM_EDGE (1-2)'
            WHEN foup_slot IN (24, 25) THEN 'TOP_EDGE (24-25)'
            ELSE 'INTERIOR (3-23)'
        END AS slot_zone,
        COUNT(*) AS n_wafers,
        AVG(wafer_yield) AS mean_yield,
        MEDIAN(wafer_yield) AS median_yield,
        STDDEV_SAMP(wafer_yield) AS std_yield,
        SUM(CASE WHEN is_labeled THEN 1 ELSE 0 END) AS n_labeled,
        SUM(CASE WHEN is_defect THEN 1 ELSE 0 END) AS n_defects,
        SUM(CASE WHEN failure_type = 'Edge-Ring' THEN 1 ELSE 0 END) AS n_edge_ring,
        SUM(CASE WHEN failure_type = 'Edge-Loc' THEN 1 ELSE 0 END) AS n_edge_loc,
        SUM(CASE WHEN failure_type = 'Scratch' THEN 1 ELSE 0 END) AS n_scratch,
        SUM(CASE WHEN failure_type = 'Center' THEN 1 ELSE 0 END) AS n_center
    FROM foup_wafers
    GROUP BY foup_slot
)
SELECT
    s.foup_slot,
    s.slot_zone,
    s.n_wafers,
    ROUND(s.mean_yield, 5) AS mean_yield,
    ROUND(s.median_yield, 5) AS median_yield,
    ROUND((s.mean_yield - g.global_mean_yield) * 100.0, 4) AS yield_delta_pct_pts,
    ROUND(
        (s.mean_yield - g.global_mean_yield)
        / NULLIF(g.global_std_yield / SQRT(s.n_wafers), 0),
        3
    ) AS slot_z_score,
    s.n_labeled,
    ROUND(s.n_defects * 1.0 / NULLIF(s.n_labeled, 0), 5) AS systematic_defect_rate,
    ROUND(s.n_edge_ring * 1.0 / NULLIF(s.n_labeled, 0), 5) AS edge_ring_rate,
    ROUND(s.n_edge_loc * 1.0 / NULLIF(s.n_labeled, 0), 5) AS edge_loc_rate,
    ROUND(s.n_scratch * 1.0 / NULLIF(s.n_labeled, 0), 5) AS scratch_rate,
    ROUND(s.n_center * 1.0 / NULLIF(s.n_labeled, 0), 5) AS center_rate
FROM slot_agg s
CROSS JOIN global_stats g
ORDER BY s.foup_slot ASC;
