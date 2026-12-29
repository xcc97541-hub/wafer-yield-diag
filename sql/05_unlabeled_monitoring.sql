-- 05_unlabeled_monitoring.sql
-- Unlabeled wafer pool (~638K) excursion triage + optional model-prediction risk routing.
-- Expects view/table ``wafer_meta`` and optional ``model_preds(wafer_id, pred_class, confidence)``.

WITH pool AS (
    SELECT
        m.wafer_id,
        m.lot_name,
        m.wafer_index,
        m.n_valid_dies,
        m.n_fail_dies,
        m.wafer_yield,
        m.fail_rate,
        COALESCE(p.pred_class, 'unscored') AS pred_class,
        p.confidence
    FROM wafer_meta m
    LEFT JOIN model_preds p ON m.wafer_id = p.wafer_id
    WHERE NOT m.is_labeled
      AND NOT m.is_degenerate
      AND m.n_valid_dies > 0
),
lot_monitor AS (
    SELECT
        lot_name,
        COUNT(*) AS n_unlabeled_wafers,
        ROUND(AVG(wafer_yield), 5) AS mean_yield,
        ROUND(MIN(wafer_yield), 5) AS min_yield,
        SUM(n_fail_dies) AS total_fail_dies,
        SUM(CASE WHEN fail_rate >= 0.25 THEN 1 ELSE 0 END) AS n_high_fail_wafers,
        SUM(CASE WHEN pred_class NOT IN ('none', 'unscored') THEN 1 ELSE 0 END) AS n_pred_defects,
        SUM(
            CASE
                WHEN pred_class NOT IN ('none', 'unscored') AND COALESCE(confidence, 0.0) >= 0.80
                THEN 1 ELSE 0
            END
        ) AS n_high_conf_defects,
        SUM(
            CASE
                WHEN confidence IS NOT NULL AND confidence < 0.55
                THEN 1 ELSE 0
            END
        ) AS n_low_conf_review_queue,
        MODE(pred_class) FILTER (WHERE pred_class NOT IN ('none', 'unscored')) AS top_pred_defect
    FROM pool
    GROUP BY lot_name
)
SELECT
    *,
    CASE
        WHEN n_high_conf_defects >= 3 OR mean_yield < 0.65 THEN 'IMMEDIATE_HOLD'
        WHEN n_high_fail_wafers >= 3 OR mean_yield < 0.82 THEN 'YE_INSPECT'
        ELSE 'MONITOR'
    END AS triage_action
FROM lot_monitor
WHERE n_unlabeled_wafers >= 5
  AND (mean_yield < 0.85 OR n_pred_defects > 0)
ORDER BY
    CASE
        WHEN n_high_conf_defects >= 3 OR mean_yield < 0.65 THEN 0
        WHEN n_high_fail_wafers >= 3 OR mean_yield < 0.82 THEN 1
        ELSE 2
    END,
    mean_yield ASC,
    total_fail_dies DESC
LIMIT 200;
