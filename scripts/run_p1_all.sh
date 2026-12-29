#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

FROM_DAY3="${1:-}"

echo "=== [0/5] Running full pytest verification suite ==="
pytest -v

if [ "$FROM_DAY3" != "--from-day3" ]; then
    echo "=== [1/5] Day 1: Data ingestion, integrity audit, and balanced 70/15/15 zero-leakage splits ==="
    SKIP_64=""
    if [ -f "data/processed/labeled_2ch_64_u8.npy" ]; then
        SKIP_64="--skip-precompute-64"
    fi
    python scripts/01_prepare_data.py --config configs/data.yaml $SKIP_64

    echo "=== [2/5] Day 2: Physics/2D-FFT/Radon M0 LightGBM baseline + Leakage & Shortcut ablations ==="
    python scripts/02_run_baseline.py --config configs/baseline_lgbm.yaml
else
    echo "=== Skipping Day 1 & Day 2 (--from-day3; reusing balanced split & M0 artifacts) ==="
fi

echo "=== [3/5] Day 3: PyTorch GPU M1 (Coord-ResNet-SE) + 3 ablations + M2 (Hybrid ViT) + Latency ==="
python scripts/03_train_torch.py --config configs/train_torch.yaml

echo "=== [4/5] Day 4: Low-SNR noise stress test + 5 DuckDB SQL yield diagnostics + core figures ==="
python scripts/04_stress_and_sql.py

echo "=== [5/5] Day 5: Grad-CAM Bad Case attribution export ==="
python scripts/05_export_bad_cases.py

tar -czf /content/p1_verified_reports.tar.gz reports/ 2>/dev/null || tar -czf reports/p1_verified_reports.tar.gz reports/metrics reports/figures reports/sql_outputs reports/*.md
echo "=== P1 FULL PIPELINE COMPLETE ==="
