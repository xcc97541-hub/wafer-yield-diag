# wafer-yield-diag

End-to-end **WM-811K semiconductor wafer map defect classification, leakage/shortcut & low-SNR noise-stress ablation, and DuckDB SQL yield diagnostics** pipeline.

> Status: **Day 1 (Data & Zero-Leakage Audit) + Day 2 (Physics/Spectral Features + LightGBM M0 Baseline)** implemented and locally verified with unit & end-to-end tests. Real benchmark numbers will be populated strictly from verified Colab runs.

## Engineering Highlights

1. **Legacy Pickle Decoupling**: Custom `PandasCompatUnpickler` ingests WM-811K's legacy `LSWMD.pkl` safely on Python 3.10+ / Pandas 2.x–3.x / NumPy 2.x and persists DuckDB-ready `wafer_meta.parquet` + memory-mapped CSR `RaggedWaferStore`.
2. **Physics-Preserving Dual-Channel Resampling**: Separates `{0, 1, 2}` into `[valid_die_mask, fail_die_mask]` before cached area/linear projection, eliminating `(0 + 2)/2 = 1` semantic corruption while mapping rectangular-die wafer grids back onto a physical unit circle.
3. **Zero-Leakage Lot + Hash Grouped Split**: Combines `lot_name` and shared non-trivial defect hashes (`n_fail >= 3`) via Union-Find so zero manufacturing lots and zero duplicate defect bitmaps cross train/val/test, paired with a naive random split control to quantify leakage inflation.
4. **Scale-Invariant Physics / 2D-FFT / Radon / Morphology Baseline (`M0`)**: 56 resolution-invariant spatial-spectral features (concentric polar ring profiles, polar/nematic order parameters $R_1, R_2$, 2D-FFT k-space bands & anisotropy, 4-axis discrete Radon projections, 8-connected morphology & 4-neighbor spatial autocorrelation), explicitly isolated from `dieSize`/dimension shortcut features for controlled shortcut-learning ablation.

## Quickstart

```bash
pip install -e ".[ml,dev]"
pytest -v

# Day 1: Ingest, clean, audit, and build leak-free splits
python scripts/01_prepare_data.py --config configs/data.yaml

# Day 2: Extract features and run M0 LightGBM + leakage/shortcut ablations
python scripts/02_run_baseline.py --config configs/baseline_lgbm.yaml
```
