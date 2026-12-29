"""Low-SNR robustness stress testing under controlled random-die failure noise injection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from wafer_diag.data.dataset import WaferMapDataset
from wafer_diag.data.preprocess import inject_random_die_noise, wafer_to_dual_channel
from wafer_diag.engine.evaluate import evaluate_multiclass
from wafer_diag.engine.trainer import predict_proba
from wafer_diag.features.physics_spectral import extract_feature_matrix, get_feature_names
from wafer_diag.models.coord_resnet import CoordResNetSE
from wafer_diag.models.hybrid_vit import HybridWaferViT


def _load_torch_model(arch: str, ckpt_path: Path, in_channels: int, device: torch.device) -> torch.nn.Module:
    if arch == "coord_resnet":
        model: torch.nn.Module = CoordResNetSE(in_channels=in_channels, num_classes=9)
    elif arch == "hybrid_vit":
        model = HybridWaferViT(in_channels=in_channels, num_classes=9)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval()


def run_low_snr_stress_benchmark(
    test_raw_maps: list[np.ndarray],
    test_wafer_ids: np.ndarray,
    y_test: np.ndarray,
    noise_levels: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20),
    lgbm_model_path: str | Path | None = None,
    torch_models: dict[str, tuple[str, Path, int]] | None = None,
    image_size: int = 64,
    seed: int = 42,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Evaluate M0 (LightGBM), M1 (CoordResNetSE), and M2 (HybridViT) under identical noise."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pure_cols = get_feature_names(include_size_shortcut=False)

    booster = lgb.Booster(model_file=str(lgbm_model_path)) if (
        lgbm_model_path is not None and Path(lgbm_model_path).exists()
    ) else None

    loaded_torch: dict[str, tuple[torch.nn.Module, bool]] = {}
    if torch_models:
        for name, (arch, ckpt, in_ch) in torch_models.items():
            if Path(ckpt).exists():
                loaded_torch[name] = (
                    _load_torch_model(arch, Path(ckpt), in_ch, device),
                    in_ch == 5,
                )

    results: dict[str, dict[str, Any]] = {}
    for rate in noise_levels:
        rate_key = f"noise_{int(round(rate * 100)):02d}pct"
        print(f"\n[Stress Test] Injecting {rate*100:.0f}% random healthy-die failure noise ...")
        rng = np.random.default_rng(seed + int(round(rate * 1000)))

        noisy_maps = [inject_random_die_noise(m, rate, rng) for m in test_raw_maps]
        level_res: dict[str, Any] = {"noise_rate": float(rate), "models": {}}

        # 1. Evaluate M0 LightGBM on noisy raw maps
        if booster is not None:
            feat_df = extract_feature_matrix(
                maps=noisy_maps,
                wafer_ids=test_wafer_ids,
                fft_grid_size=32,
                include_size_shortcut=False,
                n_jobs=n_jobs,
                show_progress=True,
            )
            probs = booster.predict(feat_df[pure_cols])
            ev = evaluate_multiclass(y_test, probs)
            level_res["models"]["m0_lgbm_pure_physics"] = {
                "macro_f1": ev["macro_f1"],
                "defect_macro_f1": ev["defect_macro_f1"],
                "accuracy": ev["accuracy"],
                "ece": ev["ece"],
                "per_class_f1": {k: v["f1"] for k, v in ev["per_class"].items()},
            }
            print(
                f"  M0 LGBM | macro_f1={ev['macro_f1']:.4f} | "
                f"def8_f1={ev['defect_macro_f1']:.4f} | ece={ev['ece']:.4f}"
            )

        # 2. Evaluate PyTorch models on identical noisy maps
        if loaded_torch:
            maps_u8 = np.empty((len(noisy_maps), 2, image_size, image_size), dtype=np.uint8)
            for i, m in enumerate(tqdm(noisy_maps, desc=f"Resampling noisy {rate*100:.0f}%")):
                dual = wafer_to_dual_channel(m, target_size=image_size)
                maps_u8[i] = np.rint(dual * 255.0).astype(np.uint8)

            for mname, (model, use_coord) in loaded_torch.items():
                ds = WaferMapDataset(
                    maps_u8,
                    y_test,
                    use_coord_channels=use_coord,
                    augment_d4=False,
                    preload_to_ram=False,
                )
                loader = DataLoader(ds, batch_size=512, shuffle=False, num_workers=2 if device.type == "cuda" else 0)
                _, probs = predict_proba(
                    model, loader, device, use_coord_channels=use_coord, image_size=image_size
                )
                ev = evaluate_multiclass(y_test, probs)
                level_res["models"][mname] = {
                    "macro_f1": ev["macro_f1"],
                    "defect_macro_f1": ev["defect_macro_f1"],
                    "accuracy": ev["accuracy"],
                    "ece": ev["ece"],
                    "per_class_f1": {k: v["f1"] for k, v in ev["per_class"].items()},
                }
                print(
                    f"  {mname} | macro_f1={ev['macro_f1']:.4f} | "
                    f"def8_f1={ev['defect_macro_f1']:.4f} | ece={ev['ece']:.4f}"
                )

        results[rate_key] = level_res

    return {"seed": seed, "n_test_wafers": int(len(y_test)), "levels": results}
