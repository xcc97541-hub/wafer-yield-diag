#!/usr/bin/env python3
"""Day 3 CLI: Train PyTorch M1 (Coord-ResNet-SE), M2 (Hybrid ViT), and structured ablations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from wafer_diag.data.dataset import FastTensorLoader, WaferMapDataset, build_class_balanced_sampler
from wafer_diag.data.ingest import CANONICAL_CLASSES
from wafer_diag.engine.trainer import benchmark_inference_latency, train_torch_classifier
from wafer_diag.models.coord_resnet import CoordResNetSE
from wafer_diag.models.hybrid_vit import HybridWaferViT
from wafer_diag.models.losses import ClassBalancedFocalLoss, compute_class_weights
from wafer_diag.utils.io import load_yaml, save_json
from wafer_diag.utils.seed import set_global_seed


def build_model(arch: str, in_channels: int, num_classes: int = 9) -> torch.nn.Module:
    if arch == "coord_resnet":
        return CoordResNetSE(in_channels=in_channels, num_classes=num_classes)
    if arch == "hybrid_vit":
        return HybridWaferViT(in_channels=in_channels, num_classes=num_classes)
    raise ValueError(f"Unknown model arch: {arch}")


def _render_torch_markdown(summary: dict[str, Any]) -> str:
    runs = summary["experiments"]
    lines = [
        "# Day 3 PyTorch GPU Models (M1 Coord-ResNet-SE & M2 Hybrid ViT) & Ablations",
        "",
        f"- Hardware: `{summary['hardware']['gpu_name']}` (CUDA: `{summary['hardware']['cuda_available']}`)",
        "",
        "## Headline Test-Set Comparison (Leak-Free `split_grouped`)",
        "",
        "| Experiment | Arch | Params | Coord | D4 | Loss | Macro-F1 | Defect-8 Macro-F1 | Macro PR-AUC | Accuracy | ECE | GPU bs=1 (ms) | GPU bs=256 (w/s) |",
        "| :--- | :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, res in runs.items():
        te = res["test"]
        ec = res["exp_config"]
        lat = res.get("latency", {}).get("gpu", {})
        bs1 = f"{lat['bs1_ms_per_wafer']:.3f}" if "bs1_ms_per_wafer" in lat else "-"
        bs256 = f"{lat['bs256_wafers_per_sec']:,.0f}" if "bs256_wafers_per_sec" in lat else "-"
        lines.append(
            f"| `{name}` | `{ec['arch']}` | {res['params']/1e6:.2f}M | "
            f"{'Y' if ec['use_coord_channels'] else 'N'} | {'Y' if ec['augment_d4'] else 'N'} | "
            f"`{ec['loss']}` | **{te['macro_f1']:.4f}** | {te['defect_macro_f1']:.4f} | "
            f"{te['macro_pr_auc']:.4f} | {te['accuracy']:.4f} | {te['ece']:.4f} | {bs1} | {bs256} |"
        )

    for primary_key in ("m1_coord_resnet_full", "m2_hybrid_vit_full"):
        if primary_key not in runs:
            continue
        pc = runs[primary_key]["test"]["per_class"]
        lines.extend(
            [
                "",
                f"## Per-Class Breakdown (`{primary_key}`)",
                "",
                "| Class | Support | Precision | Recall | F1 | PR-AUC |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cls in CANONICAL_CLASSES:
            row = pc[cls]
            pr = f"{row['pr_auc']:.4f}" if row["pr_auc"] is not None else "N/A"
            lines.append(
                f"| `{cls}` | {row['support']:,} | {row['precision']:.4f} | "
                f"{row['recall']:.4f} | {row['f1']:.4f} | {pr} |"
            )

    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch M1/M2 models and ablations.")
    parser.add_argument("--config", type=str, default="configs/train_torch.yaml")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of experiment names to run.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for quick tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]
    out_cfg = cfg["outputs"]

    seed = int(train_cfg["seed"])
    set_global_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Running Day 3 PyTorch training on device={device} ({gpu_name})", flush=True)

    # Align wafer_meta.parquet with labeled_2ch_64_u8.npy ordering via raw_wafer_ids.npy
    meta_df = pd.read_parquet(data_cfg["meta_parquet"])
    raw_ids = np.load(data_cfg["raw_wafer_ids"])
    meta_indexed = meta_df.set_index("wafer_id").loc[raw_ids].reset_index()

    maps_u8 = np.load(data_cfg["maps_2ch_u8"], mmap_mode="r")
    assert len(maps_u8) == len(meta_indexed), (
        f"Cache length {len(maps_u8)} != aligned metadata length {len(meta_indexed)}"
    )

    labels = meta_indexed["label_id"].to_numpy(dtype=np.int64)
    splits = meta_indexed["split_grouped"].to_numpy()
    wafer_ids = meta_indexed["wafer_id"].to_numpy(dtype=np.int64)

    train_idx = np.where(splits == "train")[0]
    val_idx = np.where(splits == "val")[0]
    test_idx = np.where(splits == "test")[0]
    print(
        f"Split sizes (split_grouped): train={len(train_idx):,}, "
        f"val={len(val_idx):,}, test={len(test_idx):,}"
    )

    train_class_counts = np.bincount(labels[train_idx], minlength=len(CANONICAL_CLASSES))
    only_set = {x.strip() for x in args.only.split(",")} if args.only else None
    epochs = int(args.epochs) if args.epochs is not None else int(train_cfg["epochs"])

    pred_dir = Path(out_cfg["predictions_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(out_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metrics_json = Path(out_cfg["metrics_dir"]) / "torch_experiments.json"
    # Merge into existing JSON when running --only subsets incrementally
    existing_exps: dict[str, Any] = {}
    if only_set and metrics_json.exists():
        import json

        existing_exps = json.loads(metrics_json.read_text(encoding="utf-8")).get("experiments", {})

    results: dict[str, Any] = dict(existing_exps)
    num_workers = int(train_cfg.get("num_workers", 4)) if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"

    # Preload compact uint8 splits once onto GPU VRAM (1.41 GB total) to eliminate
    # DataLoader worker/IPC overhead across all ablation experiments.
    print("Preloading uint8 train/val/test tensors onto target device ...", flush=True)
    train_x_dev = torch.as_tensor(
        np.ascontiguousarray(maps_u8[train_idx], dtype=np.uint8), dtype=torch.uint8, device=device
    )
    train_y_dev = torch.as_tensor(labels[train_idx], dtype=torch.long, device=device)
    val_loader = FastTensorLoader(
        maps_u8[val_idx],
        labels[val_idx],
        batch_size=int(train_cfg["eval_batch_size"]),
        shuffle=False,
        device=device,
        seed=seed,
    )
    test_loader = FastTensorLoader(
        maps_u8[test_idx],
        labels[test_idx],
        batch_size=int(train_cfg["eval_batch_size"]),
        shuffle=False,
        device=device,
        seed=seed,
    )

    for exp_cfg in cfg["experiments"]:
        exp_name = exp_cfg["name"]
        if only_set is not None and exp_name not in only_set:
            continue

        print(f"\n================ Starting {exp_name} ================", flush=True)
        set_global_seed(seed)

        use_coord = bool(exp_cfg["use_coord_channels"])
        aug_d4 = bool(exp_cfg["augment_d4"])
        in_ch = 5 if use_coord else 2

        if exp_cfg.get("use_sampler", False):
            train_ds = WaferMapDataset(
                maps_u8, labels, train_idx, use_coord_channels=use_coord, augment_d4=aug_d4
            )
            sampler = build_class_balanced_sampler(
                train_ds.labels,
                power=float(train_cfg.get("sampler_power", 0.35)),
                seed=seed,
            )
            train_loader = DataLoader(
                train_ds,
                batch_size=int(train_cfg["batch_size"]),
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=False,
            )
        else:
            train_loader = FastTensorLoader(
                train_x_dev,
                train_y_dev,
                batch_size=int(train_cfg["batch_size"]),
                shuffle=True,
                device=device,
                seed=seed,
            )

        model = build_model(exp_cfg["arch"], in_channels=in_ch, num_classes=len(CANONICAL_CLASSES))
        weight_mode = exp_cfg.get("weight_mode", "inv_pow")
        alpha = (
            compute_class_weights(
                train_class_counts,
                mode=weight_mode,
                power=float(train_cfg.get("weight_power", 0.25)),
            )
            if weight_mode != "none"
            else None
        )
        criterion = ClassBalancedFocalLoss(
            alpha=alpha,
            gamma=float(exp_cfg.get("focal_gamma", 2.0)),
            label_smoothing=0.0,
        )

        trained_model, res, _, test_probs = train_torch_classifier(
            model=model,
            criterion=criterion,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            use_coord_channels=use_coord,
            augment_d4=aug_d4,
            image_size=int(data_cfg["image_size"]),
            epochs=epochs,
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
            patience=int(train_cfg["patience"]),
            grad_clip_norm=float(train_cfg["grad_clip_norm"]),
            checkpoint_path=ckpt_dir / f"{exp_name}_best.pt",
            exp_name=exp_name,
        )
        res["exp_config"] = exp_cfg

        if exp_cfg.get("benchmark_latency", False):
            print(f"[{exp_name}] Benchmarking GPU/CPU inference latency ...")
            res["latency"] = benchmark_inference_latency(
                trained_model,
                in_channels=in_ch,
                image_size=int(data_cfg["image_size"]),
                device=device,
            )

        results[exp_name] = res

        # Export test predictions for Day 4 SQL diagnostics and Day 5 Bad Case analysis
        test_wids = wafer_ids[test_idx]
        pred_df = pd.DataFrame(
            {
                "wafer_id": test_wids,
                "y_true": labels[test_idx],
                "y_pred": np.argmax(test_probs, axis=1).astype(np.int64),
                "confidence": np.max(test_probs, axis=1).astype(np.float32),
            }
        )
        for c_idx, cname in enumerate(CANONICAL_CLASSES):
            pred_df[f"prob_{cname}"] = test_probs[:, c_idx].astype(np.float32)
        pred_df.to_parquet(pred_dir / f"{exp_name}_test_preds.parquet", index=False)

        # Save incrementally after each run so partial progress is never lost
        summary = {
            "hardware": {
                "cuda_available": bool(torch.cuda.is_available()),
                "gpu_name": gpu_name,
            },
            "config": cfg,
            "experiments": results,
        }
        save_json(summary, metrics_json)
        md_path = Path("reports/TORCH_ABLATIONS.md")
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(_render_torch_markdown(summary), encoding="utf-8")

    print(f"\nAll requested Day 3 runs complete -> {metrics_json}")


if __name__ == "__main__":
    main()
