"""PyTorch training, evaluation, and GPU/CPU inference latency benchmarking engine."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from wafer_diag.data.dataset import BatchWaferPreprocessor
from wafer_diag.engine.evaluate import evaluate_multiclass


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _select_amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_coord_channels: bool = True,
    image_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return ``(y_true, probs)``."""
    model.eval()
    amp_dtype = _select_amp_dtype(device)
    prep = BatchWaferPreprocessor(
        image_size=image_size, use_coord_channels=use_coord_channels, device=device
    )
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for x_raw, y in loader:
        x = prep(x_raw, augment_d4=False)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
        ):
            logits = model(x)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y.detach().cpu().numpy())

    return np.concatenate(all_targets, axis=0), np.concatenate(all_probs, axis=0)


@torch.no_grad()
def benchmark_inference_latency(
    model: nn.Module,
    in_channels: int,
    image_size: int = 64,
    device: torch.device | None = None,
    batch_sizes: tuple[int, ...] = (1, 256),
    n_warmup: int = 10,
    n_iters: int = 50,
) -> dict[str, dict[str, float]]:
    """Measure real wall-clock latency (ms/wafer) and throughput on GPU and/or CPU."""
    results: dict[str, dict[str, float]] = {}

    devices_to_test: list[tuple[str, torch.device]] = []
    if device is not None and device.type == "cuda":
        devices_to_test.append(("gpu", device))
    devices_to_test.append(("cpu", torch.device("cpu")))

    for label, dev in devices_to_test:
        m = copy.deepcopy(model).to(dev).eval()
        amp_dtype = _select_amp_dtype(dev)
        dev_res: dict[str, float] = {}

        for bs in batch_sizes:
            iters = min(n_iters, 10) if (dev.type == "cpu" and bs > 1) else n_iters
            warm = min(n_warmup, 3) if dev.type == "cpu" else n_warmup
            dummy = torch.randn(bs, in_channels, image_size, image_size, device=dev)

            for _ in range(warm):
                with torch.amp.autocast(
                    device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None
                ):
                    _ = m(dummy)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

            t0 = time.perf_counter()
            for _ in range(iters):
                with torch.amp.autocast(
                    device_type=dev.type, dtype=amp_dtype, enabled=amp_dtype is not None
                ):
                    _ = m(dummy)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            elapsed = time.perf_counter() - t0

            ms_per_batch = (elapsed * 1000.0) / iters
            ms_per_wafer = ms_per_batch / bs
            wafers_per_sec = (bs * iters) / max(elapsed, 1e-9)
            dev_res[f"bs{bs}_ms_per_wafer"] = round(ms_per_wafer, 4)
            dev_res[f"bs{bs}_wafers_per_sec"] = round(wafers_per_sec, 1)

        results[label] = dev_res

    return results


def train_torch_classifier(
    model: nn.Module,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    use_coord_channels: bool = True,
    augment_d4: bool = True,
    image_size: int = 64,
    epochs: int = 16,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    patience: int = 5,
    grad_clip_norm: float = 2.0,
    checkpoint_path: str | Path | None = None,
    exp_name: str = "torch_model",
) -> tuple[nn.Module, dict[str, Any], np.ndarray, np.ndarray]:
    """Train a PyTorch wafer classifier, keeping the best Val Macro-F1 checkpoint."""
    model = model.to(device)
    amp_dtype = _select_amp_dtype(device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    prep = BatchWaferPreprocessor(
        image_size=image_size, use_coord_channels=use_coord_channels, device=device
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.02
    )

    best_val_f1 = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    t_train0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_seen = 0

        for x_raw, y in train_loader:
            x = prep(x_raw, augment_d4=augment_d4)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
            ):
                logits = model(x)
                loss = criterion(logits, y)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            bs = int(y.shape[0])
            running_loss += float(loss.item()) * bs
            n_seen += bs

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)

        y_val, val_probs = predict_proba(
            model, val_loader, device, use_coord_channels=use_coord_channels, image_size=image_size
        )
        val_metrics = evaluate_multiclass(y_val, val_probs)
        val_f1 = float(val_metrics["macro_f1"])
        ep_sec = time.perf_counter() - t_ep0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_macro_f1": val_f1,
                "val_defect_macro_f1": float(val_metrics["defect_macro_f1"]),
                "val_accuracy": float(val_metrics["accuracy"]),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
                "epoch_seconds": round(ep_sec, 2),
            }
        )
        print(
            f"[{exp_name}] Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | "
            f"val_macro_f1={val_f1:.4f} | val_def8_f1={val_metrics['defect_macro_f1']:.4f} | "
            f"{ep_sec:.1f}s",
            flush=True,
        )

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(
                    f"[{exp_name}] Early stopping at epoch {epoch} (best epoch {best_epoch}).",
                    flush=True,
                )
                break

    total_train_sec = time.perf_counter() - t_train0

    if best_state is not None:
        model.load_state_dict(best_state)
        if checkpoint_path is not None:
            ckpt = Path(checkpoint_path)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "exp_name": exp_name,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_val_f1,
                    "state_dict": best_state,
                },
                ckpt,
            )

    y_val, best_val_probs = predict_proba(
        model, val_loader, device, use_coord_channels=use_coord_channels, image_size=image_size
    )
    y_test, best_test_probs = predict_proba(
        model, test_loader, device, use_coord_channels=use_coord_channels, image_size=image_size
    )

    result = {
        "exp_name": exp_name,
        "params": count_parameters(model),
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "float32",
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "train_seconds": round(total_train_sec, 2),
        "val": evaluate_multiclass(y_val, best_val_probs),
        "test": evaluate_multiclass(y_test, best_test_probs),
        "history": history,
    }
    return model, result, best_val_probs, best_test_probs
