"""PyTorch unit tests for M1 CoordResNetSE, M2 HybridWaferViT, losses, and trainer."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader  # noqa: E402

from wafer_diag.data.dataset import FastTensorLoader, WaferMapDataset, build_class_balanced_sampler  # noqa: E402
from wafer_diag.engine.trainer import count_parameters, train_torch_classifier  # noqa: E402
from wafer_diag.models.coord_resnet import CoordResNetSE  # noqa: E402
from wafer_diag.models.hybrid_vit import HybridWaferViT  # noqa: E402
from wafer_diag.models.losses import ClassBalancedFocalLoss, compute_class_weights  # noqa: E402


def test_models_forward_and_param_budget() -> None:
    x5 = torch.randn(4, 5, 64, 64)
    x2 = torch.randn(4, 2, 64, 64)

    m1 = CoordResNetSE(in_channels=5, num_classes=9)
    m1_no_coord = CoordResNetSE(in_channels=2, num_classes=9)
    m2 = HybridWaferViT(in_channels=5, num_classes=9)

    assert m1(x5).shape == (4, 9)
    assert m1_no_coord(x2).shape == (4, 9)
    assert m2(x5).shape == (4, 9)

    # Lightweight production latency parameter budgets (<2.5M)
    assert count_parameters(m1) < 2_000_000
    assert count_parameters(m2) < 2_500_000


def test_cb_focal_loss_and_weights() -> None:
    counts = np.array([100, 50, 10, 1000, 500, 15, 80, 120, 10000], dtype=np.int64)
    w_inv = compute_class_weights(counts, mode="inv_sqrt")
    w_eff = compute_class_weights(counts, mode="effective_num", beta=0.999)
    # Rarest class (idx 2, count=10) must get higher weight than majority class (idx 8)
    assert float(w_inv[2]) > float(w_inv[8])
    assert float(w_eff[2]) > float(w_eff[8])

    loss_fn = ClassBalancedFocalLoss(alpha=w_inv, gamma=2.0, label_smoothing=0.02)
    logits = torch.randn(8, 9, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3, 4, 5, 6, 8], dtype=torch.long)
    loss = loss_fn(logits, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))


def test_dataset_d4_and_trainer_smoke(tmp_path) -> None:
    rng = np.random.default_rng(42)
    maps_u8 = rng.integers(0, 255, size=(36, 2, 64, 64), dtype=np.uint8)
    labels = np.repeat(np.arange(9, dtype=np.int64), 4)

    ds = WaferMapDataset(maps_u8, labels, use_coord_channels=True, augment_d4=True)
    x0, y0 = ds[0]
    assert x0.shape == (2, 64, 64)
    assert x0.dtype == torch.uint8
    assert 0 <= y0 < 9

    sampler = build_class_balanced_sampler(labels, power=0.35, seed=42)
    loader = DataLoader(ds, batch_size=12, sampler=sampler)
    eval_loader = DataLoader(
        WaferMapDataset(maps_u8, labels, use_coord_channels=True, augment_d4=False),
        batch_size=18,
    )

    model = CoordResNetSE(in_channels=5, num_classes=9, widths=(16, 32, 32, 64))
    _, res, _, _ = train_torch_classifier(
        model=model,
        criterion=ClassBalancedFocalLoss(gamma=1.0),
        train_loader=loader,
        val_loader=eval_loader,
        test_loader=eval_loader,
        device=torch.device("cpu"),
        use_coord_channels=True,
        augment_d4=True,
        image_size=64,
        epochs=1,
        checkpoint_path=tmp_path / "smoke.pt",
        exp_name="smoke_m1",
    )
    assert (tmp_path / "smoke.pt").exists()
    assert res["epochs_ran"] == 1
    assert "macro_f1" in res["test"]

    # Also verify zero-IPC FastTensorLoader iteration
    fast_loader = FastTensorLoader(maps_u8, labels, batch_size=12, shuffle=True, seed=42)
    bx, by = next(iter(fast_loader))
    assert bx.shape == (12, 2, 64, 64)
    assert by.shape == (12,)
