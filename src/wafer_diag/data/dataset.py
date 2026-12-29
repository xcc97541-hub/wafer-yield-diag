"""Fast PyTorch Dataset and GPU-vectorized D4 / CoordConv batch transform."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from wafer_diag.data.preprocess import make_coord_channels


class WaferMapDataset(Dataset):
    """Fast uint8 dataset returning ``(2, S, S)`` uint8 tensors for GPU-side preprocessing.

    Moving float conversion, D4 dihedral augmentation, and static CoordConv
    ``(x, y, r)`` concatenation to GPU eliminates CPU DataLoader bottlenecks.
    """

    def __init__(
        self,
        maps_u8: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray | None = None,
        use_coord_channels: bool = True,
        augment_d4: bool = False,
        preload_to_ram: bool = True,
    ) -> None:
        if indices is not None:
            self.labels = torch.as_tensor(np.asarray(labels[indices], dtype=np.int64))
            if preload_to_ram:
                self.maps_u8 = torch.from_numpy(
                    np.ascontiguousarray(maps_u8[indices], dtype=np.uint8)
                )
                self._indices = None
            else:
                self.maps_u8 = maps_u8
                self._indices = np.asarray(indices, dtype=np.int64)
        else:
            self.labels = torch.as_tensor(np.asarray(labels, dtype=np.int64))
            self.maps_u8 = (
                torch.from_numpy(np.ascontiguousarray(maps_u8, dtype=np.uint8))
                if preload_to_ram
                else maps_u8
            )
            self._indices = None

        self.use_coord_channels = bool(use_coord_channels)
        self.augment_d4 = bool(augment_d4)
        self.image_size = int(maps_u8.shape[-1])

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self._indices is not None:
            raw = torch.from_numpy(np.asarray(self.maps_u8[int(self._indices[idx])], dtype=np.uint8))
        elif isinstance(self.maps_u8, torch.Tensor):
            raw = self.maps_u8[idx]
        else:
            raw = torch.from_numpy(np.asarray(self.maps_u8[idx], dtype=np.uint8))
        return raw, int(self.labels[idx].item())


class BatchWaferPreprocessor:
    """GPU-vectorized uint8->float32 scaling, D4 symmetry augmentation, and CoordConv append."""

    def __init__(
        self,
        image_size: int = 64,
        use_coord_channels: bool = True,
        device: torch.device | None = None,
    ) -> None:
        self.use_coord_channels = bool(use_coord_channels)
        self.device = device or torch.device("cpu")
        if self.use_coord_channels:
            coords = torch.from_numpy(make_coord_channels(image_size)).unsqueeze(0)  # (1, 3, S, S)
            self._coords: torch.Tensor | None = coords.to(self.device)
        else:
            self._coords = None

    def __call__(self, x_u8: torch.Tensor, augment_d4: bool = False) -> torch.Tensor:
        x = x_u8.to(self.device, non_blocking=True)
        if x.dtype == torch.uint8:
            x = x.float().mul_(1.0 / 255.0)
        else:
            x = x.float()

        if augment_d4:
            bsz = x.shape[0]
            # Vectorized per-sample dihedral D4 augmentation on GPU (8 orientations)
            k = torch.randint(0, 4, (bsz,), device=x.device)
            flip_h = torch.randint(0, 2, (bsz,), device=x.device, dtype=torch.bool)
            out = x.clone()
            for r in (1, 2, 3):
                mask = k == r
                if mask.any():
                    out[mask] = torch.rot90(x[mask], k=r, dims=(2, 3))
            if flip_h.any():
                out[flip_h] = torch.flip(out[flip_h], dims=(3,))
            x = out

        if self._coords is not None:
            coords = self._coords.expand(x.shape[0], -1, -1, -1)
            x = torch.cat([x, coords], dim=1)

        return x


class FastTensorLoader:
    """Zero-IPC batch loader keeping compact uint8 wafer maps directly in GPU VRAM or RAM.

    For WM-811K (172,948 x 2 x 64 x 64 uint8 = 1.41 GB total), resident VRAM
    slicing eliminates Python DataLoader per-sample overhead and PCIe transfers,
    speeding up L4/T4 training by ~6-10x.
    """

    def __init__(
        self,
        maps_u8: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor,
        batch_size: int = 512,
        shuffle: bool = False,
        device: torch.device | None = None,
        seed: int = 42,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        if isinstance(maps_u8, torch.Tensor):
            self.x = maps_u8.to(device=self.device, dtype=torch.uint8)
        else:
            self.x = torch.as_tensor(
                np.ascontiguousarray(maps_u8, dtype=np.uint8),
                dtype=torch.uint8,
                device=self.device,
            )
        if isinstance(labels, torch.Tensor):
            self.y = labels.to(device=self.device, dtype=torch.long)
        else:
            self.y = torch.as_tensor(
                np.ascontiguousarray(labels, dtype=np.int64),
                dtype=torch.long,
                device=self.device,
            )
        self.n = int(self.y.shape[0])
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(seed)

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.shuffle:
            perm = torch.randperm(self.n, generator=self._gen, device=self.device)
            for i in range(0, self.n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                yield self.x[idx], self.y[idx]
        else:
            for i in range(0, self.n, self.batch_size):
                yield self.x[i : i + self.batch_size], self.y[i : i + self.batch_size]


def build_class_balanced_sampler(
    labels: np.ndarray | torch.Tensor,
    power: float = 0.35,
    num_samples: int | None = None,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Build a temperature-scaled ``WeightedRandomSampler`` with ``w_c ∝ N_c^{-power}``."""
    labels_arr = np.asarray(labels, dtype=np.int64)
    n_classes = int(labels_arr.max()) + 1
    counts = np.bincount(labels_arr, minlength=n_classes).astype(np.float64)
    class_w = np.where(counts > 0, np.power(np.maximum(counts, 1.0), -power), 0.0)
    sample_w = torch.as_tensor(class_w[labels_arr], dtype=torch.double)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return WeightedRandomSampler(
        weights=sample_w,
        num_samples=num_samples if num_samples is not None else len(labels_arr),
        replacement=True,
        generator=gen,
    )
