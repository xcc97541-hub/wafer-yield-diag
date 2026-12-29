"""PyTorch Dataset and class-balanced sampler for dual-channel 64x64 wafer maps."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from wafer_diag.data.preprocess import apply_d4_transform, make_coord_channels


class WaferMapDataset(Dataset):
    """In-memory or memory-mapped dataset serving ``(C, S, S)`` wafer tensors.

    Channels:
      - ``use_coord_channels=False`` -> 2 channels: ``[valid_mask, fail_mask]``
      - ``use_coord_channels=True``  -> 5 channels: ``[valid_mask, fail_mask, x, y, r]``

    Dihedral group D4 augmentation (4 rotations x 2 reflections) is applied ONLY
    to the spatial wafer channels BEFORE concatenating the canonical ``(x, y, r)``
    coordinate grid.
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
            self.labels = np.asarray(labels[indices], dtype=np.int64)
            if preload_to_ram:
                self.maps_u8 = np.ascontiguousarray(maps_u8[indices], dtype=np.uint8)
                self._indices = None
            else:
                self.maps_u8 = maps_u8
                self._indices = np.asarray(indices, dtype=np.int64)
        else:
            self.labels = np.asarray(labels, dtype=np.int64)
            self.maps_u8 = (
                np.ascontiguousarray(maps_u8, dtype=np.uint8) if preload_to_ram else maps_u8
            )
            self._indices = None

        self.use_coord_channels = bool(use_coord_channels)
        self.augment_d4 = bool(augment_d4)
        target_size = int(maps_u8.shape[-1])
        self._coords = make_coord_channels(target_size) if self.use_coord_channels else None

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        raw_idx = int(self._indices[idx]) if self._indices is not None else idx
        x = self.maps_u8[raw_idx].astype(np.float32) * (1.0 / 255.0)  # (2, S, S)

        if self.augment_d4:
            k = int(torch.randint(0, 4, (1,)).item())
            flip_h = bool(torch.randint(0, 2, (1,)).item())
            x = apply_d4_transform(x, k_rot90=k, flip_h=flip_h)

        if self._coords is not None:
            x = np.concatenate([x, self._coords], axis=0)

        return torch.from_numpy(x), int(self.labels[idx])


def build_class_balanced_sampler(
    labels: np.ndarray,
    power: float = 0.5,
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
