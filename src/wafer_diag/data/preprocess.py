"""Wafer map dual-channel resampling, polar CoordConv, D4 symmetry, and noise injection."""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1024)
def _build_resample_matrix_1d(src_len: int, target_len: int) -> np.ndarray:
    """Build a ``(target_len, src_len)`` float32 resampling operator.

    - ``src_len > target_len``: exact fractional-overlap box-area average (preserves mass/density).
    - ``src_len < target_len``: piecewise-linear interpolation.
    - ``src_len == target_len``: identity matrix.
    """
    if src_len == target_len:
        return np.eye(src_len, dtype=np.float32)

    mat = np.zeros((target_len, src_len), dtype=np.float32)
    if src_len > target_len:
        edges = np.linspace(0.0, float(src_len), target_len + 1, dtype=np.float64)
        for j in range(target_len):
            a, b = edges[j], edges[j + 1]
            i0 = int(np.floor(a))
            i1 = min(int(np.ceil(b)), src_len)
            idx = np.arange(i0, i1)
            left = np.maximum(idx.astype(np.float64), a)
            right = np.minimum((idx + 1).astype(np.float64), b)
            weights = np.maximum(right - left, 0.0) / max(b - a, 1e-12)
            mat[j, i0:i1] = weights.astype(np.float32)
    else:
        coords = np.linspace(0.0, float(src_len - 1), target_len, dtype=np.float64)
        lo = np.floor(coords).astype(np.int64)
        hi = np.minimum(lo + 1, src_len - 1)
        alpha = (coords - lo).astype(np.float32)
        rows = np.arange(target_len)
        mat[rows, lo] += 1.0 - alpha
        mat[rows, hi] += alpha

    return mat


def resample_mask_2d(mask: np.ndarray, target_size: int = 64) -> np.ndarray:
    """Resample a 2D float mask in [0, 1] to ``(target_size, target_size)`` via cached GEMM.

    Stretching ``(H, W) -> (S, S)`` maps rectangular-die wafer grids back onto a
    physical unit circle, restoring radial symmetry for Center/Donut/Edge-Ring.
    """
    mask_f32 = np.asarray(mask, dtype=np.float32)
    h, w = mask_f32.shape
    w_h = _build_resample_matrix_1d(h, target_size)
    w_w = _build_resample_matrix_1d(w, target_size)
    out = (w_h @ mask_f32) @ w_w.T
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def wafer_to_dual_channel(raw_map: np.ndarray, target_size: int = 64) -> np.ndarray:
    """Convert raw discrete ``{0, 1, 2}`` wafer map into ``(2, S, S)`` float32 masks.

    Channels:
      - ch0: ``valid_die_mask`` (``raw_map > 0``)
      - ch1: ``fail_die_mask`` (``raw_map == 2``)

    Separating masks prevents the classic ``(0 + 2)/2 = 1`` semantic corruption
    caused by naively resizing discrete ``{0, 1, 2}`` maps with bilinear interpolation.
    """
    valid_mask = (raw_map > 0).astype(np.float32)
    fail_mask = (raw_map == 2).astype(np.float32)

    valid_ch = resample_mask_2d(valid_mask, target_size=target_size)
    fail_ch = resample_mask_2d(fail_mask, target_size=target_size)
    fail_ch = np.minimum(fail_ch, valid_ch)
    return np.stack([valid_ch, fail_ch], axis=0)


def make_coord_channels(size: int = 64) -> np.ndarray:
    """Generate static ``(3, size, size)`` CoordConv channels: ``(x, y, r)``."""
    lin = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy).astype(np.float32)
    return np.stack([xx, yy, rr], axis=0)


def apply_d4_transform(tensor_chw: np.ndarray, k_rot90: int, flip_h: bool) -> np.ndarray:
    """Apply dihedral group D4 symmetry (rot90 + optional horizontal flip) on ``(C, H, W)``."""
    out = np.rot90(tensor_chw, k=k_rot90 % 4, axes=(1, 2))
    if flip_h:
        out = np.flip(out, axis=2)
    return np.ascontiguousarray(out)


def inject_random_die_noise(
    raw_map: np.ndarray,
    noise_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Flip healthy active dies (1 -> 2) with probability ``noise_rate``.

    Background (0) and existing failed dies (2) remain untouched, simulating
    elevated random baseline defect density (lower spatial SNR) on wafer sort.
    """
    if not (0.0 <= noise_rate <= 1.0):
        raise ValueError(f"noise_rate must be in [0, 1], got {noise_rate}")
    noisy = np.asarray(raw_map, dtype=np.uint8).copy()
    if noise_rate == 0.0:
        return noisy
    healthy_mask = noisy == 1
    n_healthy = int(np.count_nonzero(healthy_mask))
    if n_healthy == 0:
        return noisy
    flips = rng.random(n_healthy) < noise_rate
    noisy[healthy_mask] = np.where(flips, np.uint8(2), np.uint8(1))
    return noisy
