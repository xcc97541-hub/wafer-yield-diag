"""Unit tests for dual-channel resampling, CoordConv, D4 symmetry, and noise injection."""

from __future__ import annotations

import numpy as np
import pytest

from wafer_diag.data.preprocess import (
    apply_d4_transform,
    inject_random_die_noise,
    make_coord_channels,
    wafer_to_dual_channel,
)


def test_dual_channel_no_false_healthy_creation() -> None:
    """Border between background (0) and fail (2) must not create false healthy mass."""
    raw = np.zeros((20, 20), dtype=np.uint8)
    raw[5:15, 5:15] = 2  # all active dies are failed (0 healthy dies!)

    dual = wafer_to_dual_channel(raw, target_size=64)
    assert dual.shape == (2, 64, 64)
    assert dual.dtype == np.float32
    assert np.all(dual >= 0.0) and np.all(dual <= 1.0)
    # Since every valid die is failed, fail_ch must equal valid_ch everywhere
    np.testing.assert_allclose(dual[1], dual[0], atol=1e-5)


def test_dual_channel_downsampling_preserves_mean_density() -> None:
    """Area downsampling on rectangular high-res wafer preserves total fail density."""
    raw = np.ones((160, 80), dtype=np.uint8)
    raw[:, :40] = 2  # exactly 50% failed dies

    dual = wafer_to_dual_channel(raw, target_size=64)
    assert np.isclose(float(dual[0].mean()), 1.0, atol=1e-5)
    assert np.isclose(float(dual[1].mean()), 0.5, atol=1e-3)


def test_coord_channels_and_d4_symmetry() -> None:
    coords = make_coord_channels(64)
    assert coords.shape == (3, 64, 64)
    assert np.isclose(coords[0].min(), -1.0) and np.isclose(coords[0].max(), 1.0)
    assert np.isclose(coords[2].max(), np.sqrt(2.0), atol=1e-5)

    sample = np.arange(2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8)
    # 4 rotations of 90 deg must return identity
    cur = sample
    for _ in range(4):
        cur = apply_d4_transform(cur, k_rot90=1, flip_h=False)
    np.testing.assert_array_equal(cur, sample)
    # Double flip must return identity
    flipped = apply_d4_transform(apply_d4_transform(sample, 0, True), 0, True)
    np.testing.assert_array_equal(flipped, sample)


def test_inject_random_die_noise_preserves_bg_and_existing_fails() -> None:
    raw = np.zeros((100, 100), dtype=np.uint8)
    raw[10:90, 10:90] = 1  # 6400 healthy dies
    raw[45:55, 45:55] = 2  # 100 pre-existing failed dies

    rng = np.random.default_rng(42)
    noisy0 = inject_random_die_noise(raw, noise_rate=0.0, rng=rng)
    np.testing.assert_array_equal(noisy0, raw)

    noisy10 = inject_random_die_noise(raw, noise_rate=0.10, rng=rng)
    # Background untouched
    assert np.all(noisy10[raw == 0] == 0)
    # Existing failed dies untouched
    assert np.all(noisy10[raw == 2] == 2)
    # Flip fraction among healthy dies close to 10%
    flipped_frac = float(np.mean(noisy10[raw == 1] == 2))
    assert 0.08 <= flipped_frac <= 0.12

    with pytest.raises(ValueError):
        inject_random_die_noise(raw, noise_rate=1.5, rng=rng)
