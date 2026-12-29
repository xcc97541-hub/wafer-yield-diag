"""Scale-invariant physics, polar, 2D-FFT, Radon-line, and morphology feature extractor.

Every feature is extracted directly from the original-resolution wafer map
(with a fixed-grid 2D FFT / Radon projection for scale invariance) so single-die
scratches and exact connected-component topology are preserved.

Optional resolution/dieSize features are isolated in ``SIZE_SHORTCUT_FEATURES``
so downstream experiments can explicitly audit shortcut learning.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import ndimage
from tqdm import tqdm

from wafer_diag.data.preprocess import resample_mask_2d

_RADIAL_EDGES = np.array([0.0, 0.20, 0.40, 0.60, 0.80, 0.92, 1.50], dtype=np.float32)
_N_RINGS = len(_RADIAL_EDGES) - 1  # 6 concentric rings
_N_SECTORS = 8  # 45-degree angular wedges

SIZE_SHORTCUT_FEATURES: tuple[str, ...] = (
    "shortcut_map_h",
    "shortcut_map_w",
    "shortcut_aspect_ratio",
    "shortcut_log_valid_dies",
)


def get_feature_names(include_size_shortcut: bool = False) -> list[str]:
    """Return canonical ordered feature names matching ``extract_wafer_features``."""
    names: list[str] = [
        # 1. Global yield/failure ratios (scale-invariant)
        "fail_rate",
        "log1p_fail_rate_100",
        "valid_fill_ratio",
        # 2. Concentric radial ring fail rates & fail shares (12)
        *(f"ring_fail_rate_{i}" for i in range(_N_RINGS)),
        *(f"ring_fail_share_{i}" for i in range(_N_RINGS)),
        # 3. Radial moments & contrasts (6)
        "radial_mean_r",
        "radial_std_r",
        "radial_q25",
        "radial_q75",
        "edge_to_center_ratio",
        "midring_to_center_ratio",
        # 4. Angular sector symmetry & nematic/polar order parameters (9)
        "sector_rate_max",
        "sector_rate_min",
        "sector_rate_std",
        "sector_max_to_mean",
        "sector_top2_share",
        "sector_entropy",
        "sector_opposite_corr",
        "polar_order_r1",
        "nematic_order_r2",
        # 5. 2D FFT spatial-frequency spectrum features (8)
        "fft_power_low_k",
        "fft_power_mid_k",
        "fft_power_high_k",
        "fft_power_vhigh_k",
        "fft_spectral_entropy",
        "fft_angular_anisotropy",
        "fft_high_to_low_ratio",
        "fft_total_ac_energy",
        # 6. Discrete 4-axis Radon line-projection features (6)
        "radon_max_line_density",
        "radon_max_to_mean",
        "radon_peak_contrast",
        "radon_band3_share",
        "radon_angle_std",
        "radon_best_line_share",
        # 7. Connected-component morphology & spatial autocorrelation (12)
        "cc_count_per_valid",
        "cc_count_per_fail",
        "cc_largest_frac_of_fails",
        "cc_largest_frac_of_valid",
        "cc_top3_frac_of_fails",
        "cc_isolated_single_frac",
        "cc_largest_bbox_aspect",
        "cc_largest_fill_ratio",
        "cc_largest_elongation",
        "cc_largest_mean_r",
        "cc_largest_std_r",
        "neighbor4_fail_excess",
    ]
    if include_size_shortcut:
        names.extend(SIZE_SHORTCUT_FEATURES)
    return names


@lru_cache(maxsize=512)
def _polar_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached normalized polar coordinates ``(r, theta, ring_idx, sector_idx)``."""
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32) if h > 1 else np.zeros(1, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32) if w > 1 else np.zeros(1, dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    theta = np.arctan2(yy, xx)  # [-pi, pi]
    ring_idx = np.clip(np.searchsorted(_RADIAL_EDGES[1:], r, side="right"), 0, _N_RINGS - 1)
    sector_idx = np.clip(
        np.floor((theta + np.pi) / (2.0 * np.pi) * _N_SECTORS).astype(np.int32),
        0,
        _N_SECTORS - 1,
    )
    return r, theta, ring_idx, sector_idx


@lru_cache(maxsize=16)
def _fft_masks(grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached radial wavenumber bands and angular wedges for 2D FFT power spectrum."""
    fy = np.fft.fftfreq(grid_size)
    fx = np.fft.rfftfreq(grid_size)
    fyy, fxx = np.meshgrid(fy, fx, indexing="ij")
    kr = np.sqrt(fxx * fxx + fyy * fyy)
    # Exclude DC (0, 0)
    ac = kr > 1e-9
    k_max = 0.5 * np.sqrt(2.0)
    kn = kr / k_max
    b1 = ac & (kn <= 0.18)
    b2 = ac & (kn > 0.18) & (kn <= 0.40)
    b3 = ac & (kn > 0.40) & (kn <= 0.68)
    b4 = ac & (kn > 0.68)
    # 8 angular wedges in half-plane [0, pi)
    ang = np.mod(np.arctan2(fyy, fxx), np.pi)
    ang_idx = np.clip(np.floor(ang / np.pi * 8).astype(np.int32), 0, 7)
    return b1, b2, b3, b4, np.where(ac, ang_idx, -1)


def _extract_radon_4axis(fail_grid: np.ndarray, valid_grid: np.ndarray) -> tuple[float, ...]:
    """Fast discrete Radon projections along 0, 90, 45, and 135 degrees."""
    eps = 1e-6
    total_fail = float(fail_grid.sum())
    if total_fail <= eps:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    n = fail_grid.shape[0]
    row_f = fail_grid.sum(axis=1)
    row_v = valid_grid.sum(axis=1)
    col_f = fail_grid.sum(axis=0)
    col_v = valid_grid.sum(axis=0)

    diag1_f = np.array([np.trace(fail_grid, offset=k) for k in range(-(n - 1), n)], dtype=np.float32)
    diag1_v = np.array([np.trace(valid_grid, offset=k) for k in range(-(n - 1), n)], dtype=np.float32)
    flipped_f = np.fliplr(fail_grid)
    flipped_v = np.fliplr(valid_grid)
    diag2_f = np.array([np.trace(flipped_f, offset=k) for k in range(-(n - 1), n)], dtype=np.float32)
    diag2_v = np.array([np.trace(flipped_v, offset=k) for k in range(-(n - 1), n)], dtype=np.float32)

    axis_max_dens = []
    axis_max_ratio = []
    best_line_share = 0.0
    best_band3_share = 0.0
    best_contrast = 0.0

    for pf, pv in ((row_f, row_v), (col_f, col_v), (diag1_f, diag1_v), (diag2_f, diag2_v)):
        valid_lines = pv >= 3.0
        if not np.any(valid_lines):
            axis_max_dens.append(0.0)
            axis_max_ratio.append(0.0)
            continue
        dens = np.zeros_like(pf)
        dens[valid_lines] = pf[valid_lines] / np.maximum(pv[valid_lines], eps)
        idx_max = int(np.argmax(dens))
        max_d = float(dens[idx_max])
        mean_d = float(dens[valid_lines].mean())
        std_d = float(dens[valid_lines].std())
        axis_max_dens.append(max_d)
        axis_max_ratio.append(max_d / (mean_d + 1e-4))
        contrast = (max_d - mean_d) / (std_d + 1e-4)
        if contrast > best_contrast:
            best_contrast = contrast

        # Peak fail concentration on strongest single line and 3-line band
        idx_f = int(np.argmax(pf))
        line_share = float(pf[idx_f] / (total_fail + eps))
        lo = max(0, idx_f - 1)
        hi = min(len(pf), idx_f + 2)
        band3_share = float(pf[lo:hi].sum() / (total_fail + eps))
        if line_share > best_line_share:
            best_line_share = line_share
        if band3_share > best_band3_share:
            best_band3_share = band3_share

    return (
        float(max(axis_max_dens)),
        float(max(axis_max_ratio)),
        float(best_contrast),
        float(best_band3_share),
        float(np.std(axis_max_dens)),
        float(best_line_share),
    )


def extract_wafer_features(
    raw_map: np.ndarray,
    fft_grid_size: int = 32,
    include_size_shortcut: bool = False,
) -> np.ndarray:
    """Extract a 1D float32 feature vector for a single original-resolution wafer map."""
    arr = np.asarray(raw_map, dtype=np.uint8)
    h, w = arr.shape
    eps = 1e-6

    valid_mask = arr > 0
    fail_mask = arr == 2
    n_valid = int(np.count_nonzero(valid_mask))
    n_fail = int(np.count_nonzero(fail_mask))

    fail_rate = float(n_fail / max(n_valid, 1))
    valid_fill_ratio = float(n_valid / max(h * w, 1))

    # --- Polar radial & angular features (original resolution) ---
    r_grid, theta_grid, ring_idx, sector_idx = _polar_grid(h, w)
    v_rings = ring_idx[valid_mask]
    f_rings = ring_idx[fail_mask]

    ring_valid_cnt = np.bincount(v_rings, minlength=_N_RINGS).astype(np.float32)
    ring_fail_cnt = np.bincount(f_rings, minlength=_N_RINGS).astype(np.float32)
    ring_fail_rate = ring_fail_cnt / np.maximum(ring_valid_cnt, 1.0)
    ring_fail_share = ring_fail_cnt / max(float(n_fail), 1.0)

    if n_fail > 0:
        fail_r = r_grid[fail_mask]
        fail_theta = theta_grid[fail_mask]
        radial_mean_r = float(fail_r.mean())
        radial_std_r = float(fail_r.std())
        radial_q25, radial_q75 = np.percentile(fail_r, [25.0, 75.0])
        # Polar & nematic order parameters (from condensed matter / directional statistics)
        polar_order_r1 = float(np.abs(np.mean(np.exp(1j * fail_theta))))
        nematic_order_r2 = float(np.abs(np.mean(np.exp(2j * fail_theta))))
    else:
        radial_mean_r = 0.0
        radial_std_r = 0.0
        radial_q25 = 0.0
        radial_q75 = 0.0
        polar_order_r1 = 0.0
        nematic_order_r2 = 0.0

    center_rate = float(0.5 * (ring_fail_rate[0] + ring_fail_rate[1]))
    mid_rate = float(0.5 * (ring_fail_rate[2] + ring_fail_rate[3]))
    edge_rate = float(0.5 * (ring_fail_rate[4] + ring_fail_rate[5]))
    edge_to_center_ratio = float((edge_rate + 1e-3) / (center_rate + 1e-3))
    midring_to_center_ratio = float((mid_rate + 1e-3) / (center_rate + 1e-3))

    # Angular sector statistics
    sec_valid = np.bincount(sector_idx[valid_mask], minlength=_N_SECTORS).astype(np.float32)
    sec_fail = np.bincount(sector_idx[fail_mask], minlength=_N_SECTORS).astype(np.float32)
    sec_rate = sec_fail / np.maximum(sec_valid, 1.0)
    sec_max = float(sec_rate.max())
    sec_min = float(sec_rate.min())
    sec_std = float(sec_rate.std())
    sec_mean = float(sec_rate.mean())
    sec_max_to_mean = float(sec_max / (sec_mean + 1e-4))
    sec_sorted = np.sort(sec_fail)
    sec_top2_share = float(sec_sorted[-2:].sum() / max(float(n_fail), 1.0))
    sec_prob = sec_fail / max(float(n_fail), 1.0)
    sec_nz = sec_prob[sec_prob > 0]
    sec_entropy = float(-np.sum(sec_nz * np.log(sec_nz)) / np.log(_N_SECTORS)) if len(sec_nz) else 0.0

    # Opposite sector symmetry (high for Edge-Ring/Donut, low for one-sided Edge-Loc)
    half = _N_SECTORS // 2
    s_a, s_b = sec_rate[:half], sec_rate[half:]
    denom_opp = float(np.linalg.norm(s_a) * np.linalg.norm(s_b))
    sec_opp_corr = float(np.dot(s_a, s_b) / denom_opp) if denom_opp > eps else 0.0

    # --- Scale-invariant 2D FFT & 4-axis Radon on fixed grid ---
    valid_grid = resample_mask_2d(valid_mask.astype(np.float32), target_size=fft_grid_size)
    fail_grid = np.minimum(
        resample_mask_2d(fail_mask.astype(np.float32), target_size=fft_grid_size),
        valid_grid,
    )
    # Zero-mean signal inside wafer to isolate spatial pattern spectrum
    centered = fail_grid - float(fail_grid.mean())
    spec_power = np.abs(np.fft.rfft2(centered)) ** 2
    b1, b2, b3, b4, ang_idx = _fft_masks(fft_grid_size)
    total_ac = float(spec_power[ang_idx >= 0].sum())
    if total_ac > 1e-9:
        p_low = float(spec_power[b1].sum() / total_ac)
        p_mid = float(spec_power[b2].sum() / total_ac)
        p_high = float(spec_power[b3].sum() / total_ac)
        p_vhigh = float(spec_power[b4].sum() / total_ac)
        ac_vals = spec_power[ang_idx >= 0]
        p_ac = ac_vals / total_ac
        p_ac = p_ac[p_ac > 0]
        fft_entropy = float(-np.sum(p_ac * np.log(p_ac)) / np.log(len(ac_vals)))
        ang_energy = np.array(
            [spec_power[ang_idx == a].sum() for a in range(8)], dtype=np.float64
        )
        fft_anisotropy = float(ang_energy.max() / (ang_energy.mean() + 1e-9))
        fft_hi_lo = float((p_high + p_vhigh + 1e-4) / (p_low + 1e-4))
    else:
        p_low = p_mid = p_high = p_vhigh = fft_entropy = fft_anisotropy = fft_hi_lo = 0.0

    radon_feats = _extract_radon_4axis(fail_grid, valid_grid)

    # --- Connected-component morphology & 4-neighbor spatial autocorrelation ---
    if n_fail > 0:
        structure8 = np.ones((3, 3), dtype=np.int8)
        cc_map, n_cc = ndimage.label(fail_mask, structure=structure8)
        cc_sizes = np.bincount(cc_map.ravel())[1:]  # exclude background 0
        cc_sorted_idx = np.argsort(cc_sizes)[::-1]
        largest_id = int(cc_sorted_idx[0]) + 1
        largest_sz = int(cc_sizes[largest_id - 1])
        top3_sz = int(cc_sizes[cc_sorted_idx[:3]].sum())
        n_isolated = int(np.count_nonzero(cc_sizes == 1))

        cc_count_per_valid = float(n_cc / max(n_valid, 1))
        cc_count_per_fail = float(n_cc / max(n_fail, 1))
        cc_largest_frac_fails = float(largest_sz / n_fail)
        cc_largest_frac_valid = float(largest_sz / max(n_valid, 1))
        cc_top3_frac_fails = float(top3_sz / n_fail)
        cc_isolated_frac = float(n_isolated / n_fail)

        ys, xs = np.nonzero(cc_map == largest_id)
        # Normalize coordinates to unit wafer [-1, 1] for scale-invariant geometry
        yn = (ys.astype(np.float32) / max(h - 1, 1)) * 2.0 - 1.0
        xn = (xs.astype(np.float32) / max(w - 1, 1)) * 2.0 - 1.0
        span_y = float(ys.max() - ys.min() + 1) / max(h, 1)
        span_x = float(xs.max() - xs.min() + 1) / max(w, 1)
        bbox_aspect = float(max(span_y, span_x) / max(min(span_y, span_x), 1e-4))
        bbox_area = max((int(ys.max() - ys.min()) + 1) * (int(xs.max() - xs.min()) + 1), 1)
        largest_fill = float(largest_sz / bbox_area)

        if largest_sz >= 3:
            cov = np.cov(np.vstack([yn, xn]))
            eigvals = np.linalg.eigvalsh(cov)
            l_small = max(float(eigvals[0]), 1e-6)
            l_large = max(float(eigvals[1]), 1e-6)
            elongation = float(np.sqrt(l_large / l_small))
        else:
            elongation = 1.0

        lcc_r = np.sqrt(xn * xn + yn * yn)
        lcc_mean_r = float(lcc_r.mean())
        lcc_std_r = float(lcc_r.std())

        # 4-neighbor fail probability excess over random baseline fail_rate
        f_i = fail_mask.astype(np.int32)
        v_i = valid_mask.astype(np.int32)
        # Sum of 4-connected failed & valid neighbors
        nbr_f = np.zeros_like(f_i)
        nbr_v = np.zeros_like(v_i)
        nbr_f[1:, :] += f_i[:-1, :]
        nbr_f[:-1, :] += f_i[1:, :]
        nbr_f[:, 1:] += f_i[:, :-1]
        nbr_f[:, :-1] += f_i[:, 1:]
        nbr_v[1:, :] += v_i[:-1, :]
        nbr_v[:-1, :] += v_i[1:, :]
        nbr_v[:, 1:] += v_i[:, :-1]
        nbr_v[:, :-1] += v_i[:, 1:]
        tot_nbr_v = int(nbr_v[fail_mask].sum())
        nbr_fail_prob = float(nbr_f[fail_mask].sum() / max(tot_nbr_v, 1))
        neighbor4_excess = float(nbr_fail_prob - fail_rate)
    else:
        cc_count_per_valid = 0.0
        cc_count_per_fail = 0.0
        cc_largest_frac_fails = 0.0
        cc_largest_frac_valid = 0.0
        cc_top3_frac_fails = 0.0
        cc_isolated_frac = 0.0
        bbox_aspect = 1.0
        largest_fill = 0.0
        elongation = 1.0
        lcc_mean_r = 0.0
        lcc_std_r = 0.0
        neighbor4_excess = 0.0

    feats: list[float] = [
        fail_rate,
        float(np.log1p(fail_rate * 100.0)),
        valid_fill_ratio,
        *ring_fail_rate.tolist(),
        *ring_fail_share.tolist(),
        radial_mean_r,
        radial_std_r,
        float(radial_q25),
        float(radial_q75),
        edge_to_center_ratio,
        midring_to_center_ratio,
        sec_max,
        sec_min,
        sec_std,
        sec_max_to_mean,
        sec_top2_share,
        sec_entropy,
        sec_opp_corr,
        polar_order_r1,
        nematic_order_r2,
        p_low,
        p_mid,
        p_high,
        p_vhigh,
        fft_entropy,
        fft_anisotropy,
        fft_hi_lo,
        float(np.log1p(total_ac)),
        *radon_feats,
        cc_count_per_valid,
        cc_count_per_fail,
        cc_largest_frac_fails,
        cc_largest_frac_valid,
        cc_top3_frac_fails,
        cc_isolated_frac,
        bbox_aspect,
        largest_fill,
        elongation,
        lcc_mean_r,
        lcc_std_r,
        neighbor4_excess,
    ]
    if include_size_shortcut:
        feats.extend(
            [
                float(h),
                float(w),
                float(h / max(w, 1)),
                float(np.log1p(n_valid)),
            ]
        )

    vec = np.asarray(feats, dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def _extract_chunk(args: tuple[list[np.ndarray], int, bool]) -> np.ndarray:
    maps, fft_grid_size, include_size_shortcut = args
    n = len(maps)
    n_feats = len(get_feature_names(include_size_shortcut=include_size_shortcut))
    out = np.empty((n, n_feats), dtype=np.float32)
    for i, m in enumerate(maps):
        out[i] = extract_wafer_features(
            m, fft_grid_size=fft_grid_size, include_size_shortcut=include_size_shortcut
        )
    return out


def extract_feature_matrix(
    maps: list[np.ndarray] | object,
    wafer_ids: np.ndarray,
    fft_grid_size: int = 32,
    include_size_shortcut: bool = True,
    n_jobs: int = 1,
    chunk_size: int = 2048,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Extract features for an indexable sequence (list or RaggedWaferStore).

    Note: By default computes all columns including ``SIZE_SHORTCUT_FEATURES`` in
    one pass so the cached Parquet supports both pure-physics and shortcut-ablation
    runs without recomputing features.
    """
    n = len(wafer_ids)
    feat_names = get_feature_names(include_size_shortcut=include_size_shortcut)

    if n_jobs == 1 or n < chunk_size * 2:
        mat = np.empty((n, len(feat_names)), dtype=np.float32)
        indices = range(n)
        if show_progress:
            indices = tqdm(indices, desc="Extracting physics/spectral features", unit="wafer")
        for i in indices:
            mat[i] = extract_wafer_features(
                maps[i], fft_grid_size=fft_grid_size, include_size_shortcut=include_size_shortcut
            )
    else:
        max_workers = None if n_jobs < 0 else n_jobs
        chunks = [
            ([maps[j] for j in range(s, min(s + chunk_size, n))], fft_grid_size, include_size_shortcut)
            for s in range(0, n, chunk_size)
        ]
        parts: list[np.ndarray] = []
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            it = pool.map(_extract_chunk, chunks)
            if show_progress:
                it = tqdm(it, total=len(chunks), desc="Extracting features (parallel)", unit="chunk")
            for part in it:
                parts.append(part)
        mat = np.vstack(parts)

    df = pd.DataFrame(mat, columns=feat_names)
    df.insert(0, "wafer_id", np.asarray(wafer_ids, dtype=np.int64))
    return df
