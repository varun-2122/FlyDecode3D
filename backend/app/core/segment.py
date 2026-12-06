"""Adaptive speed-based movement segmentation with hysteresis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import uniform_filter1d
from scipy.stats import median_abs_deviation

from app.core.integrate import compute_speed, validate_trajectory_inputs


@dataclass(frozen=True, slots=True)
class AdaptiveThresholds:
    """Data-driven high and low hysteresis thresholds derived from median + k*MAD."""

    theta_high: float
    theta_low: float
    median: float
    mad: float


@dataclass(frozen=True, slots=True)
class Segment:
    """Contiguous active flight segment with sample slice [start_idx, end_idx)."""

    segment_id: int
    start_idx: int
    end_idx: int
    start_time: float
    end_time: float
    duration: float


@dataclass(frozen=True, slots=True)
class SegmentationResult:
    """Full output of adaptive segmentation over a 3D velocity sequence."""

    segments: list[Segment]
    active_mask: NDArray[np.bool_]
    stationary_mask: NDArray[np.bool_]
    segment_ids: NDArray[np.int64]
    speed: NDArray[np.float64]
    smoothed_speed: NDArray[np.float64]
    theta_high: float
    theta_low: float
    median_speed: float
    mad_speed: float


def _validate_speed_1d(speed: ArrayLike) -> NDArray[np.float64]:
    """Validate a 1D non-negative finite speed array."""
    s = np.asarray(speed, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError(f"speed must be a 1D array, got shape {s.shape}.")
    if s.shape[0] == 0:
        raise ValueError("speed must not be empty.")
    if not np.all(np.isfinite(s)):
        raise ValueError("speed must contain only finite values.")
    if np.any(s < 0):
        raise ValueError("speed must be non-negative.")
    return s


def smooth_speed(speed: ArrayLike, window: int = 5) -> NDArray[np.float64]:
    """Apply symmetric zero-phase moving-average smoothing to a 1D speed signal.

    Uses edge clamping (`mode="nearest"`) so boundary velocities do not sag
    toward zero. `window=1` returns a copy without smoothing.
    """
    s = _validate_speed_1d(speed)
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise TypeError("window must be an integer.")
    if window < 1 or int(window) % 2 == 0:
        raise ValueError("window must be a positive odd integer.")
    if int(window) == 1:
        return s.copy()
    return uniform_filter1d(s, size=int(window), mode="nearest")


def _otsu_lower_cluster(
    values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float] | None:
    """Compute exact 1D Otsu split returning (lower_cluster, eta_squared)."""
    n = values.shape[0]
    if n < 10:
        return None
    total_var = float(np.var(values))
    if total_var <= 0.0:
        return None

    sorted_vals = np.sort(values)
    distinct_mask = np.diff(sorted_vals) > 0.0
    if not np.any(distinct_mask):
        return None

    prefix_sum = np.cumsum(sorted_vals)
    total_sum = prefix_sum[-1]

    k = np.flatnonzero(distinct_mask) + 1
    w0 = k / n
    w1 = 1.0 - w0
    mean0 = prefix_sum[k - 1] / k
    mean1 = (total_sum - prefix_sum[k - 1]) / (n - k)

    between_var = w0 * w1 * (mean1 - mean0) ** 2
    best_idx = int(np.argmax(between_var))
    eta_sq = float(between_var[best_idx]) / total_var

    split_count = int(k[best_idx])
    threshold = 0.5 * (float(sorted_vals[split_count - 1]) + float(sorted_vals[split_count]))
    return values[values <= threshold], eta_sq


def _estimate_baseline_samples(speed: NDArray[np.float64]) -> NDArray[np.float64]:
    """Isolate stationary baseline samples when flight bouts make the distribution multimodal.

    For unimodal speed noise, between-class variance ratio stays below ~0.65 so
    all samples are kept. For bimodal pause+flight data (even when flight >50% of
    the recording), isolating the lower mode keeps median and MAD anchored to
    the stationary noise floor.
    """
    min_samples = max(10, int(0.05 * speed.shape[0]))
    baseline = speed
    for _ in range(3):
        split = _otsu_lower_cluster(baseline)
        if split is None:
            break
        lower, eta_sq = split
        if eta_sq < 0.78 or lower.shape[0] < min_samples:
            break
        baseline = lower
    return baseline


def compute_adaptive_thresholds(
    speed: ArrayLike,
    *,
    k_high: float = 4.0,
    k_low: float = 1.5,
    min_threshold: float = 1e-6,
) -> AdaptiveThresholds:
    """Compute adaptive hysteresis thresholds: theta = median(s_base) + k * MAD(s_base).

    Uses normal-consistent MAD (`scipy.stats.median_abs_deviation(..., scale="normal")`)
    on the stationary baseline so `k` corresponds to robust standard deviations
    above the stationary noise floor even when flight occupies >50% of samples.
    """
    s = _validate_speed_1d(speed)

    for name, val in (("k_high", k_high), ("k_low", k_low), ("min_threshold", min_threshold)):
        if not np.isfinite(val) or val < 0:
            raise ValueError(f"{name} must be a finite non-negative number.")

    if k_low > k_high:
        raise ValueError("k_low must be less than or equal to k_high.")

    baseline = _estimate_baseline_samples(s)
    med = float(np.median(baseline))
    mad = float(median_abs_deviation(baseline, scale="normal"))

    theta_high = max(med + float(k_high) * mad, float(min_threshold))
    theta_low = max(med + float(k_low) * mad, float(min_threshold))
    return AdaptiveThresholds(
        theta_high=theta_high,
        theta_low=theta_low,
        median=med,
        mad=mad,
    )


def _apply_hysteresis(
    speed: NDArray[np.float64],
    theta_high: float,
    theta_low: float,
) -> NDArray[np.bool_]:
    """Detect active intervals using dual-threshold hysteresis."""
    active = np.zeros(speed.shape[0], dtype=bool)
    in_segment = False

    for i, val in enumerate(speed):
        if not in_segment:
            if val > theta_high:
                in_segment = True
                active[i] = True
        else:
            if val <= theta_low:
                in_segment = False
            else:
                active[i] = True

    return active


def _extract_runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Extract contiguous True intervals as half-open [start_idx, end_idx) pairs."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _merge_short_gaps(
    runs: list[tuple[int, int]],
    t: NDArray[np.float64],
    max_gap: float,
) -> list[tuple[int, int]]:
    """Merge adjacent active runs separated by gaps shorter than `max_gap` seconds."""
    if not runs or max_gap <= 0.0:
        return list(runs)

    merged: list[tuple[int, int]] = [runs[0]]
    for start_idx, end_idx in runs[1:]:
        prev_start, prev_end = merged[-1]
        gap = float(t[start_idx] - t[prev_end - 1])
        if gap < max_gap:
            merged[-1] = (prev_start, end_idx)
        else:
            merged.append((start_idx, end_idx))
    return merged


def _drop_short_runs(
    runs: list[tuple[int, int]],
    t: NDArray[np.float64],
    min_duration: float,
) -> list[tuple[int, int]]:
    """Discard runs whose elapsed duration is strictly less than `min_duration`."""
    return [
        (start_idx, end_idx)
        for start_idx, end_idx in runs
        if float(t[end_idx - 1] - t[start_idx]) >= min_duration
    ]


def segment_movement(
    t: ArrayLike,
    velocity: ArrayLike,
    *,
    smooth_window: int = 5,
    k_high: float = 4.0,
    k_low: float = 1.5,
    min_threshold: float = 1e-6,
    min_duration: float = 0.05,
    max_gap: float = 0.05,
) -> SegmentationResult:
    """Segment a 3D velocity trajectory into active bouts and stationary pauses.

    Steps:
        1. Compute 3D speed ||v|| and lightly smooth it.
        2. Derive adaptive hysteresis thresholds `median(s) + k * MAD(s)`.
        3. Apply dual-threshold hysteresis (`theta_high` start, `theta_low` end).
        4. Merge gaps shorter than `max_gap`, then drop segments shorter than
           `min_duration` so fragmented bouts heal before filtering artifacts.
    """
    timestamps, v = validate_trajectory_inputs(t, velocity)

    for name, val in (("min_duration", min_duration), ("max_gap", max_gap)):
        if not np.isfinite(val) or val < 0:
            raise ValueError(f"{name} must be a finite non-negative number.")

    speed = compute_speed(v)
    smoothed = smooth_speed(speed, window=smooth_window)
    thresholds = compute_adaptive_thresholds(
        smoothed,
        k_high=k_high,
        k_low=k_low,
        min_threshold=min_threshold,
    )

    raw_mask = _apply_hysteresis(smoothed, thresholds.theta_high, thresholds.theta_low)
    runs = _extract_runs(raw_mask)
    # Merge brief pauses before duration filtering so split bouts heal properly.
    runs = _merge_short_gaps(runs, timestamps, float(max_gap))
    runs = _drop_short_runs(runs, timestamps, float(min_duration))

    n_samples = timestamps.shape[0]
    active_mask = np.zeros(n_samples, dtype=bool)
    segment_ids = np.full(n_samples, -1, dtype=np.int64)
    segments: list[Segment] = []

    for seg_id, (start_idx, end_idx) in enumerate(runs):
        active_mask[start_idx:end_idx] = True
        segment_ids[start_idx:end_idx] = seg_id
        start_time = float(timestamps[start_idx])
        end_time = float(timestamps[end_idx - 1])
        segments.append(
            Segment(
                segment_id=seg_id,
                start_idx=start_idx,
                end_idx=end_idx,
                start_time=start_time,
                end_time=end_time,
                duration=end_time - start_time,
            )
        )

    return SegmentationResult(
        segments=segments,
        active_mask=active_mask,
        stationary_mask=~active_mask,
        segment_ids=segment_ids,
        speed=speed,
        smoothed_speed=smoothed,
        theta_high=thresholds.theta_high,
        theta_low=thresholds.theta_low,
        median_speed=thresholds.median,
        mad_speed=thresholds.mad,
    )
