"""3D saccade (rapid body-turn) detection from velocity heading changes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from app.core.integrate import validate_trajectory_inputs, validate_velocity


@dataclass(frozen=True, slots=True)
class Saccade:
    """Detected rapid 3D heading change event."""

    saccade_id: int
    peak_idx: int
    start_idx: int
    end_idx: int
    peak_time: float
    start_time: float
    end_time: float
    duration: float
    peak_rate: float
    turn_angle: float


@dataclass(frozen=True, slots=True)
class SaccadeResult:
    """Full output of 3D saccade detection over a velocity sequence."""

    saccades: list[Saccade]
    saccade_mask: NDArray[np.bool_]
    turn_rate: NDArray[np.float64]
    heading: NDArray[np.float64]
    valid_mask: NDArray[np.bool_]


def _validate_active_mask(
    active_mask: ArrayLike | None,
    n_samples: int,
) -> NDArray[np.bool_] | None:
    """Validate optional boolean active mask matching velocity length."""
    if active_mask is None:
        return None
    mask = np.asarray(active_mask)
    if mask.dtype != np.bool_:
        raise TypeError("active_mask must be a boolean array.")
    if mask.ndim != 1 or mask.shape[0] != n_samples:
        raise ValueError(
            f"active_mask must have shape ({n_samples},), got {mask.shape}."
        )
    return mask


def _validate_smooth_window(smooth_window: int) -> int:
    """Validate positive odd integer smoothing window."""
    if isinstance(smooth_window, bool) or not isinstance(smooth_window, (int, np.integer)):
        raise TypeError("smooth_window must be an integer.")
    if smooth_window < 1 or int(smooth_window) % 2 == 0:
        raise ValueError("smooth_window must be a positive odd integer.")
    return int(smooth_window)


def _angle_between_unit_vectors(
    u1: NDArray[np.float64],
    u2: NDArray[np.float64],
) -> float:
    """Compute numerically stable 3D angle in [0, pi] between two unit vectors."""
    cross_norm = float(np.linalg.norm(np.cross(u1, u2)))
    dot_val = float(np.dot(u1, u2))
    return float(np.arctan2(cross_norm, dot_val))


def compute_heading_vectors(
    velocity: ArrayLike,
    *,
    active_mask: ArrayLike | None = None,
    min_speed: float | None = None,
    smooth_window: int = 5,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Compute unit 3D velocity heading vectors with stationary gating.

    Samples that are inactive or slower than `min_speed` yield `[0, 0, 0]`
    headings and `valid_mask=False` so stationary noise does not produce fake turns.
    When `min_speed` is None, uses `max(1e-3, 0.15 * median_active_speed)` so
    low-SNR takeoff/landing ramp edges are gated out automatically.
    """
    v = validate_velocity(velocity)
    if min_speed is not None and (not np.isfinite(min_speed) or min_speed < 0):
        raise ValueError("min_speed must be a finite non-negative number.")
    window = _validate_smooth_window(smooth_window)
    mask = _validate_active_mask(active_mask, v.shape[0])

    v_work = v.copy()
    if mask is not None:
        # Zero inactive samples before smoothing so pause drift doesn't bleed into bouts.
        v_work[~mask] = 0.0

    if window > 1:
        v_work = uniform_filter1d(v_work, size=window, axis=0, mode="nearest")

    speeds = np.linalg.norm(v_work, axis=1)
    if min_speed is None:
        ref = speeds[mask] if mask is not None else speeds[speeds > 1e-6]
        eff_min_speed = max(1e-3, 0.15 * float(np.median(ref))) if ref.size > 0 else 1e-3
    else:
        eff_min_speed = float(min_speed)

    valid = speeds >= eff_min_speed
    if mask is not None:
        valid &= mask

    heading = np.zeros_like(v_work, dtype=np.float64)
    heading[valid] = v_work[valid] / speeds[valid, np.newaxis]
    return heading, valid


def compute_heading_change_rate(
    t: ArrayLike,
    velocity: ArrayLike,
    *,
    active_mask: ArrayLike | None = None,
    min_speed: float | None = None,
    smooth_window: int = 5,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Compute 3D angular heading change rate (rad/s) from consecutive samples."""
    timestamps, v = validate_trajectory_inputs(t, velocity)
    heading, valid = compute_heading_vectors(
        v,
        active_mask=active_mask,
        min_speed=min_speed,
        smooth_window=smooth_window,
    )

    n_samples = timestamps.shape[0]
    turn_rate = np.zeros(n_samples, dtype=np.float64)

    if n_samples > 1:
        dt = np.diff(timestamps)
        pair_valid = valid[:-1] & valid[1:] & (dt > 0.0)
        if np.any(pair_valid):
            u1 = heading[:-1][pair_valid]
            u2 = heading[1:][pair_valid]
            cross_norms = np.linalg.norm(np.cross(u1, u2), axis=1)
            dots = np.sum(u1 * u2, axis=1)
            angles = np.arctan2(cross_norms, dots)
            turn_rate[1:][pair_valid] = angles / dt[pair_valid]

    return turn_rate, heading, valid


def _filter_peaks_by_separation(
    peaks: NDArray[np.intp],
    turn_rate: NDArray[np.float64],
    timestamps: NDArray[np.float64],
    min_separation: float,
) -> list[int]:
    """Keep strongest peaks first while enforcing minimum time separation."""
    if peaks.size == 0:
        return []
    if min_separation <= 0.0:
        return sorted(peaks.tolist())

    ranked = sorted(peaks.tolist(), key=lambda idx: float(turn_rate[idx]), reverse=True)
    kept: list[int] = []
    for idx in ranked:
        t_idx = float(timestamps[idx])
        if all(abs(t_idx - float(timestamps[k])) >= min_separation for k in kept):
            kept.append(idx)
    kept.sort()
    return kept


def detect_saccades(
    t: ArrayLike,
    velocity: ArrayLike,
    *,
    active_mask: ArrayLike | None = None,
    threshold: float = 3.0,
    min_speed: float | None = None,
    smooth_window: int = 5,
    min_separation: float = 0.05,
    min_turn_angle: float = 0.15,
) -> SaccadeResult:
    """Detect rapid 3D body-turn saccades above angular rate `threshold` (rad/s).

    Defaults to `min_turn_angle=0.15` rad (~8.6 deg) so brief sensor-noise
    wobbles with high instantaneous derivative are not flagged as body turns.
    """
    timestamps, v = validate_trajectory_inputs(t, velocity)

    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be a finite positive number.")
    for name, val in (("min_separation", min_separation), ("min_turn_angle", min_turn_angle)):
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be a finite non-negative number.")

    turn_rate, heading, valid = compute_heading_change_rate(
        timestamps,
        v,
        active_mask=active_mask,
        min_speed=min_speed,
        smooth_window=smooth_window,
    )

    n_samples = timestamps.shape[0]
    raw_peaks, _ = find_peaks(turn_rate, height=float(threshold))
    peak_indices = _filter_peaks_by_separation(
        raw_peaks,
        turn_rate,
        timestamps,
        float(min_separation),
    )

    saccade_mask = np.zeros(n_samples, dtype=bool)
    saccades: list[Saccade] = []
    prev_end = 0

    for peak_idx in peak_indices:
        if peak_idx < prev_end:
            continue

        start_idx = peak_idx
        while start_idx > prev_end and turn_rate[start_idx - 1] >= threshold:
            start_idx -= 1

        end_idx = peak_idx + 1
        while end_idx < n_samples and turn_rate[end_idx] >= threshold:
            end_idx += 1

        before_idx = start_idx - 1 if start_idx > 0 and valid[start_idx - 1] else start_idx
        after_idx = end_idx - 1
        if valid[before_idx] and valid[after_idx]:
            turn_angle = _angle_between_unit_vectors(heading[before_idx], heading[after_idx])
        else:
            turn_angle = 0.0

        if turn_angle < min_turn_angle:
            continue

        saccade_mask[start_idx:end_idx] = True
        prev_end = end_idx

        start_time = float(timestamps[start_idx])
        end_time = float(timestamps[end_idx - 1])
        saccades.append(
            Saccade(
                saccade_id=len(saccades),
                peak_idx=peak_idx,
                start_idx=start_idx,
                end_idx=end_idx,
                peak_time=float(timestamps[peak_idx]),
                start_time=start_time,
                end_time=end_time,
                duration=end_time - start_time,
                peak_rate=float(turn_rate[peak_idx]),
                turn_angle=turn_angle,
            )
        )

    return SaccadeResult(
        saccades=saccades,
        saccade_mask=saccade_mask,
        turn_rate=turn_rate,
        heading=heading,
        valid_mask=valid,
    )
