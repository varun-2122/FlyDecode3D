"""3D velocity integration and zero-velocity updates (ZUPT)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def validate_velocity(velocity: ArrayLike) -> NDArray[np.float64]:
    """Validate and convert velocity input to a finite (N, 3) float64 array."""
    v = np.asarray(velocity, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"velocity must have shape (N, 3), got {v.shape}.")
    if v.shape[0] == 0:
        raise ValueError("velocity must not be empty.")
    if not np.all(np.isfinite(v)):
        raise ValueError("velocity must contain only finite values.")
    return v


def validate_timestamps(t: ArrayLike) -> NDArray[np.float64]:
    """Validate and convert timestamps to a finite, non-decreasing 1D array."""
    timestamps = np.asarray(t, dtype=np.float64)
    if timestamps.ndim != 1:
        raise ValueError(f"t must be a 1D array, got shape {timestamps.shape}.")
    if timestamps.shape[0] == 0:
        raise ValueError("t must not be empty.")
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("t must contain only finite values.")
    if timestamps.shape[0] > 1 and np.any(np.diff(timestamps) < 0):
        raise ValueError("t must be monotonically non-decreasing.")
    return timestamps


def validate_trajectory_inputs(
    t: ArrayLike,
    velocity: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate timestamps and 3D velocity arrays and verify equal sample count."""
    timestamps = validate_timestamps(t)
    v = validate_velocity(velocity)
    if timestamps.shape[0] != v.shape[0]:
        raise ValueError(
            f"Length mismatch: t has {timestamps.shape[0]} samples, "
            f"velocity has {v.shape[0]}."
        )
    return timestamps, v


def _validate_initial_position(p0: ArrayLike | None) -> NDArray[np.float64]:
    """Validate and convert optional initial 3D position to shape (3,)."""
    if p0 is None:
        return np.zeros(3, dtype=np.float64)
    initial = np.asarray(p0, dtype=np.float64)
    if initial.shape != (3,):
        raise ValueError(f"p0 must have shape (3,), got {initial.shape}.")
    if not np.all(np.isfinite(initial)):
        raise ValueError("p0 must contain only finite values.")
    return initial


def compute_speed(velocity: ArrayLike) -> NDArray[np.float64]:
    """Compute Euclidean speed ||v|| for each 3D velocity sample."""
    v = validate_velocity(velocity)
    return np.linalg.norm(v, axis=1)


def apply_zero_velocity_update(
    velocity: ArrayLike,
    *,
    stationary_mask: ArrayLike | None = None,
    speed_threshold: float | None = None,
) -> NDArray[np.float64]:
    """Zero out 3D velocity during stationary periods to prevent drift.

    Provide either an explicit boolean `stationary_mask` (for example from the
    segmentation stage) or a non-negative `speed_threshold`. Returns a fresh
    float64 copy without mutating the input array.
    """
    v = validate_velocity(velocity)

    if stationary_mask is not None and speed_threshold is not None:
        raise ValueError("Specify either stationary_mask or speed_threshold, not both.")

    if stationary_mask is not None:
        mask = np.asarray(stationary_mask)
        if mask.dtype != np.bool_:
            raise TypeError("stationary_mask must be a boolean array.")
        if mask.ndim != 1 or mask.shape[0] != v.shape[0]:
            raise ValueError(
                f"stationary_mask must have shape ({v.shape[0]},), got {mask.shape}."
            )
    elif speed_threshold is not None:
        if not np.isfinite(speed_threshold) or speed_threshold < 0:
            raise ValueError("speed_threshold must be a finite non-negative number.")
        speeds = np.linalg.norm(v, axis=1)
        mask = speeds < speed_threshold
    else:
        return v.copy()

    cleaned = v.copy()
    cleaned[mask] = 0.0
    return cleaned


def integrate_velocity(
    t: ArrayLike,
    velocity: ArrayLike,
    *,
    p0: ArrayLike | None = None,
    stationary_mask: ArrayLike | None = None,
    zupt_threshold: float | None = None,
) -> NDArray[np.float64]:
    """Integrate 3D velocity vectors to 3D positions using the trapezoidal rule.

    Uses real timestamp differences `dt_n = t_n - t_{n-1}`:
        p_n = p_{n-1} + 0.5 * (v_n + v_{n-1}) * dt_n

    Optionally suppresses stationary noise drift via zero-velocity updates
    before integrating, controlled by `stationary_mask` or `zupt_threshold`.
    """
    timestamps, v = validate_trajectory_inputs(t, velocity)

    initial_position = _validate_initial_position(p0)

    v_clean = apply_zero_velocity_update(
        v,
        stationary_mask=stationary_mask,
        speed_threshold=zupt_threshold,
    )

    positions = np.empty_like(v_clean, dtype=np.float64)
    positions[0] = initial_position

    if timestamps.shape[0] > 1:
        dt = np.diff(timestamps)[:, np.newaxis]
        increments = 0.5 * (v_clean[:-1] + v_clean[1:]) * dt
        positions[1:] = initial_position + np.cumsum(increments, axis=0)

    return positions
