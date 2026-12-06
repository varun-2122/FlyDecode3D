"""Per-segment 3D trajectory feature extraction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from app.core.integrate import (
    compute_speed,
    integrate_velocity,
    validate_trajectory_inputs,
)
from app.core.saccade import Saccade
from app.core.segment import Segment

_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class SegmentFeatures:
    """Geometric and kinematic summary features for a single flight segment."""

    segment_id: int
    start_idx: int
    end_idx: int
    start_time: float
    end_time: float
    duration: float
    path_length: float
    net_displacement: float
    tortuosity: float
    peak_speed: float
    mean_speed: float
    azimuth: float
    elevation: float
    saccade_count: int = 0

    def to_dict(self) -> dict[str, float | int]:
        """Return a JSON-ready dictionary representation of all features."""
        return asdict(self)


def _validate_positions(positions: ArrayLike, n_samples: int) -> NDArray[np.float64]:
    """Validate 3D positions array matches (N, 3) and contains only finite values."""
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape != (n_samples, 3):
        raise ValueError(
            f"positions must have shape ({n_samples}, 3), got {pos.shape}."
        )
    if not np.all(np.isfinite(pos)):
        raise ValueError("positions must contain only finite values.")
    return pos


def _validate_segment_bounds(segment: Segment, n_samples: int) -> None:
    """Ensure segment slice [start_idx, end_idx) lies within [0, n_samples]."""
    if segment.start_idx < 0 or segment.end_idx > n_samples:
        raise ValueError(
            f"Segment {segment.segment_id} slice [{segment.start_idx}, {segment.end_idx}) "
            f"is out of bounds for {n_samples} samples."
        )
    if segment.start_idx >= segment.end_idx:
        raise ValueError(
            f"Segment {segment.segment_id} has empty slice "
            f"[{segment.start_idx}, {segment.end_idx})."
        )


def _compute_direction_angles(
    displacement: NDArray[np.float64],
    mean_velocity: NDArray[np.float64],
) -> tuple[float, float]:
    """Compute (azimuth, elevation) in radians from displacement or mean velocity."""
    vec = displacement if np.linalg.norm(displacement) > _EPS else mean_velocity
    if np.linalg.norm(vec) <= _EPS:
        return 0.0, 0.0

    dx, dy, dz = float(vec[0]), float(vec[1]), float(vec[2])
    horiz = float(np.hypot(dx, dy))
    azimuth = float(np.arctan2(dy, dx))
    elevation = float(np.arctan2(dz, horiz))
    return azimuth, elevation


def _compute_features_for_slice(
    timestamps: NDArray[np.float64],
    v: NDArray[np.float64],
    pos: NDArray[np.float64],
    speeds: NDArray[np.float64],
    segment: Segment,
    saccades: Sequence[Saccade] | None,
) -> SegmentFeatures:
    """Compute geometric and kinematic features for a validated segment slice."""
    _validate_segment_bounds(segment, timestamps.shape[0])

    s_idx = segment.start_idx
    e_idx = segment.end_idx

    seg_t = timestamps[s_idx:e_idx]
    seg_v = v[s_idx:e_idx]
    seg_p = pos[s_idx:e_idx]
    seg_speed = speeds[s_idx:e_idx]

    start_time = float(seg_t[0])
    end_time = float(seg_t[-1])
    duration = end_time - start_time

    if seg_p.shape[0] > 1:
        step_displacements = np.diff(seg_p, axis=0)
        path_length = float(np.sum(np.linalg.norm(step_displacements, axis=1)))
    else:
        path_length = 0.0

    displacement_vec = seg_p[-1] - seg_p[0]
    net_displacement = float(np.linalg.norm(displacement_vec))

    if path_length <= _EPS:
        tortuosity = 1.0
    elif net_displacement <= _EPS:
        tortuosity = float("inf")
    else:
        tortuosity = max(path_length / net_displacement, 1.0)

    peak_speed = float(np.max(seg_speed))
    if duration > 0.0 and seg_speed.shape[0] > 1:
        dt = np.diff(seg_t)
        # Trapezoidal time average handles non-uniform timestamps cleanly across NumPy versions.
        mean_speed = float(0.5 * np.sum((seg_speed[:-1] + seg_speed[1:]) * dt) / duration)
    else:
        mean_speed = float(np.mean(seg_speed))

    mean_velocity = np.mean(seg_v, axis=0)
    azimuth, elevation = _compute_direction_angles(displacement_vec, mean_velocity)

    saccade_count = 0
    if saccades is not None:
        saccade_count = sum(1 for sac in saccades if s_idx <= sac.peak_idx < e_idx)

    return SegmentFeatures(
        segment_id=segment.segment_id,
        start_idx=s_idx,
        end_idx=e_idx,
        start_time=start_time,
        end_time=end_time,
        duration=duration,
        path_length=path_length,
        net_displacement=net_displacement,
        tortuosity=tortuosity,
        peak_speed=peak_speed,
        mean_speed=mean_speed,
        azimuth=azimuth,
        elevation=elevation,
        saccade_count=saccade_count,
    )


def extract_single_segment_features(
    t: ArrayLike,
    velocity: ArrayLike,
    segment: Segment,
    *,
    positions: ArrayLike | None = None,
    saccades: Sequence[Saccade] | None = None,
) -> SegmentFeatures:
    """Extract features for a single flight segment."""
    results = extract_segment_features(
        t,
        velocity,
        [segment],
        positions=positions,
        saccades=saccades,
    )
    return results[0]


def extract_segment_features(
    t: ArrayLike,
    velocity: ArrayLike,
    segments: Sequence[Segment],
    *,
    positions: ArrayLike | None = None,
    saccades: Sequence[Saccade] | None = None,
) -> list[SegmentFeatures]:
    """Extract 3D geometric and kinematic features for each detected segment.

    If `positions` is omitted, velocity is integrated via `integrate_velocity`.
    Passing ZUPT-integrated positions from the pipeline is recommended so
    per-segment path metrics reflect drift-controlled trajectories.
    """
    timestamps, v = validate_trajectory_inputs(t, velocity)
    n_samples = timestamps.shape[0]

    if positions is None:
        pos = integrate_velocity(timestamps, v)
    else:
        pos = _validate_positions(positions, n_samples)

    if not segments:
        return []

    speeds = compute_speed(v)
    return [
        _compute_features_for_slice(timestamps, v, pos, speeds, seg, saccades)
        for seg in segments
    ]
