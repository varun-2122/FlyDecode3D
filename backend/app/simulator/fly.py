"""Synthetic 3D fly velocity trajectory generator with known ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from app.core.integrate import integrate_velocity
from app.core.segment import Segment

_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,-_:;!?/+*"

AZIMUTH_SECTORS: dict[str, float] = {
    "E": 0.0,
    "N": np.pi / 2.0,
    "W": np.pi,
    "S": -np.pi / 2.0,
}

ELEVATION_BANDS: dict[str, float] = {
    "down": float(np.deg2rad(-35.0)),
    "level": 0.0,
    "up": float(np.deg2rad(35.0)),
}

DURATION_BUCKETS: dict[str, float] = {
    "short": 0.30,
    "long": 0.70,
}


@dataclass(frozen=True, slots=True)
class SymbolSpec:
    """Kinematic specification for encoding one symbol into a 3D flight bout."""

    symbol: str
    azimuth_label: str
    elevation_label: str
    duration_label: str
    has_saccade: bool
    azimuth: float
    elevation: float
    duration: float


@dataclass(frozen=True, slots=True)
class SimulatedFlight:
    """Simulated 3D fly recording along with ground-truth signals and labels."""

    t: NDArray[np.float64]
    velocity: NDArray[np.float64]
    true_velocity: NDArray[np.float64]
    true_position: NDArray[np.float64]
    true_segments: list[Segment]
    true_saccade_indices: list[int]
    true_symbols: list[str]
    message: str
    fs: float


def _build_codebook() -> dict[str, SymbolSpec]:
    """Build deterministic bijection from 48 supported symbols to 3D bout specs."""
    combos: list[tuple[str, str, str, bool]] = [
        (az, el, dur, sac)
        for dur in ("short", "long")
        for sac in (False, True)
        for el in ("level", "up", "down")
        for az in ("E", "N", "W", "S")
    ]
    assert len(combos) == len(_ALPHABET)

    codebook: dict[str, SymbolSpec] = {}
    for sym, (az, el, dur, sac) in zip(_ALPHABET, combos, strict=True):
        codebook[sym] = SymbolSpec(
            symbol=sym,
            azimuth_label=az,
            elevation_label=el,
            duration_label=dur,
            has_saccade=sac,
            azimuth=AZIMUTH_SECTORS[az],
            elevation=ELEVATION_BANDS[el],
            duration=DURATION_BUCKETS[dur],
        )
    return codebook


CODEBOOK: dict[str, SymbolSpec] = _build_codebook()


def _bout_speed_envelope(u: NDArray[np.float64], cruise_speed: float) -> NDArray[np.float64]:
    """Symmetric Tukey-style speed profile rising smoothly from 0 and returning to 0."""
    taper = 0.15
    speed = np.full_like(u, cruise_speed, dtype=np.float64)

    rise = u < taper
    fall = u > (1.0 - taper)
    speed[rise] = 0.5 * cruise_speed * (1.0 - np.cos(np.pi * u[rise] / taper))
    speed[fall] = 0.5 * cruise_speed * (1.0 - np.cos(np.pi * (1.0 - u[fall]) / taper))
    return speed


def _bout_velocity_profile(
    n_samples: int,
    spec: SymbolSpec,
    cruise_speed: float,
    saccade_half_angle_deg: float = 35.0,
) -> tuple[NDArray[np.float64], int | None]:
    """Generate noiseless 3D velocity samples for one flight bout.

    When `spec.has_saccade` is True, executes a symmetric +/-delta rapid turn
    centered at the midpoint so net displacement preserves the target
    `(azimuth, elevation)` while producing a distinct saccade peak.
    """
    u = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    speeds = _bout_speed_envelope(u, cruise_speed)

    az = spec.azimuth
    el = spec.elevation
    forward = np.array(
        [
            np.cos(el) * np.cos(az),
            np.cos(el) * np.sin(az),
            np.sin(el),
        ],
        dtype=np.float64,
    )
    lateral = np.array([-np.sin(az), np.cos(az), 0.0], dtype=np.float64)

    if not spec.has_saccade:
        headings = np.tile(forward, (n_samples, 1))
        return speeds[:, np.newaxis] * headings, None

    delta = float(np.deg2rad(saccade_half_angle_deg))
    sweep_width = 0.14
    sweep_start = 0.5 - 0.5 * sweep_width
    sweep_end = 0.5 + 0.5 * sweep_width

    alpha = np.full_like(u, delta)
    mid = (u >= sweep_start) & (u <= sweep_end)
    alpha[mid] = delta * np.cos(np.pi * (u[mid] - sweep_start) / sweep_width)
    alpha[u > sweep_end] = -delta

    headings = (
        np.cos(alpha)[:, np.newaxis] * forward[np.newaxis, :]
        + np.sin(alpha)[:, np.newaxis] * lateral[np.newaxis, :]
    )
    return speeds[:, np.newaxis] * headings, n_samples // 2


def simulate_fly(
    message: str = "FLY3D",
    *,
    fs: float = 100.0,
    cruise_speed: float = 0.8,
    pause_duration: float = 0.4,
    noise_std: float = 0.012,
    drift_bias: ArrayLike | None = None,
    seed: int | None = 42,
) -> SimulatedFlight:
    """Generate a synthetic 3D fly trajectory encoding `message` with ground truth."""
    normalized = message.upper()
    if not normalized:
        raise ValueError("message must not be empty.")

    unsupported = sorted({ch for ch in normalized if ch not in CODEBOOK})
    if unsupported:
        raise ValueError(
            f"Unsupported symbol(s) in message: {unsupported!r}. "
            f"Supported alphabet: {_ALPHABET!r}"
        )

    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be a finite positive sampling rate (Hz).")
    if not np.isfinite(cruise_speed) or cruise_speed <= 0.0:
        raise ValueError("cruise_speed must be a finite positive number.")
    if not np.isfinite(pause_duration) or pause_duration < 0.05:
        raise ValueError("pause_duration must be at least 0.05s.")
    if not np.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError("noise_std must be a finite non-negative number.")

    if drift_bias is None:
        bias = np.zeros(3, dtype=np.float64)
    else:
        bias = np.asarray(drift_bias, dtype=np.float64)
        if bias.shape != (3,) or not np.all(np.isfinite(bias)):
            raise ValueError("drift_bias must be a finite 3-element vector.")

    pause_samples = max(int(round(pause_duration * fs)), 1)
    chunks: list[NDArray[np.float64]] = [np.zeros((pause_samples, 3), dtype=np.float64)]
    segments_idx: list[tuple[int, int, str]] = []
    saccade_indices: list[int] = []

    cursor = pause_samples
    for ch in normalized:
        spec = CODEBOOK[ch]
        bout_samples = max(int(round(spec.duration * fs)), 5)
        bout_vel, local_sac = _bout_velocity_profile(bout_samples, spec, float(cruise_speed))
        chunks.append(bout_vel)
        segments_idx.append((cursor, cursor + bout_samples, ch))
        if local_sac is not None:
            saccade_indices.append(cursor + local_sac)
        cursor += bout_samples

        chunks.append(np.zeros((pause_samples, 3), dtype=np.float64))
        cursor += pause_samples

    true_velocity = np.vstack(chunks)
    n_total = true_velocity.shape[0]
    t = np.arange(n_total, dtype=np.float64) / float(fs)
    true_position = integrate_velocity(t, true_velocity)

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, float(noise_std), size=(n_total, 3)) if noise_std > 0.0 else 0.0
    observed_velocity = true_velocity + noise + bias[np.newaxis, :]

    true_segments = [
        Segment(
            segment_id=seg_id,
            start_idx=start_idx,
            end_idx=end_idx,
            start_time=float(t[start_idx]),
            end_time=float(t[end_idx - 1]),
            duration=float(t[end_idx - 1] - t[start_idx]),
        )
        for seg_id, (start_idx, end_idx, _) in enumerate(segments_idx)
    ]

    return SimulatedFlight(
        t=t,
        velocity=observed_velocity,
        true_velocity=true_velocity,
        true_position=true_position,
        true_segments=true_segments,
        true_saccade_indices=saccade_indices,
        true_symbols=list(normalized),
        message=normalized,
        fs=float(fs),
    )
