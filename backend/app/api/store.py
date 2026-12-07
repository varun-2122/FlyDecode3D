"""CSV ingestion, pipeline execution, and in-memory session storage."""

from __future__ import annotations

import csv
import io
import math
import threading
import uuid
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from app.core.features import SegmentFeatures, extract_segment_features
from app.core.integrate import integrate_velocity, validate_trajectory_inputs
from app.core.saccade import Saccade, detect_saccades
from app.core.segment import SegmentationResult, segment_movement
from app.decoders.base import AccuracyReport, DecodedResult, Decoder, evaluate_accuracy
from app.simulator.fly import simulate_fly


@dataclass(frozen=True, slots=True)
class SessionRecord:
    """Processed trajectory session retained in memory for REST and WS access."""

    session_id: str
    source: Literal["csv", "simulator"]
    t: NDArray[np.float64]
    velocity: NDArray[np.float64]
    position: NDArray[np.float64]
    segmentation: SegmentationResult
    saccades: list[Saccade]
    saccade_mask: NDArray[np.bool_]
    features: list[SegmentFeatures]
    decoded: DecodedResult
    fs: float | None = None
    true_position: NDArray[np.float64] | None = None
    ground_truth_message: str | None = None
    accuracy: AccuracyReport | None = None


def parse_velocity_csv(raw_bytes: bytes, *, fs: float | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64], float | None]:
    """Parse CSV bytes (`t,vx,vy,vz` or `vx,vy,vz` with `fs`) into validated arrays."""
    if not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV file must be UTF-8 encoded.") from exc

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV file is missing a header row.")

    fieldnames = [name.strip() if name is not None else "" for name in reader.fieldnames]
    reader.fieldnames = fieldnames

    required = {"vx", "vy", "vz"}
    missing = sorted(required - set(fieldnames))
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}.")

    has_t_col = "t" in fieldnames
    t_vals: list[float] = []
    vel_rows: list[tuple[float, float, float]] = []

    for row_idx, row in enumerate(reader, start=2):
        if all(not (val or "").strip() for val in row.values()):
            continue

        try:
            vx = float((row["vx"] or "").strip())
            vy = float((row["vy"] or "").strip())
            vz = float((row["vz"] or "").strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid velocity value at CSV row {row_idx}.") from exc

        vel_rows.append((vx, vy, vz))

        if has_t_col:
            raw_t = (row.get("t") or "").strip()
            if raw_t:
                try:
                    t_vals.append(float(raw_t))
                except ValueError as exc:
                    raise ValueError(f"Invalid timestamp at CSV row {row_idx}.") from exc

    if not vel_rows:
        raise ValueError("CSV contains no data rows.")

    velocity = np.asarray(vel_rows, dtype=np.float64)

    if has_t_col and len(t_vals) == len(vel_rows):
        t = np.asarray(t_vals, dtype=np.float64)
        inferred_fs = fs
        if inferred_fs is None and t.shape[0] > 1:
            dt_med = float(np.median(np.diff(t)))
            if dt_med > 0.0:
                inferred_fs = 1.0 / dt_med
    elif has_t_col and len(t_vals) > 0:
        raise ValueError("Column 't' has missing timestamps on some rows.")
    else:
        if fs is None or not np.isfinite(fs) or fs <= 0.0:
            raise ValueError("Column 't' is missing; provide a positive sampling rate 'fs'.")
        t = np.arange(velocity.shape[0], dtype=np.float64) / float(fs)
        inferred_fs = float(fs)

    t, velocity = validate_trajectory_inputs(t, velocity)
    return t, velocity, inferred_fs


def run_pipeline(
    *,
    session_id: str,
    source: Literal["csv", "simulator"],
    t: NDArray[np.float64],
    velocity: NDArray[np.float64],
    decoder: Decoder,
    fs: float | None = None,
    true_position: NDArray[np.float64] | None = None,
    ground_truth_symbols: list[str] | None = None,
    ground_truth_message: str | None = None,
) -> SessionRecord:
    """Run core trajectory reconstruction + saccade + feature + decoding pipeline."""
    seg_res = segment_movement(t, velocity)
    pos = integrate_velocity(t, velocity, stationary_mask=seg_res.stationary_mask)
    sac_res = detect_saccades(t, velocity, active_mask=seg_res.active_mask)
    features = extract_segment_features(
        t,
        velocity,
        seg_res.segments,
        positions=pos,
        saccades=sac_res.saccades,
    )
    decoded = decoder.decode(features)

    accuracy = None
    if ground_truth_symbols is not None:
        accuracy = evaluate_accuracy(decoded.symbols, ground_truth_symbols)

    return SessionRecord(
        session_id=session_id,
        source=source,
        t=t,
        velocity=velocity,
        position=pos,
        segmentation=seg_res,
        saccades=sac_res.saccades,
        saccade_mask=sac_res.saccade_mask,
        features=features,
        decoded=decoded,
        fs=fs,
        true_position=true_position,
        ground_truth_message=ground_truth_message,
        accuracy=accuracy,
    )


class SessionStore:
    """Thread-safe bounded in-memory session store."""

    def __init__(self, max_sessions: int = 100) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1.")
        self._max_sessions = max_sessions
        self._sessions: dict[str, SessionRecord] = {}
        self._lock = threading.Lock()

    def save(self, record: SessionRecord) -> SessionRecord:
        with self._lock:
            if record.session_id not in self._sessions and len(self._sessions) >= self._max_sessions:
                oldest_id = next(iter(self._sessions))
                del self._sessions[oldest_id]
            self._sessions[record.session_id] = record
        return record

    def get(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            return self._sessions.get(session_id)

    def create_from_csv(
        self,
        raw_bytes: bytes,
        *,
        decoder: Decoder,
        fs: float | None = None,
    ) -> SessionRecord:
        t, velocity, inferred_fs = parse_velocity_csv(raw_bytes, fs=fs)
        session_id = uuid.uuid4().hex[:12]
        record = run_pipeline(
            session_id=session_id,
            source="csv",
            t=t,
            velocity=velocity,
            decoder=decoder,
            fs=inferred_fs,
        )
        return self.save(record)

    def create_from_simulation(
        self,
        *,
        decoder: Decoder,
        message: str = "FLY3D",
        fs: float = 100.0,
        cruise_speed: float = 0.8,
        pause_duration: float = 0.4,
        noise_std: float = 0.012,
        drift_bias: tuple[float, float, float] | None = None,
        seed: int | None = 42,
    ) -> SessionRecord:
        sim = simulate_fly(
            message=message,
            fs=fs,
            cruise_speed=cruise_speed,
            pause_duration=pause_duration,
            noise_std=noise_std,
            drift_bias=drift_bias,
            seed=seed,
        )
        session_id = uuid.uuid4().hex[:12]
        record = run_pipeline(
            session_id=session_id,
            source="simulator",
            t=sim.t,
            velocity=sim.velocity,
            decoder=decoder,
            fs=sim.fs,
            true_position=sim.true_position,
            ground_truth_symbols=sim.true_symbols,
            ground_truth_message=sim.message,
        )
        return self.save(record)


def safe_float(value: float) -> float | None:
    """Convert non-finite floats (e.g. inf tortuosity) to None for strict JSON."""
    return float(value) if math.isfinite(value) else None
