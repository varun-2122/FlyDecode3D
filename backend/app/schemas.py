"""Pydantic schemas for FlyDecode3D REST and WebSocket APIs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SimulateRequest(BaseModel):
    """Parameters for generating a synthetic 3D fly flight session."""

    message: str = Field(default="FLY3D", min_length=1, max_length=128)
    fs: float = Field(default=100.0, gt=0.0, le=2000.0)
    cruise_speed: float = Field(default=0.8, gt=0.0, le=50.0)
    pause_duration: float = Field(default=0.4, ge=0.05, le=10.0)
    noise_std: float = Field(default=0.012, ge=0.0, le=5.0)
    drift_bias: tuple[float, float, float] | None = None
    seed: int | None = 42


class AccuracyReportOut(BaseModel):
    """Symbol-level decoder accuracy against simulator ground truth."""

    matched: int
    total: int
    accuracy: float
    exact_match: bool
    ground_truth_message: str


class SessionCreatedResponse(BaseModel):
    """Summary returned after ingesting a CSV or starting a simulation."""

    session_id: str
    source: Literal["csv", "simulator"]
    sample_count: int
    duration: float
    fs: float | None = None
    segment_count: int
    message: str
    accuracy: AccuracyReportOut | None = None


class TrajectoryPoint(BaseModel):
    """Single reconstructed 3D sample along the trajectory."""

    t: float
    position: list[float]
    velocity: list[float]
    state: Literal["flight", "pause"]
    segment_id: int | None = None
    saccade: bool


class TrajectoryResponse(BaseModel):
    """Full reconstructed 3D trajectory for a session."""

    session_id: str
    sample_count: int
    duration: float
    points: list[TrajectoryPoint]
    true_position: list[list[float]] | None = None


class SegmentOut(BaseModel):
    """Detected flight segment with extracted 3D kinematic features and symbol."""

    segment_id: int
    start_idx: int
    end_idx: int
    start_time: float
    end_time: float
    duration: float
    path_length: float
    net_displacement: float
    tortuosity: float | None
    peak_speed: float
    mean_speed: float
    azimuth: float
    elevation: float
    saccade_count: int
    symbol: str
    confidence: float


class SaccadeOut(BaseModel):
    """Detected rapid 3D heading turn."""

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


class SegmentsResponse(BaseModel):
    """Adaptive segmentation thresholds, segments, and saccades for a session."""

    session_id: str
    theta_high: float
    theta_low: float
    segments: list[SegmentOut]
    saccades: list[SaccadeOut]


class DecodedSegmentOut(BaseModel):
    """Decoded symbol assignment for one segment."""

    segment_id: int
    symbol: str
    confidence: float


class DecodedResponse(BaseModel):
    """Decoded message and per-segment symbol assignments."""

    session_id: str
    message: str
    symbols: list[str]
    segments: list[DecodedSegmentOut]
    accuracy: AccuracyReportOut | None = None


class StreamFrame(BaseModel):
    """Single live replay frame emitted over WebSocket."""

    t: float
    position: list[float]
    velocity: list[float]
    state: Literal["flight", "pause"]
    segment_id: int | None = None
    saccade: bool
    symbol: str | None = None
