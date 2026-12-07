"""REST endpoints for session ingestion, trajectory retrieval, and decoding."""

from __future__ import annotations

from fastapi import APIRouter, Body, File, Form, HTTPException, Query, Request, UploadFile, status

from app.api.store import SessionRecord, SessionStore, safe_float
from app.decoders.base import Decoder
from app.schemas import (
    AccuracyReportOut,
    DecodedResponse,
    DecodedSegmentOut,
    SaccadeOut,
    SegmentOut,
    SegmentsResponse,
    SessionCreatedResponse,
    SimulateRequest,
    TrajectoryPoint,
    TrajectoryResponse,
)

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


def _get_store(request: Request) -> SessionStore:
    return request.app.state.store


def _get_decoder(request: Request) -> Decoder:
    return request.app.state.decoder


def _get_session_or_404(store: SessionStore, session_id: str) -> SessionRecord:
    record = store.get(session_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return record


def _build_accuracy_out(record: SessionRecord) -> AccuracyReportOut | None:
    if record.accuracy is None or record.ground_truth_message is None:
        return None
    return AccuracyReportOut(
        matched=record.accuracy.matched,
        total=record.accuracy.total,
        accuracy=record.accuracy.accuracy,
        exact_match=record.accuracy.exact_match,
        ground_truth_message=record.ground_truth_message,
    )


def _to_created_response(record: SessionRecord) -> SessionCreatedResponse:
    duration = float(record.t[-1] - record.t[0]) if record.t.shape[0] > 1 else 0.0
    return SessionCreatedResponse(
        session_id=record.session_id,
        source=record.source,
        sample_count=int(record.t.shape[0]),
        duration=duration,
        fs=record.fs,
        segment_count=len(record.features),
        message=record.decoded.message,
        accuracy=_build_accuracy_out(record),
    )


@router.post("", response_model=SessionCreatedResponse, status_code=status.HTTP_201_CREATED)
async def create_session_from_csv(
    request: Request,
    file: UploadFile = File(...),
    fs: float | None = Form(default=None),
    fs_query: float | None = Query(default=None, alias="fs"),
) -> SessionCreatedResponse:
    """Upload a velocity CSV (`t,vx,vy,vz` or `vx,vy,vz` with `fs`) and process it."""
    effective_fs = fs if fs is not None else fs_query
    raw_bytes = await file.read()
    store = _get_store(request)
    decoder = _get_decoder(request)

    try:
        record = store.create_from_csv(raw_bytes, decoder=decoder, fs=effective_fs)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return _to_created_response(record)


@router.post("/simulate", response_model=SessionCreatedResponse, status_code=status.HTTP_201_CREATED)
async def create_simulated_session(
    request: Request,
    payload: SimulateRequest = Body(default_factory=SimulateRequest),
) -> SessionCreatedResponse:
    """Generate a synthetic 3D fly session from an optional message and parameters."""
    store = _get_store(request)
    decoder = _get_decoder(request)

    try:
        record = store.create_from_simulation(
            decoder=decoder,
            message=payload.message,
            fs=payload.fs,
            cruise_speed=payload.cruise_speed,
            pause_duration=payload.pause_duration,
            noise_std=payload.noise_std,
            drift_bias=payload.drift_bias,
            seed=payload.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return _to_created_response(record)


@router.get("/{session_id}/trajectory", response_model=TrajectoryResponse)
async def get_trajectory(request: Request, session_id: str) -> TrajectoryResponse:
    """Return the full reconstructed 3D trajectory for a session."""
    record = _get_session_or_404(_get_store(request), session_id)
    seg_ids = record.segmentation.segment_ids

    points = [
        TrajectoryPoint(
            t=float(record.t[i]),
            position=[float(x) for x in record.position[i]],
            velocity=[float(v) for v in record.velocity[i]],
            state="flight" if int(seg_ids[i]) >= 0 else "pause",
            segment_id=int(seg_ids[i]) if int(seg_ids[i]) >= 0 else None,
            saccade=bool(record.saccade_mask[i]),
        )
        for i in range(record.t.shape[0])
    ]

    true_pos = (
        [[float(x) for x in row] for row in record.true_position]
        if record.true_position is not None
        else None
    )
    duration = float(record.t[-1] - record.t[0]) if record.t.shape[0] > 1 else 0.0

    return TrajectoryResponse(
        session_id=record.session_id,
        sample_count=int(record.t.shape[0]),
        duration=duration,
        points=points,
        true_position=true_pos,
    )


@router.get("/{session_id}/segments", response_model=SegmentsResponse)
async def get_segments(request: Request, session_id: str) -> SegmentsResponse:
    """Return detected flight segments with features, decoded symbols, and saccades."""
    record = _get_session_or_404(_get_store(request), session_id)

    segments_out = [
        SegmentOut(
            segment_id=feat.segment_id,
            start_idx=feat.start_idx,
            end_idx=feat.end_idx,
            start_time=feat.start_time,
            end_time=feat.end_time,
            duration=feat.duration,
            path_length=feat.path_length,
            net_displacement=feat.net_displacement,
            tortuosity=safe_float(feat.tortuosity),
            peak_speed=feat.peak_speed,
            mean_speed=feat.mean_speed,
            azimuth=feat.azimuth,
            elevation=feat.elevation,
            saccade_count=feat.saccade_count,
            symbol=dec.symbol,
            confidence=dec.confidence,
        )
        for feat, dec in zip(record.features, record.decoded.segments, strict=True)
    ]

    saccades_out = [
        SaccadeOut(
            saccade_id=sac.saccade_id,
            peak_idx=sac.peak_idx,
            start_idx=sac.start_idx,
            end_idx=sac.end_idx,
            peak_time=sac.peak_time,
            start_time=sac.start_time,
            end_time=sac.end_time,
            duration=sac.duration,
            peak_rate=sac.peak_rate,
            turn_angle=sac.turn_angle,
        )
        for sac in record.saccades
    ]

    return SegmentsResponse(
        session_id=record.session_id,
        theta_high=record.segmentation.theta_high,
        theta_low=record.segmentation.theta_low,
        segments=segments_out,
        saccades=saccades_out,
    )


@router.get("/{session_id}/decoded", response_model=DecodedResponse)
async def get_decoded(request: Request, session_id: str) -> DecodedResponse:
    """Return the decoded message and per-segment symbol assignments."""
    record = _get_session_or_404(_get_store(request), session_id)
    return DecodedResponse(
        session_id=record.session_id,
        message=record.decoded.message,
        symbols=record.decoded.symbols,
        segments=[
            DecodedSegmentOut(
                segment_id=seg.segment_id,
                symbol=seg.symbol,
                confidence=seg.confidence,
            )
            for seg in record.decoded.segments
        ],
        accuracy=_build_accuracy_out(record),
    )
