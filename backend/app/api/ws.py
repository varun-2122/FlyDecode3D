"""WebSocket gateway streaming live reconstructed trajectory frames."""

from __future__ import annotations

import asyncio
import math

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from app.api.store import SessionStore
from app.schemas import StreamFrame

router = APIRouter(tags=["stream"])


@router.websocket("/ws/stream/{session_id}")
async def stream_trajectory(
    websocket: WebSocket,
    session_id: str,
    speed: float = Query(default=1.0),
) -> None:
    """Replay reconstructed 3D frames over WebSocket at `speed`x real time."""
    store: SessionStore = websocket.app.state.store
    record = store.get(session_id)

    if record is None or not math.isfinite(speed) or speed <= 0.0 or speed > 1000.0:
        await websocket.close(code=1008)
        return

    await websocket.accept()

    closing_symbols = {
        feat.end_idx - 1: dec.symbol
        for feat, dec in zip(record.features, record.decoded.segments, strict=True)
    }
    seg_ids = record.segmentation.segment_ids
    loop = asyncio.get_running_loop()
    start_wall = loop.time()
    t0 = float(record.t[0])

    try:
        for i in range(record.t.shape[0]):
            if i > 0:
                target_wall = start_wall + (float(record.t[i]) - t0) / speed
                delay = target_wall - loop.time()
                if delay > 0.0:
                    await asyncio.sleep(delay)

            seg_id_raw = int(seg_ids[i])
            is_flight = seg_id_raw >= 0
            frame = StreamFrame(
                t=float(record.t[i]),
                position=[float(x) for x in record.position[i]],
                velocity=[float(v) for v in record.velocity[i]],
                state="flight" if is_flight else "pause",
                segment_id=seg_id_raw if is_flight else None,
                saccade=bool(record.saccade_mask[i]),
                symbol=closing_symbols.get(i),
            )
            await websocket.send_json(frame.model_dump())

        await websocket.close(code=1000)
    except WebSocketDisconnect:
        return
