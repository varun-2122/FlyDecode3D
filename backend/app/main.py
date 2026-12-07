"""FastAPI application entrypoint for FlyDecode3D."""

from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as sessions_router
from app.api.store import SessionStore
from app.api.ws import router as stream_router
from app.decoders.base import Decoder
from app.decoders.rule import RuleDecoder


def _cors_origins() -> list[str]:
    raw = os.environ.get("FLYDECODE_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(
    *,
    decoder: Decoder | None = None,
    max_sessions: int = 100,
) -> FastAPI:
    """Create and configure the FlyDecode3D FastAPI application."""
    application = FastAPI(
        title="FlyDecode3D",
        version="0.1.0",
        description="Real-time 3D trajectory reconstruction and decoding of fly movement.",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.store = SessionStore(max_sessions=max_sessions)
    application.state.decoder = decoder if decoder is not None else RuleDecoder.from_yaml()

    @application.get("/health", tags=["health"])
    async def health_check() -> dict[str, str]:
        return {"status": "ok"}

    application.include_router(sessions_router)
    application.include_router(stream_router)
    return application


app = create_app()
