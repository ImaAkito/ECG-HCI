"""Local FastAPI factory. Importing this module never loads a model or opens SQLite."""
from __future__ import annotations

from contextlib import asynccontextmanager
import math
from pathlib import Path
import sqlite3
import threading

from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt
from starlette.responses import JSONResponse

from ecg_hci.streaming import PolicyConfig, StreamError, StreamingEngine


class _RequestBounds:
    """Bound the body before JSON parsing, including chunked/lying-length requests."""

    def __init__(self, app, max_body_bytes, max_inflight_requests):
        self.app, self.max_bytes = app, max_body_bytes
        self.slots = threading.BoundedSemaphore(max_inflight_requests)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        if headers.get(b"content-encoding", b"identity").lower() != b"identity":
            return await JSONResponse({"detail": "Compressed request bodies are not supported"}, 415)(scope, receive, send)
        try:
            length = int(headers.get(b"content-length", b"0"))
            if length < 0:
                raise ValueError
        except ValueError:
            return await JSONResponse({"detail": "Invalid Content-Length"}, 400)(scope, receive, send)
        if length > self.max_bytes:
            return await JSONResponse({"detail": "Request body exceeds byte limit"}, 413)(scope, receive, send)
        if not self.slots.acquire(blocking=False):
            return await JSONResponse({"detail": "Request capacity reached; retry later"}, 429)(scope, receive, send)
        try:
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                part = message.get("body", b"")
                if len(body) + len(part) > self.max_bytes:
                    return await JSONResponse({"detail": "Request body exceeds byte limit"}, 413)(scope, receive, send)
                body.extend(part)
                if not message.get("more_body", False):
                    break
            delivered = False

            async def replay():
                nonlocal delivered
                if delivered:
                    return await receive()
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            await self.app(scope, replay, send)
        finally:
            self.slots.release()


def create_app(bundle_dir=None, db_path="artifacts/hci_events.sqlite3", predictor=None, *,
               policy: PolicyConfig | None = None, max_sessions: int = 64,
               ttl_seconds: float = 1800, max_chunk_samples: int = 21_000,
               max_body_bytes: int = 1024 * 1024, max_inflight_requests: int = 16,
               max_events_per_session: int = 10_000, clock=None) -> FastAPI:
    """Trusted local demo; use TLS/auth/rate limits before exposing to a network.

    Use ``uvicorn ecg_hci.service:create_app --factory`` for an unloaded health
    endpoint, or construct this factory with a trusted bundle directory explicitly.
    """
    for name, value in (("max_body_bytes", max_body_bytes), ("max_inflight_requests", max_inflight_requests),
                        ("max_chunk_samples", max_chunk_samples)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be finite and positive")
    load_error = None
    if predictor is not None and bundle_dir is not None:
        raise ValueError("Supply either predictor or bundle_dir, not both")
    if predictor is None and bundle_dir is not None:
        try:
            from ecg_hci.bundle import ModelBundle
            predictor = ModelBundle.load(Path(bundle_dir))
        except Exception:
            load_error = "Model bundle could not be loaded; check trusted path, checksum and configuration"
    engine = None
    if predictor is not None:
        options = {"clock": clock} if clock is not None else {}
        try:
            engine = StreamingEngine(predictor, db_path=db_path, policy=policy,
                                     max_sessions=max_sessions, ttl_seconds=ttl_seconds,
                                     max_chunk_samples=max_chunk_samples,
                                     max_pending_chunks=max_inflight_requests,
                                     max_events_per_session=max_events_per_session, **options)
        except (ValueError, AttributeError):
            load_error = "Invalid model or streaming configuration"

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if engine is not None:
                engine.close()

    app = FastAPI(title="Causal ECG/HCI research demo", lifespan=lifespan)
    app.state.engine = engine
    app.state.model_error = load_error
    app.add_middleware(_RequestBounds, max_body_bytes=max_body_bytes,
                       max_inflight_requests=max_inflight_requests)

    class SessionRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        user_id: str = Field(min_length=1, max_length=128)
        fs: StrictInt | None = Field(default=None, gt=0)
        window_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
        overlap: float | None = Field(default=None, ge=0, lt=1, allow_inf_nan=False)

    class SamplesRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        offset: StrictInt = Field(ge=0)
        fs: StrictInt = Field(gt=0)
        samples: list[StrictFloat | StrictInt] = Field(min_length=1, max_length=max_chunk_samples)

    # Nested request models must be actual annotations, not unresolved forward refs.
    def require_engine():
        if engine is None:
            raise HTTPException(409, {"code": "model_unavailable", "message": load_error or
                                     "No model loaded; configure bundle_dir or inject a predictor"})
        return engine

    @app.exception_handler(StreamError)
    async def stream_error(request, exc):
        return JSONResponse({"detail": {"code": exc.code, "message": str(exc)}}, exc.status_code)

    @app.exception_handler(sqlite3.Error)
    async def database_error(request, exc):
        return JSONResponse({"detail": {"code": "storage_unavailable", "message": "Event storage unavailable"}}, 503)

    @app.get("/health")
    def health():
        manifest = getattr(predictor, "manifest", {}) if predictor is not None else {}
        calibration = getattr(predictor, "calibration", None)
        return {"status": "ok" if engine is not None else "model_unavailable",
                "model_ready": engine is not None, "model_error": load_error,
                "fs": engine.fs if engine else None,
                "data_source": manifest.get("metadata", {}).get("data_source", "unknown"),
                "calibrated": getattr(calibration, "fitted", None),
                "scope": "local research demo; no clinical or critical decisions"}

    def create_session(body):
        return require_engine().create_session(**body.model_dump())

    create_session.__annotations__["body"] = SessionRequest
    app.post("/sessions", status_code=201)(create_session)

    def post_samples(session_id: str, body):
        return require_engine().ingest(session_id, body.samples, body.fs, body.offset)

    post_samples.__annotations__["body"] = SamplesRequest
    app.post("/sessions/{session_id}/samples")(post_samples)

    @app.get("/sessions/{session_id}/events")
    def events(session_id: str, after_id: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000)):
        rows = require_engine().events(session_id, after_id=after_id, limit=limit)
        return {"events": rows, "next_after_id": rows[-1]["event_id"] if rows else after_id,
                "limit": limit}

    @app.delete("/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str):
        require_engine().delete_session(session_id)
        return Response(status_code=204)

    return app
