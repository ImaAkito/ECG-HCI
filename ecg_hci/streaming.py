"""Causal, single-process ECG streaming and non-critical HCI adaptation.

Only completed raw windows reach the injected predictor. Neither protocol labels
nor whole-record filtering belong in this layer. SQLite stores summaries, not ECG.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any, Callable, Protocol
import uuid

import numpy as np

from ecg_hci.preprocessing import WindowConfig


class WindowPredictor(Protocol):
    fs: int
    window_config: WindowConfig

    def predict_window(self, raw_window: np.ndarray, fs: int) -> dict: ...


class StreamError(ValueError):
    def __init__(self, message: str, code: str = "invalid_chunk", status_code: int = 422):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class PolicyConfig:
    alpha: float = 0.35
    stress_on: float = 0.65
    stress_off: float = 0.40
    consecutive_windows: int = 2

    def __post_init__(self):
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not 0 <= self.stress_off < self.stress_on <= 1:
            raise ValueError("Require 0 <= stress_off < stress_on <= 1")
        if type(self.consecutive_windows) is not int or self.consecutive_windows < 1:
            raise ValueError("consecutive_windows must be a positive integer")


def adaptation(stress: bool = False) -> dict:
    return {
        "interface_complexity": "reduced" if stress else "standard",
        "secondary_notifications": "delayed" if stress else "normal",
        "critical_actions": "unchanged",
    }


@dataclass
class _PolicyState:
    smoothed: float | None = None
    stressed: bool = False
    evidence: int = 0
    state: str = "unavailable"

    def update(self, result: dict, config: PolicyConfig) -> dict:
        if result["status"] != "ok":
            self.smoothed, self.stressed, self.evidence = None, False, 0
            self.state = "unavailable"
        else:
            p = result["stress_probability"]
            self.smoothed = p if self.smoothed is None else (
                config.alpha * p + (1 - config.alpha) * self.smoothed
            )
            supports_change = (self.smoothed <= config.stress_off if self.stressed
                               else self.smoothed >= config.stress_on)
            self.evidence = self.evidence + 1 if supports_change else 0
            if self.evidence >= config.consecutive_windows:
                self.stressed = not self.stressed
                self.evidence = 0
            self.state = "stress" if self.stressed else "neutral"
        return self.public()

    def public(self) -> dict:
        return {"state": self.state, "smoothed_probability": self.smoothed,
                "consecutive_evidence": self.evidence, "adaptation": adaptation(self.stressed)}


def _integer(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise StreamError(f"{name} must be an integer")
    if value < minimum:
        raise StreamError(f"{name} must be >= {minimum}")
    return int(value)


def _quality_summary(quality: Any) -> dict:
    # Deliberately reject vectors/arrays, including accidentally returned raw ECG.
    if not isinstance(quality, dict):
        return {}
    summary = {}
    for key, value in list(quality.items())[:64]:
        if not isinstance(key, str):
            continue
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or isinstance(value, (str, bool, int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                value = None
            summary[key[:64]] = value[:256] if isinstance(value, str) else value
    return summary


def _normalize_prediction(prediction: Any) -> dict:
    if not isinstance(prediction, dict):
        prediction = {}
    status = prediction.get("status", "unavailable")
    if status not in {"ok", "uncertain", "poor_signal", "unavailable"}:
        status = "unavailable"
    quality = _quality_summary(prediction.get("quality"))
    if any(quality.get(key) is False for key in ("acceptable", "ok", "passed")):
        status = "poor_signal"
    calibrated = prediction.get("calibrated")
    calibrated = bool(calibrated) if isinstance(calibrated, (bool, np.bool_)) else None
    if calibrated is False and status == "ok":
        status = "uncertain"

    def probability(name):
        value = prediction.get(name)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.number)):
            return None
        value = float(value)
        return value if math.isfinite(value) and 0 <= value <= 1 else None

    p, confidence = probability("stress_probability"), probability("confidence")
    label = prediction.get("predicted_label")
    valid_label = (not isinstance(label, (bool, np.bool_))
                   and isinstance(label, (int, np.integer)) and label in (0, 1))
    if status == "ok" and (p is None or confidence is None or not valid_label):
        status = "uncertain"
    source = prediction.get("data_source", "unknown")
    return {"status": status, "stress_probability": p,
            "confidence": confidence, "predicted_label": int(label) if status == "ok" else None,
            "quality": quality, "calibrated": calibrated,
            "data_source": source if source in ("synthetic", "WESAD") else "unknown"}


class EventStore:
    """Parameterized, bounded-retention event storage; IDs are capability tokens."""

    def __init__(self, path: str | Path = ":memory:", max_events_per_session: int = 10_000):
        self.max_events = _integer(max_events_per_session, "max_events_per_session")
        if str(path) != ":memory:":
            Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(Path(path).expanduser()) if str(path) != ":memory:" else ":memory:",
                                   check_same_thread=False, timeout=5)
        self._db.execute("PRAGMA foreign_keys = ON")
        with self._db:
            self._db.execute("""CREATE TABLE IF NOT EXISTS hci_sessions (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, fs INTEGER NOT NULL,
                created_at REAL NOT NULL, expires_at REAL NOT NULL)""")
            self._db.execute("""CREATE TABLE IF NOT EXISTS hci_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                payload TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES hci_sessions(id) ON DELETE CASCADE)""")
            self._db.execute("CREATE INDEX IF NOT EXISTS hci_event_session ON hci_events(session_id, id)")

    def add_session(self, session_id, user_id, fs, now, expires):
        with self._lock, self._db:
            self._db.execute("INSERT INTO hci_sessions VALUES (?, ?, ?, ?, ?)",
                             (session_id, user_id, fs, now, expires))

    def exists(self, session_id):
        with self._lock:
            return self._db.execute("SELECT 1 FROM hci_sessions WHERE id = ?", (session_id,)).fetchone() is not None

    def append(self, session_id: str, events: list[dict], expires: float):
        with self._lock, self._db:
            for event in events:
                cursor = self._db.execute("INSERT INTO hci_events(session_id, payload) VALUES (?, ?)",
                                          (session_id, json.dumps(event, allow_nan=False)))
                event["event_id"] = cursor.lastrowid
            self._db.execute("UPDATE hci_sessions SET expires_at = ? WHERE id = ?", (expires, session_id))
            self._db.execute("""DELETE FROM hci_events WHERE session_id = ? AND id NOT IN
                (SELECT id FROM hci_events WHERE session_id = ? ORDER BY id DESC LIMIT ?)""",
                             (session_id, session_id, self.max_events))

    def events(self, session_id: str, after_id: int = 0, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._db.execute("""SELECT id, payload FROM hci_events
                WHERE session_id = ? AND id > ? ORDER BY id LIMIT ?""", (session_id, after_id, limit)).fetchall()
        return [dict(json.loads(payload), event_id=row_id) for row_id, payload in rows]

    def delete(self, session_id):
        with self._lock, self._db:
            return self._db.execute("DELETE FROM hci_sessions WHERE id = ?", (session_id,)).rowcount > 0

    def purge_expired(self, now):
        with self._lock, self._db:
            self._db.execute("DELETE FROM hci_sessions WHERE expires_at <= ?", (now,))

    def counts(self):
        with self._lock:
            return {"sessions": self._db.execute("SELECT count(*) FROM hci_sessions").fetchone()[0],
                    "events": self._db.execute("SELECT count(*) FROM hci_events").fetchone()[0]}

    def close(self):
        with self._lock:
            self._db.close()


@dataclass
class _Session:
    session_id: str
    user_id: str
    buffer: np.ndarray
    policy: _PolicyState
    expires_at: float
    filled: int = 0
    next_offset: int = 0


class StreamingEngine:
    """Bounded admission, serialized predictor calls, per-session causal state.

    A chunk offset is its first sample, starting at zero. Gaps, duplicate chunks,
    out-of-order delivery and implicit resampling are rejected without mutation.
    A stopped sender must explicitly start a new session, never splice a gap.
    """

    def __init__(self, predictor: WindowPredictor, *, db_path: str | Path = ":memory:",
                 policy: PolicyConfig | None = None, max_sessions: int = 64,
                 ttl_seconds: float = 1800, max_chunk_samples: int = 21_000,
                 max_pending_chunks: int = 16, max_events_per_chunk: int = 256,
                 max_events_per_session: int = 10_000, max_buffer_bytes: int = 256 * 1024 * 1024,
                 clock: Callable[[], float] = time.time):
        if predictor is None or not callable(getattr(predictor, "predict_window", None)):
            raise ValueError("A predict_window predictor is required")
        self.predictor = predictor
        self.fs = _integer(getattr(predictor, "fs", 700), "predictor.fs")
        self.window_config = getattr(predictor, "window_config", WindowConfig())
        seconds, overlap = self.window_config.window_seconds, self.window_config.overlap
        if not math.isfinite(seconds) or seconds <= 0 or not 0 <= overlap < 1:
            raise ValueError("Invalid predictor window configuration")
        self.window_samples = round(self.fs * seconds)
        if self.window_samples < 1:
            raise ValueError("Window rounds to zero samples")
        self.step_samples = max(1, round(self.window_samples * (1 - overlap)))
        self.policy_config = policy or PolicyConfig()
        self.max_sessions = _integer(max_sessions, "max_sessions")
        self.max_chunk_samples = _integer(max_chunk_samples, "max_chunk_samples")
        self.max_pending_chunks = _integer(max_pending_chunks, "max_pending_chunks")
        self.max_events_per_chunk = _integer(max_events_per_chunk, "max_events_per_chunk")
        max_buffer_bytes = _integer(max_buffer_bytes, "max_buffer_bytes")
        if self.window_samples * 4 * self.max_sessions > max_buffer_bytes:
            raise ValueError("Session window buffers exceed max_buffer_bytes")
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        self.ttl_seconds, self.clock = ttl_seconds, clock
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.RLock()
        self._admission = threading.BoundedSemaphore(self.max_pending_chunks)
        self._counter_lock = threading.Lock()
        self._pending = self.peak_pending_chunks = 0
        self.store = EventStore(db_path, max_events_per_session)

    def _purge(self):
        now = self.clock()
        self.store.purge_expired(now)
        for key in [key for key, value in self._sessions.items() if value.expires_at <= now]:
            del self._sessions[key]

    def cleanup_expired(self):
        with self._lock:
            self._purge()

    def create_session(self, user_id: str, fs: int | None = None, *,
                       window_seconds: float | None = None, overlap: float | None = None) -> dict:
        if not isinstance(user_id, str) or not 1 <= len(user_id) <= 128 or not user_id.strip():
            raise StreamError("user_id must be a nonempty pseudonym of at most 128 characters")
        if fs is not None and _integer(fs, "fs") != self.fs:
            raise StreamError("fs differs from the model input fs", "config_mismatch", 409)
        for requested, expected, name in ((window_seconds, self.window_config.window_seconds, "window_seconds"),
                                          (overlap, self.window_config.overlap, "overlap")):
            if requested is not None and (isinstance(requested, bool) or requested != expected):
                raise StreamError(f"{name} differs from the model manifest", "config_mismatch", 409)
        with self._lock:
            self._purge()
            if self.store.counts()["sessions"] >= self.max_sessions:
                raise StreamError("Maximum sessions reached; delete or wait for TTL", "session_capacity", 429)
            now, session_id = self.clock(), uuid.uuid4().hex
            session = _Session(session_id, user_id, np.empty(self.window_samples, dtype=np.float32),
                               _PolicyState(), now + self.ttl_seconds)
            self.store.add_session(session_id, user_id, self.fs, now, session.expires_at)
            self._sessions[session_id] = session
            return self._snapshot(session)

    def _session(self, session_id):
        self._purge()
        if session_id not in self._sessions:
            if self.store.exists(session_id):
                raise StreamError("Session history exists but buffer cannot resume after restart; create a session",
                                  "session_not_resumable", 409)
            raise StreamError("Session missing or expired", "session_not_found", 404)
        return self._sessions[session_id]

    def _snapshot(self, session):
        return {"session_id": session.session_id, "user_id": session.user_id, "fs": self.fs,
                "window_samples": self.window_samples, "step_samples": self.step_samples,
                "window_seconds": self.window_config.window_seconds, "overlap": self.window_config.overlap,
                "next_offset": session.next_offset, "buffer_samples": session.filled,
                "buffer_capacity_samples": self.window_samples, "expires_at": session.expires_at,
                **session.policy.public()}

    def session_state(self, session_id):
        with self._lock:
            return self._snapshot(self._session(session_id))

    def ingest(self, session_id: str, samples, fs: int, offset: int) -> dict:
        if not self._admission.acquire(blocking=False):
            raise StreamError("Chunk queue is full; retry the same offset", "queue_full", 429)
        with self._counter_lock:
            self._pending += 1
            self.peak_pending_chunks = max(self.peak_pending_chunks, self._pending)
        started = time.perf_counter()
        try:
            with self._lock:
                session = self._session(session_id)
                if _integer(fs, "fs") != self.fs:
                    raise StreamError("fs differs from session/model", "config_mismatch", 409)
                if _integer(offset, "offset", 0) != session.next_offset:
                    raise StreamError(f"Expected offset {session.next_offset}", "offset_mismatch", 409)
                # Validate size before a potentially large array conversion.
                if (not isinstance(samples, (list, tuple, np.ndarray))
                        or (isinstance(samples, np.ndarray) and samples.ndim != 1)
                        or not 0 < len(samples) <= self.max_chunk_samples):
                    raise StreamError(f"Chunk must contain 1..{self.max_chunk_samples} samples")
                if isinstance(samples, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in samples):
                    raise StreamError("Boolean values are not ECG samples")
                raw = np.asarray(samples)
                if raw.ndim != 1 or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
                    raise StreamError("Samples must be a finite, one-dimensional numeric ECG array")
                if np.any(np.abs(raw.astype(np.float64)) > np.finfo(np.float32).max):
                    raise StreamError("Samples exceed float32 range")
                windows = max(0, 1 + (session.filled + len(raw) - self.window_samples) // self.step_samples)
                if windows > self.max_events_per_chunk:
                    raise StreamError("Chunk would generate too many events; submit smaller chunks")
                raw = raw.astype(np.float32, copy=False)
                backup = (session.buffer.copy(), session.filled, session.next_offset,
                          replace(session.policy), session.expires_at)
                events = []
                try:
                    consumed = 0
                    while consumed < len(raw):
                        count = min(self.window_samples - session.filled, len(raw) - consumed)
                        session.buffer[session.filled:session.filled + count] = raw[consumed:consumed + count]
                        session.filled += count
                        session.next_offset += count
                        consumed += count
                        if session.filled != self.window_samples:
                            continue
                        inference_started = time.perf_counter()
                        try:
                            prediction = self.predictor.predict_window(session.buffer.copy(), self.fs)
                            result = _normalize_prediction(prediction)
                        except Exception:
                            result = _normalize_prediction({"status": "unavailable"})
                        inference_ms = (time.perf_counter() - inference_started) * 1000
                        policy = session.policy.update(result, self.policy_config)
                        end = session.next_offset
                        events.append({"session_id": session_id, "window_start_sample": end - self.window_samples,
                                       "window_end_sample": end, "available_at_sample": end,
                                       "start_seconds": (end - self.window_samples) / self.fs,
                                       "end_seconds": end / self.fs, "created_at": self.clock(),
                                       "inference_latency_ms": inference_ms, **result, **policy})
                        remaining = self.window_samples - self.step_samples
                        session.buffer[:remaining] = session.buffer[self.step_samples:]
                        session.filled = remaining
                    session.expires_at = self.clock() + self.ttl_seconds
                    self.store.append(session_id, events, session.expires_at)
                except Exception:
                    session.buffer, session.filled, session.next_offset, session.policy, session.expires_at = backup
                    raise
                return {"session": self._snapshot(session), "events": events,
                        "chunk_latency_ms": (time.perf_counter() - started) * 1000}
        finally:
            with self._counter_lock:
                self._pending -= 1
            self._admission.release()

    def events(self, session_id: str, *, after_id: int = 0, limit: int = 100) -> list[dict]:
        after_id, limit = _integer(after_id, "after_id", 0), _integer(limit, "limit")
        if limit > 1000:
            raise StreamError("limit must be <= 1000")
        with self._lock:
            self._purge()
            if not self.store.exists(session_id):
                raise StreamError("Session missing or expired", "session_not_found", 404)
            return self.store.events(session_id, after_id, limit)

    def delete_session(self, session_id: str):
        with self._lock:
            self._purge()
            if not self.store.delete(session_id):
                raise StreamError("Session missing or expired", "session_not_found", 404)
            self._sessions.pop(session_id, None)

    def stats(self):
        with self._lock:
            self._purge()
            return {"active_sessions": len(self._sessions), "database_rows": self.store.counts(),
                    "buffer_bytes": sum(s.buffer.nbytes for s in self._sessions.values()),
                    "max_buffer_bytes": self.max_sessions * self.window_samples * 4,
                    "queue_capacity_chunks": self.max_pending_chunks,
                    "peak_pending_chunks": self.peak_pending_chunks}

    def close(self):
        with self._lock:
            self._sessions.clear()
            self.store.close()


def benchmark_streaming(predictor: WindowPredictor, *, users: int = 8,
                        chunks_per_user: int = 60, chunk_samples: int | None = None,
                        real_ecg: np.ndarray | None = None, db_path: str | Path | None = None) -> dict:
    """Measured local threaded load through the actual engine, never distributed.

    Synthetic chunks are ECG-like test data, not physiological evidence. Supply
    real_ecg for a chronological replay; data is never tiled or wrapped to fill it.
    Temporary SQLite is used by default. A supplied database must be empty.
    """
    users = _integer(users, "users")
    chunks_per_user = _integer(chunks_per_user, "chunks_per_user")
    fs = _integer(getattr(predictor, "fs", 700), "fs")
    chunk_samples = fs if chunk_samples is None else _integer(chunk_samples, "chunk_samples")
    if users > 256 or users * chunks_per_user > 100_000 or chunk_samples > 100_000:
        raise ValueError("Benchmark exceeds bounded local run limits")
    required = chunks_per_user * chunk_samples
    if real_ecg is not None:
        real_ecg = np.asarray(real_ecg)
        if real_ecg.ndim != 1 or len(real_ecg) < required:
            raise ValueError("real_ecg must contain enough chronological samples for each replay")
    with tempfile.TemporaryDirectory(prefix="ecg-hci-benchmark-") as directory:
        engine = StreamingEngine(predictor, db_path=db_path or Path(directory) / "events.sqlite3",
                                 max_sessions=users, max_chunk_samples=chunk_samples,
                                 max_pending_chunks=users,
                                 max_events_per_session=100_000)
        try:
            if engine.store.counts()["sessions"]:
                raise ValueError("Benchmark database must be empty")
            sessions = [engine.create_session(f"benchmark-{i}")["session_id"] for i in range(users)]

            def replay(session_id):
                latencies, inference_latencies = [], []
                for i in range(chunks_per_user):
                    offset = i * chunk_samples
                    if real_ecg is None:
                        t = np.arange(offset, offset + chunk_samples) / fs
                        chunk = (np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.sin(2 * np.pi * 20 * t)).astype(np.float32)
                    else:
                        chunk = real_ecg[offset:offset + chunk_samples]
                    start = time.perf_counter()
                    response = engine.ingest(session_id, chunk, fs, offset)
                    latencies.append((time.perf_counter() - start) * 1000)
                    inference_latencies.extend(event["inference_latency_ms"] for event in response["events"])
                return latencies, inference_latencies

            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=min(users, 32)) as pool:
                runs = list(pool.map(replay, sessions))
            elapsed = time.perf_counter() - start
            chunks_ms = [value for run, _ in runs for value in run]
            inference_ms = [value for _, run in runs for value in run]
            stats = engine.stats()
            payload_bound = users * chunk_samples * 8
            return {"scope": "single-process threaded engine, serialized model/SQLite; not distributed",
                    "data_source": "real ECG replay" if real_ecg is not None else "synthetic ECG-like test chunks",
                    "predictor": type(predictor).__name__, "users": users,
                    "chunks": users * chunks_per_user, "elapsed_seconds": elapsed,
                    "chunks_per_second": users * chunks_per_user / elapsed,
                    "samples_per_second": users * required / elapsed,
                    "chunk_latency_ms_p50": float(np.percentile(chunks_ms, 50)),
                    "chunk_latency_ms_p95": float(np.percentile(chunks_ms, 95)),
                    "inference_latency_ms_p50": float(np.percentile(inference_ms, 50)) if inference_ms else None,
                    "inference_latency_ms_p95": float(np.percentile(inference_ms, 95)) if inference_ms else None,
                    "chunk_payload_bound_bytes": payload_bound,
                    "memory_note": "buffer and numeric payload bounds only; not process RSS, JSON, model, or source arrays",
                    **stats}
        finally:
            engine.close()
