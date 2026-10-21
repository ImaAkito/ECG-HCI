"""Small deterministic predictors are test doubles, not ECG validation evidence."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import sqlite3
import threading

import numpy as np
import pytest

from ecg_hci.preprocessing import WindowConfig
from ecg_hci.streaming import PolicyConfig, StreamError, StreamingEngine, benchmark_streaming


def prediction(p=0.9, **changes):
    return {"status": "ok", "stress_probability": p, "predicted_label": int(p >= 0.5),
            "confidence": max(p, 1 - p), "quality": {"acceptable": True},
            "calibrated": True, "data_source": "synthetic", **changes}


class Predictor:
    fs = 10
    window_config = WindowConfig(window_seconds=2, overlap=0.5)

    def __init__(self, callback=None):
        self.windows = []
        self.callback = callback or (lambda raw, i: prediction(0.9 if raw.mean() > 0 else 0.1))

    def predict_window(self, raw_window, fs):
        assert fs == self.fs
        self.windows.append(raw_window.copy())
        return self.callback(raw_window, len(self.windows) - 1)


@pytest.fixture
def engine():
    engine = StreamingEngine(Predictor(), policy=PolicyConfig(alpha=1), max_chunk_samples=1000)
    yield engine
    engine.close()


def test_default_contract_30_seconds_and_half_overlap():
    predictor = Predictor()
    predictor.fs, predictor.window_config = 700, WindowConfig()
    engine = StreamingEngine(predictor)
    try:
        assert engine.window_samples == 21_000
        assert engine.step_samples == 10_500
    finally:
        engine.close()


@pytest.mark.parametrize("overlap", [0, 0.3, 0.5, 0.95])
def test_chunk_boundary_invariance_and_no_future(overlap):
    raw = np.arange(103, dtype=np.float32)
    outputs = []
    windows = []
    for sizes in ([103], [1] * 103, [19, 1, 7, 42, 34]):
        predictor = Predictor()
        predictor.window_config = WindowConfig(window_seconds=2, overlap=overlap)
        engine = StreamingEngine(predictor, max_chunk_samples=200)
        try:
            session_id = engine.create_session("subject-S2")["session_id"]
            rows, offset = [], 0
            for count in sizes:
                response = engine.ingest(session_id, raw[offset:offset + count], 10, offset)
                rows.extend(response["events"])
                offset += count
                assert response["session"]["buffer_samples"] < 20
            outputs.append([{k: v for k, v in row.items()
                             if k not in {"session_id", "created_at", "inference_latency_ms"}} for row in rows])
            windows.append(predictor.windows)
            step = max(1, round(20 * (1 - overlap)))
            assert [row["window_end_sample"] for row in rows] == list(range(20, 104, step))
            for row, window in zip(rows, predictor.windows):
                assert row["available_at_sample"] == row["window_end_sample"]
                assert row["end_seconds"] == row["window_end_sample"] / 10
                np.testing.assert_array_equal(window, raw[row["window_start_sample"]:row["window_end_sample"]])
        finally:
            engine.close()
    assert outputs[0] == outputs[1] == outputs[2]
    for run in windows[1:]:
        for actual, expected in zip(run, windows[0]):
            np.testing.assert_array_equal(actual, expected)


def test_incomplete_prefix_and_modified_future_cannot_change_first_event():
    results = []
    for suffix in (1, -1000):
        predictor = Predictor(lambda raw, i: prediction(float(np.clip(raw.mean() / 30, 0, 1))))
        engine = StreamingEngine(predictor, max_chunk_samples=100)
        try:
            session = engine.create_session("S3")["session_id"]
            assert not engine.ingest(session, np.arange(19), 10, 0)["events"]
            assert not predictor.windows
            rows = engine.ingest(session, np.r_[19, np.full(40, suffix)], 10, 19)["events"]
            results.append(rows[0]["stress_probability"])
            assert rows[0]["available_at_sample"] == 20  # Not 60, the chunk end.
            np.testing.assert_array_equal(predictor.windows[0], np.arange(20))
        finally:
            engine.close()
    assert results[0] == results[1]


@pytest.mark.parametrize("samples,fs,offset,code", [
    ([], 10, 0, "invalid_chunk"), ([1] * 1001, 10, 0, "invalid_chunk"),
    ([[1], [2]], 10, 0, "invalid_chunk"), (np.array(1), 10, 0, "invalid_chunk"),
    ([True, 1], 10, 0, "invalid_chunk"), (["1"], 10, 0, "invalid_chunk"),
    ([np.nan], 10, 0, "invalid_chunk"), ([np.inf], 10, 0, "invalid_chunk"),
    ([1e100], 10, 0, "invalid_chunk"), ([1], 10.0, 0, "invalid_chunk"),
    ([1], 20, 0, "config_mismatch"), ([1], 10, True, "invalid_chunk"),
    ([1], 10, -1, "invalid_chunk"), ([1], 10, 1, "offset_mismatch"),
])
def test_invalid_chunk_does_not_mutate(engine, samples, fs, offset, code):
    session_id = engine.create_session("S2")["session_id"]
    before = engine.session_state(session_id)
    with pytest.raises(StreamError) as error:
        engine.ingest(session_id, samples, fs, offset)
    assert error.value.code == code
    assert engine.session_state(session_id) == before
    assert engine.events(session_id) == []


def test_duplicate_and_gap_rejected(engine):
    session_id = engine.create_session("S2")["session_id"]
    engine.ingest(session_id, [1] * 5, 10, 0)
    for offset in (0, 4, 6, 100):
        with pytest.raises(StreamError, match="Expected offset 5"):
            engine.ingest(session_id, [1] * 10, 10, offset)
    assert engine.ingest(session_id, [1] * 15, 10, 5)["events"][0]["window_end_sample"] == 20


def test_subject_and_same_user_sessions_are_isolated(engine):
    a = engine.create_session("S2")["session_id"]
    b = engine.create_session("S3")["session_id"]
    c = engine.create_session("S2")["session_id"]
    engine.ingest(a, [1] * 10, 10, 0)
    engine.ingest(b, [-1] * 30, 10, 0)
    engine.ingest(a, [1] * 20, 10, 10)
    assert engine.session_state(a)["state"] == "stress"
    assert engine.session_state(b)["state"] == "neutral"
    assert engine.session_state(c)["state"] == "unavailable"
    assert engine.session_state(c)["next_offset"] == 0
    assert all(row["session_id"] == a for row in engine.events(a))
    assert all(row["stress_probability"] == 0.9 for row in engine.events(a))
    assert all(row["stress_probability"] == 0.1 for row in engine.events(b))


def test_exact_hysteresis_thresholds_and_consecutive_evidence():
    sequence = [0.65, 0.64, 0.65, 0.65, 0.5, 0.4, 0.41, 0.4, 0.4]
    engine = StreamingEngine(Predictor(lambda raw, i: prediction(sequence[i])),
                             max_chunk_samples=1000, policy=PolicyConfig(alpha=1, consecutive_windows=2))
    try:
        session_id = engine.create_session("S2")["session_id"]
        rows = engine.ingest(session_id, [1] * 100, 10, 0)["events"]
        assert [row["state"] for row in rows] == ["neutral", "neutral", "neutral", "stress", "stress",
                                                 "stress", "stress", "stress", "neutral"]
        assert rows[3]["adaptation"]["interface_complexity"] == "reduced"
        assert all(row["adaptation"]["critical_actions"] == "unchanged" for row in rows)
    finally:
        engine.close()


def test_exponential_smoothing_is_per_session():
    engine = StreamingEngine(Predictor(), policy=PolicyConfig(alpha=0.25, consecutive_windows=1))
    try:
        a = engine.create_session("A")["session_id"]
        b = engine.create_session("B")["session_id"]
        engine.ingest(a, [1] * 20, 10, 0)
        engine.ingest(b, [-1] * 20, 10, 0)
        result = engine.ingest(a, [-1] * 20, 10, 20)
        assert result["events"][0]["smoothed_probability"] == pytest.approx(0.7)
        assert result["events"][1]["smoothed_probability"] == pytest.approx(0.55)
        assert result["session"]["state"] == "stress"  # Off threshold, not midpoint.
        assert engine.session_state(b)["smoothed_probability"] == 0.1
    finally:
        engine.close()


@pytest.mark.parametrize("bad", [
    prediction(status="uncertain"), prediction(status="poor_signal"),
    prediction(status="unavailable"), prediction(quality={"acceptable": False}),
    prediction(calibrated=False), prediction(stress_probability=np.nan),
    prediction(confidence=None), prediction(predicted_label=None), prediction(status="invented"), None,
])
def test_abstention_resets_smoothing_and_adaptive_stress(bad):
    engine = StreamingEngine(Predictor(lambda raw, i: bad if i == 2 else prediction()),
                             policy=PolicyConfig(alpha=0.1, consecutive_windows=2))
    try:
        session_id = engine.create_session("S2")["session_id"]
        rows = engine.ingest(session_id, [1] * 60, 10, 0)["events"]
        assert [row["state"] for row in rows] == ["neutral", "stress", "unavailable", "neutral", "stress"]
        assert rows[2]["smoothed_probability"] is None
        assert rows[2]["adaptation"] == {"interface_complexity": "standard", "secondary_notifications": "normal",
                                          "critical_actions": "unchanged"}
        assert rows[3]["smoothed_probability"] == 0.9
        assert rows[3]["consecutive_evidence"] == 1
    finally:
        engine.close()


def test_predictor_failure_is_unavailable_not_stale_stress():
    def callback(raw, i):
        if i == 2:
            raise RuntimeError("test-only model failure")
        return prediction()
    engine = StreamingEngine(Predictor(callback), policy=PolicyConfig(alpha=1))
    try:
        session = engine.create_session("A")["session_id"]
        response = engine.ingest(session, [1] * 40, 10, 0)
        assert response["session"]["state"] == "unavailable"
        assert response["events"][-1]["status"] == "unavailable"
    finally:
        engine.close()


def test_parameterized_database_retention_pagination_and_no_raw(tmp_path):
    def callback(raw, i):
        return prediction(quality={"acceptable": True, "r_peaks": np.arange(100),
                                   "raw_ecg": raw, "std": np.float32(1), "bad": float("nan")})
    path = tmp_path / "events.sqlite3"
    engine = StreamingEngine(Predictor(callback), db_path=path, max_events_per_session=3)
    try:
        session = engine.create_session("S2'); DROP TABLE hci_events; --")["session_id"]
        engine.ingest(session, [1] * 70, 10, 0)
        assert engine.store.counts() == {"sessions": 1, "events": 3}
        first = engine.events(session, limit=2)
        last = engine.events(session, after_id=first[-1]["event_id"], limit=2)
        assert len(first) == 2 and len(last) == 1
        assert not engine.events(session, after_id=last[-1]["event_id"])
        with sqlite3.connect(path) as db:
            payloads = [json.loads(row[0]) for row in db.execute("SELECT payload FROM hci_events")]
        assert all(row["quality"] == {"acceptable": True, "std": 1.0, "bad": None} for row in payloads)
        assert all("samples" not in row and "raw_window" not in row for row in payloads)
        engine.delete_session(session)
        assert engine.store.counts() == {"sessions": 0, "events": 0}
        with pytest.raises(StreamError):
            engine.events(session)
    finally:
        engine.close()


def test_history_persists_but_raw_buffers_do_not_resume(tmp_path):
    path = tmp_path / "events.sqlite3"
    engine = StreamingEngine(Predictor(), db_path=path)
    session = engine.create_session("S2")["session_id"]
    engine.ingest(session, [1] * 20, 10, 0)
    engine.close()
    other = StreamingEngine(Predictor(), db_path=path)
    try:
        assert len(other.events(session)) == 1
        with pytest.raises(StreamError) as error:
            other.ingest(session, [1], 10, 20)
        assert error.value.code == "session_not_resumable"
        other.delete_session(session)
        assert other.store.counts() == {"sessions": 0, "events": 0}
    finally:
        other.close()


def test_capacity_ttl_and_invalid_input_does_not_extend_ttl():
    now = [100.0]
    engine = StreamingEngine(Predictor(), max_sessions=1, ttl_seconds=5, clock=lambda: now[0])
    try:
        first = engine.create_session("S2")["session_id"]
        with pytest.raises(StreamError) as error:
            engine.create_session("S3")
        assert error.value.status_code == 429
        now[0] = 104
        with pytest.raises(StreamError):
            engine.ingest(first, [1], 10, 5)
        now[0] = 105
        second = engine.create_session("S3")["session_id"]
        assert first != second
        assert engine.stats()["database_rows"] == {"sessions": 1, "events": 0}
        with pytest.raises(StreamError) as error:
            engine.ingest(first, [1], 10, 0)
        assert error.value.status_code == 404
    finally:
        engine.close()


def test_storage_failure_rolls_back_buffer_and_offset(engine, monkeypatch):
    session = engine.create_session("S2")["session_id"]
    engine.ingest(session, [1] * 10, 10, 0)
    before = engine.session_state(session)
    append = engine.store.append
    def fail(*args):
        raise sqlite3.OperationalError("test storage failure")
    monkeypatch.setattr(engine.store, "append", fail)
    with pytest.raises(sqlite3.OperationalError):
        engine.ingest(session, [1] * 20, 10, 10)
    assert engine.session_state(session) == before
    assert not engine.events(session)
    monkeypatch.setattr(engine.store, "append", append)
    assert len(engine.ingest(session, [1] * 20, 10, 10)["events"]) == 2


def test_queue_admission_is_bounded():
    entered, release = threading.Event(), threading.Event()
    def callback(raw, i):
        entered.set()
        assert release.wait(5)
        return prediction()
    engine = StreamingEngine(Predictor(callback), max_pending_chunks=1)
    try:
        session = engine.create_session("S2")["session_id"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(engine.ingest, session, [1] * 20, 10, 0)
            assert entered.wait(5)
            try:
                with pytest.raises(StreamError) as error:
                    engine.ingest(session, [1], 10, 20)
                assert error.value.code == "queue_full"
            finally:
                release.set()
            assert len(future.result()["events"]) == 1
        assert engine.stats()["peak_pending_chunks"] == 1
    finally:
        release.set()
        engine.close()


def test_event_and_memory_bounds(engine):
    session = engine.create_session("S2")["session_id"]
    for i in range(100):
        engine.ingest(session, [1] * 50, 10, i * 50)
    assert engine.stats()["buffer_bytes"] == 20 * 4
    assert engine.session_state(session)["buffer_samples"] < 20
    predictor = Predictor()
    predictor.window_config = WindowConfig(window_seconds=2, overlap=0.95)
    limited = StreamingEngine(predictor, max_events_per_chunk=2)
    try:
        session = limited.create_session("A")["session_id"]
        with pytest.raises(StreamError, match="too many events"):
            limited.ingest(session, [1] * 30, 10, 0)
        assert limited.session_state(session)["next_offset"] == 0
    finally:
        limited.close()
    with pytest.raises(ValueError, match="max_buffer_bytes"):
        StreamingEngine(Predictor(), max_sessions=100, max_buffer_bytes=1)


def test_benchmark_measures_engine_with_explicit_synthetic_scope():
    report = benchmark_streaming(Predictor(), users=3, chunks_per_user=6, chunk_samples=10)
    assert "synthetic" in report["data_source"]
    assert "not distributed" in report["scope"]
    assert report["database_rows"] == {"sessions": 3, "events": 15}
    assert report["buffer_bytes"] == 3 * 20 * 4
    assert report["peak_pending_chunks"] <= report["queue_capacity_chunks"] == 3
    assert report["samples_per_second"] > 0
    assert report["chunk_latency_ms_p95"] >= report["chunk_latency_ms_p50"] >= 0
    assert report["inference_latency_ms_p95"] is not None
    with pytest.raises(ValueError, match="enough chronological"):
        benchmark_streaming(Predictor(), real_ecg=np.ones(1))


def test_npz_replay_rejects_labels_objects_and_invalid_fs():
    from ecg_hci.live_app import load_npz_ecg
    data = io.BytesIO()
    np.savez(data, ecg=np.arange(10), fs=np.array(700))
    ecg, fs = load_npz_ecg(data.getvalue())
    assert fs == 700 and ecg.dtype == np.float32
    for values in ({"ecg": np.ones(10), "fs": 700, "labels": np.zeros(10)},
                   {"ecg": np.ones(10), "fs": 700.0},
                   {"ecg": np.array([{}], dtype=object), "fs": 700}):
        data = io.BytesIO()
        np.savez(data, **values)
        with pytest.raises(ValueError):
            load_npz_ecg(data.getvalue())
