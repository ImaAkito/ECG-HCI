import asyncio
import importlib
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ecg_hci.preprocessing import WindowConfig
from ecg_hci.service import create_app


class Predictor:
    fs = 10
    window_config = WindowConfig(window_seconds=2, overlap=0.5)

    def predict_window(self, raw_window, fs):
        return {"status": "ok", "stress_probability": 0.9, "predicted_label": 1,
                "confidence": 0.9, "quality": {"acceptable": True},
                "calibrated": True, "data_source": "synthetic"}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(predictor=Predictor(), db_path=tmp_path / "events.sqlite3",
                               max_chunk_samples=100)) as client:
        yield client


def session(client, user="S2"):
    response = client.post("/sessions", json={"user_id": user, "fs": 10})
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


def test_import_never_loads_model(monkeypatch):
    import builtins
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        assert name not in {"ecg_hci.bundle", "wfdb", "torch"}
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    import ecg_hci.service
    importlib.reload(ecg_hci.service)


@pytest.mark.parametrize("bundle_dir", [None, "not-a-real-model-directory"])
def test_missing_model_is_clear_4xx_without_sqlite(tmp_path, bundle_dir):
    path = tmp_path / "must-not-exist.sqlite3"
    with TestClient(create_app(bundle_dir=bundle_dir, db_path=path)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_ready"] is False
        assert not path.exists()
        for method, url, kwargs in (
            ("post", "/sessions", {"json": {"user_id": "demo"}}),
            ("post", "/sessions/missing/samples", {"json": {"fs": 700, "offset": 0, "samples": [1]}}),
            ("get", "/sessions/missing/events", {}),
            ("delete", "/sessions/missing", {}),
        ):
            response = getattr(client, method)(url, **kwargs)
            assert response.status_code == 409
            assert response.json()["detail"]["code"] == "model_unavailable"


def test_api_lifecycle_pagination_and_session_isolation(client):
    a, b = session(client), session(client, "S3")
    response = client.post(f"/sessions/{a}/samples", json={"fs": 10, "offset": 0, "samples": [1] * 60})
    assert response.status_code == 200, response.text
    rows = response.json()["events"]
    assert len(rows) == 5
    assert rows[0]["available_at_sample"] == 20
    assert rows[-1]["window_end_sample"] == 60
    assert response.json()["chunk_latency_ms"] >= 0
    assert rows[-1]["data_source"] == "synthetic"
    assert client.get(f"/sessions/{b}/events").json()["events"] == []
    first = client.get(f"/sessions/{a}/events", params={"limit": 2}).json()
    second = client.get(f"/sessions/{a}/events", params={"limit": 2, "after_id": first["next_after_id"]}).json()
    assert len(first["events"]) == len(second["events"]) == 2
    assert second["events"][0]["event_id"] > first["next_after_id"]
    assert client.delete(f"/sessions/{a}").status_code == 204
    assert client.get(f"/sessions/{a}/events").status_code == 404
    assert client.delete(f"/sessions/{a}").status_code == 404
    assert client.post(f"/sessions/{a}/samples", json={"fs": 10, "offset": 60, "samples": [1]}).status_code == 404
    assert client.get(f"/sessions/{b}/events").status_code == 200


@pytest.mark.parametrize("changes", [{"fs": 20}, {"overlap": 0.1}, {"window_seconds": 30}])
def test_manifest_mismatch_409(client, changes):
    response = client.post("/sessions", json={"user_id": "S2", **changes})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "config_mismatch"


def test_strict_raw_only_requests(client):
    a = session(client)
    for changes in ({"labels": [1]}, {"subject": "S3"}, {"fs": 10.0}, {"offset": False},
                    {"samples": [True]}, {"samples": ["1"]}, {"samples": []}, {"samples": [[1]]},
                    {"samples": [1] * 101}):
        body = {"fs": 10, "offset": 0, "samples": [1], **changes}
        assert client.post(f"/sessions/{a}/samples", json=body).status_code == 422
    assert client.post(f"/sessions/{a}/samples", content='{"fs":10,"offset":0,"samples":[NaN]}',
                       headers={"content-type": "application/json"}).status_code == 422
    assert client.post(f"/sessions/{a}/samples", json={"fs": 20, "offset": 0, "samples": [1]}).status_code == 409
    assert client.post(f"/sessions/{a}/samples", json={"fs": 10, "offset": 1, "samples": [1]}).status_code == 409
    assert client.post(f"/sessions/{a}/samples", json={"fs": 10, "offset": 0, "samples": [1]}).status_code == 200
    assert client.get(f"/sessions/{a}/events", params={"limit": 1001}).status_code == 422
    assert client.get(f"/sessions/{a}/events", params={"after_id": -1}).status_code == 422
    assert client.post("/sessions", json={"user_id": "S2", "label": 1}).status_code == 422


def test_body_limits_declared_chunked_and_lying_length(tmp_path):
    app = create_app(predictor=Predictor(), db_path=tmp_path / "events.sqlite3", max_body_bytes=128)
    with TestClient(app) as client:
        assert client.post("/sessions", content=b"x" * 129).status_code == 413
        assert client.post("/sessions", content=b"x", headers={"content-length": "999"}).status_code == 413
        assert client.post("/sessions", content=b"x", headers={"content-length": "invalid"}).status_code == 400
        assert client.post("/sessions", content=b"x", headers={"content-encoding": "gzip"}).status_code == 415

        async def chunked(headers):
            parts = iter([b"x" * 64, b"x" * 65])
            messages = []
            async def receive():
                part = next(parts)
                return {"type": "http.request", "body": part, "more_body": len(part) == 64}
            async def send(message):
                messages.append(message)
            await app({"type": "http", "asgi": {"version": "3.0"}, "method": "POST", "path": "/sessions",
                       "query_string": b"", "headers": headers, "scheme": "http",
                       "server": ("test", 80), "client": ("test", 1), "http_version": "1.1"}, receive, send)
            return messages[0]["status"]
        assert asyncio.run(chunked([])) == 413
        assert asyncio.run(chunked([(b"content-length", b"1")])) == 413


def test_api_capacity_and_ttl(tmp_path):
    now = [1.0]
    app = create_app(predictor=Predictor(), db_path=tmp_path / "events.sqlite3", max_sessions=1,
                     ttl_seconds=5, clock=lambda: now[0])
    with TestClient(app) as client:
        a = session(client)
        assert client.post("/sessions", json={"user_id": "S3"}).status_code == 429
        now[0] += 5
        assert client.get(f"/sessions/{a}/events").status_code == 404
        b = session(client)
        assert a != b
        assert app.state.engine.store.counts() == {"sessions": 1, "events": 0}


def test_user_id_sql_injection_cannot_cross_sessions(client):
    a = session(client, "x'); DROP TABLE hci_events; --")
    assert client.post(f"/sessions/{a}/samples", json={"fs": 10, "offset": 0, "samples": [1] * 20}).status_code == 200
    assert len(client.get(f"/sessions/{a}/events").json()["events"]) == 1
    assert client.get("/sessions/x%27%20OR%201%3D1/events").status_code == 404
    assert session(client, "other") != a


def test_api_abstention_uses_ordinary_interface(tmp_path):
    class Uncertain(Predictor):
        def predict_window(self, raw_window, fs):
            result = super().predict_window(raw_window, fs)
            result.update(status="uncertain", predicted_label=None, calibrated=False)
            return result
    with TestClient(create_app(predictor=Uncertain(), db_path=tmp_path / "events.sqlite3")) as client:
        a = session(client)
        result = client.post(f"/sessions/{a}/samples", json={"fs": 10, "offset": 0, "samples": [1] * 60}).json()
        assert result["session"]["state"] == "unavailable"
        assert result["session"]["adaptation"]["secondary_notifications"] == "normal"
        assert all(row["calibrated"] is False for row in result["events"])


def test_streamlit_initial_screen_without_model_or_wesad():
    pytest.importorskip("streamlit")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ecg_hci" / "live_app.py"), default_timeout=15).run()
    assert not app.exception
    assert any("WESAD" in item.value for item in app.warning)
