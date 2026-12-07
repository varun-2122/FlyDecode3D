"""Integration tests for FastAPI REST and WebSocket endpoints."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.main import create_app


@pytest.fixture()
def client() -> TestClient:
    app = create_app()
    return TestClient(app)


def test_health_check(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_simulate_session_and_rest_endpoints(client: TestClient) -> None:
    # Default empty-body simulate request works out of the box
    default_res = client.post("/api/sessions/simulate")
    assert default_res.status_code == 201
    assert default_res.json()["message"] == "FLY3D"

    # Custom simulated message
    create_res = client.post(
        "/api/sessions/simulate",
        json={"message": "FLY 3D!", "seed": 42},
    )
    assert create_res.status_code == 201
    created = create_res.json()
    session_id = created["session_id"]

    assert created["source"] == "simulator"
    assert created["segment_count"] == len("FLY 3D!")
    assert created["message"] == "FLY 3D!"
    assert created["accuracy"]["exact_match"] is True
    assert created["accuracy"]["accuracy"] == 1.0

    traj_res = client.get(f"/api/sessions/{session_id}/trajectory")
    assert traj_res.status_code == 200
    traj = traj_res.json()
    assert traj["sample_count"] == created["sample_count"]
    assert len(traj["points"]) == created["sample_count"]
    assert traj["true_position"] is not None
    assert traj["points"][0]["state"] == "pause"
    assert traj["points"][0]["segment_id"] is None

    seg_res = client.get(f"/api/sessions/{session_id}/segments")
    assert seg_res.status_code == 200
    segs = seg_res.json()
    assert segs["theta_high"] > segs["theta_low"] > 0
    assert len(segs["segments"]) == len("FLY 3D!")
    assert "".join(s["symbol"] for s in segs["segments"]) == "FLY 3D!"

    dec_res = client.get(f"/api/sessions/{session_id}/decoded")
    assert dec_res.status_code == 200
    dec = dec_res.json()
    assert dec["message"] == "FLY 3D!"
    assert dec["symbols"] == list("FLY 3D!")
    assert dec["accuracy"]["ground_truth_message"] == "FLY 3D!"


def test_csv_upload_with_and_without_timestamps(client: TestClient) -> None:
    csv_path = Path(__file__).resolve().parents[2] / "data" / "sample_fly.csv"
    with csv_path.open("rb") as handle:
        res = client.post(
            "/api/sessions",
            files={"file": ("sample_fly.csv", handle, "text/csv")},
        )

    assert res.status_code == 201
    body = res.json()
    assert body["source"] == "csv"
    assert body["message"] == "FLY3D"
    assert body["accuracy"] is None

    traj = client.get(f"/api/sessions/{body['session_id']}/trajectory").json()
    assert traj["true_position"] is None

    # CSV without 't' column succeeds when sampling rate `fs` is provided
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    no_t_csv = "\n".join(",".join(line.split(",")[1:]) for line in lines)
    res_no_t = client.post(
        "/api/sessions",
        files={"file": ("no_t.csv", no_t_csv.encode("utf-8"), "text/csv")},
        data={"fs": "100.0"},
    )
    assert res_no_t.status_code == 201
    assert res_no_t.json()["message"] == "FLY3D"

    # CSV without 't' and without 'fs' fails with 400
    res_missing_fs = client.post(
        "/api/sessions",
        files={"file": ("no_t.csv", no_t_csv.encode("utf-8"), "text/csv")},
    )
    assert res_missing_fs.status_code == 400


def test_csv_validation_errors_and_missing_session_404(client: TestClient) -> None:
    assert client.get("/api/sessions/doesnotexist/trajectory").status_code == 404
    assert client.get("/api/sessions/doesnotexist/segments").status_code == 404
    assert client.get("/api/sessions/doesnotexist/decoded").status_code == 404

    bad_payloads = [
        b"",
        b"t,vx,vy\n0.0,0.1,0.2\n",
        b"t,vx,vy,vz\n0.0,abc,0.0,0.0\n",
        b"t,vx,vy,vz\n0.2,0.0,0.0,0.0\n0.1,0.0,0.0,0.0\n",
        b"\xff\xfe",
    ]
    for payload in bad_payloads:
        res = client.post(
            "/api/sessions",
            files={"file": ("bad.csv", payload, "text/csv")},
        )
        assert res.status_code == 400


def test_websocket_stream_replays_frames_and_emits_symbols(client: TestClient) -> None:
    create_res = client.post(
        "/api/sessions/simulate",
        json={"message": "AB", "seed": 42},
    )
    assert create_res.status_code == 201
    created = create_res.json()
    session_id = created["session_id"]

    frames = []
    with client.websocket_connect(f"/ws/stream/{session_id}?speed=500.0") as ws:
        while True:
            try:
                frames.append(ws.receive_json())
            except WebSocketDisconnect:
                break

    assert len(frames) == created["sample_count"]

    required_keys = {"t", "position", "velocity", "state", "segment_id", "saccade", "symbol"}
    assert all(set(frame.keys()) == required_keys for frame in frames)

    emitted_symbols = [frame["symbol"] for frame in frames if frame["symbol"] is not None]
    assert emitted_symbols == ["A", "B"]

    # Closing frame of each segment must still carry state == "flight" and valid segment_id
    symbol_frames = [frame for frame in frames if frame["symbol"] is not None]
    assert all(f["state"] == "flight" and f["segment_id"] is not None for f in symbol_frames)


def test_websocket_rejects_unknown_session_and_invalid_speed(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/stream/missing_id?speed=1.0"):
            pass

    session_id = client.post("/api/sessions/simulate", json={"message": "A"}).json()["session_id"]
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/stream/{session_id}?speed=0"):
            pass


def test_session_store_evicts_oldest_when_bounded() -> None:
    bounded_client = TestClient(create_app(max_sessions=2))

    ids = [
        bounded_client.post("/api/sessions/simulate", json={"message": "A"}).json()["session_id"]
        for _ in range(3)
    ]

    assert bounded_client.get(f"/api/sessions/{ids[0]}/decoded").status_code == 404
    assert bounded_client.get(f"/api/sessions/{ids[1]}/decoded").status_code == 200
    assert bounded_client.get(f"/api/sessions/{ids[2]}/decoded").status_code == 200
