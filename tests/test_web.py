"""The web app: the pages answer, a session runs on a recorded video, keys reach the car's loop,
and the car stops when the driver's page stops answering."""
import time
from pathlib import Path

import pytest

from racer.config import load_config
from racer.web.hub import Hub

flask = pytest.importorskip("flask")
VIDEO = Path(__file__).resolve().parent.parent / "samples" / "white_6.mp4"


def test_hub_keys_and_heartbeat():
    hub = Hub(heartbeat_timeout=0.1)
    assert hub.key() == 255 and not hub.stale()
    hub.push_key("g"); hub.push_key("space")
    assert hub.key() == ord("g") and hub.key() == 32
    hub.beat()
    assert not hub.stale()
    time.sleep(0.15)
    assert hub.stale()


@pytest.mark.skipif(not VIDEO.exists(), reason="no sample video")
def test_session_on_video(tmp_path):
    from racer.web.server import make_app
    cfg = load_config(None)
    cfg["recordings_folder"] = str(tmp_path)
    app, hub, _ = make_app(cfg, board="board1", video=str(VIDEO))
    c = app.test_client()
    assert c.get("/").status_code == 200 and c.get("/phone").status_code == 200
    assert "board1" in c.get("/api/info").get_json()["boards"]
    assert c.post("/api/session", json={"board": "board1", "duration": 3}).get_json()["ok"]
    for _ in range(50):
        if hub.telemetry.get("state") == "stopped":
            break
        time.sleep(0.1)
    assert hub.telemetry.get("state") == "stopped"          # it waits for GO
    c.post("/api/key", json={"key": "g"})
    t = time.time()
    while time.time() - t < 1.0:
        c.post("/api/heartbeat"); time.sleep(0.2)
    assert hub.telemetry.get("state") == "driving"
    time.sleep(2.0)                                            # no heartbeat: the car stops
    assert hub.telemetry.get("state") in ("stopped", "idle")
    c.post("/api/key", json={"key": "q"})
    time.sleep(0.5)
    folder = next(tmp_path.glob("*_car_auto"))
    assert (folder / "telemetry.jsonl").exists() and (folder / "events.jsonl").exists()
    assert "the web page stopped answering" in (folder / "events.jsonl").read_text()


def test_phone_video_in_pieces(tmp_path):
    from racer.web.server import make_app
    cfg = load_config(None)
    cfg["recordings_folder"] = str(tmp_path)
    run = tmp_path / "20261217_191236_car_auto"
    run.mkdir()
    app, hub, _ = make_app(cfg)
    c = app.test_client()
    data = bytes(range(256)) * 9000                          # 2.3 MB: three pieces
    piece = 1 << 20
    for off in range(0, len(data), piece):
        assert c.post(f"/api/phone/chunk?id=abc1&offset={off}", data=data[off:off + piece]).get_json()["ok"]
    c.post("/api/phone/chunk?id=abc1&offset=0", data=data[:piece])     # a piece sent twice
    r = c.post("/api/phone/done", json={"id": "abc1", "size": len(data),
                                         "meta": {"folder": "runs\\" + run.name, "mime": "video/mp4"}}).get_json()
    assert r["ok"], r
    assert (run / "topdown.mp4").read_bytes() == data and (run / "topdown.json").exists()
    bad = c.post("/api/phone/done", json={"id": "nope", "size": 1, "meta": {"folder": "../../etc"}})
    assert bad.status_code == 400
