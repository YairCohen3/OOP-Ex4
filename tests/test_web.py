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
    app, hub = make_app(cfg, board="white", video=str(VIDEO))
    c = app.test_client()
    assert c.get("/").status_code == 200
    assert [b["id"] for b in c.get("/api/info").get_json()["boards"]] == ["white", "pink"]
    assert c.post("/api/session", json={"board": "white", "duration": 3}).get_json()["ok"]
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
    events = (folder / "events.jsonl").read_text()
    # stopped: by the missing heartbeat, or before it by the driving itself (the sample video ends at a border)
    assert "the web page stopped answering" in events or '"kind": "stop"' in events

