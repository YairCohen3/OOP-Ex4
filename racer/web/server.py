"""The local web app: drive the real car from a browser on this laptop.

    py run.py web                      # opens http://localhost:8000
    py run.py web --video clip.mp4     # try the page on a recorded video (nothing is sent)

The page: pick the board (white or pink), Connect (the car's camera appears, nothing moves),
Go / Stop as often as needed, Finish. Every run is kept in runs/<time>_car_auto/:
    original.mp4  overlay.mp4  commands.csv  telemetry.jsonl (each frame's numbers)  events.jsonl
A top-down video filmed with a phone is copied into the same folder by hand, as topdown.mp4.

Safety: the car stops when the page stops answering (1.5 s), on Stop / Space, and on every stop of
the driving program itself.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from .hub import Hub

STATIC = Path(__file__).resolve().parent / "static"
BOARDS_DIR = Path(__file__).resolve().parents[2] / "boards"

# The boards offered on the page: id -> the name shown
BOARDS = {"white": "White board", "pink": "Pink board"}   # 25 Dec., Yair: only these two on the page
# (the other pink settings stay in boards/ and below, for run.py: pink_race, pink_simple, pink_dashes)
# ...and the settings file in boards/ each one drives with. Pink: the race style (corner-hugging
# line, three-point turn when no turn fits): in the simulator, on the real pink board clockwise
# and with the laptop's processing time, 6 of 8 runs drove 1-1.9 laps with no exit, where the
# plain corridor style left the road at the first U-turn in every run (17 December 2026)
SETTINGS = {"white": "white", "pink": "pink_lanes",        # 25 Dec.: the pink board drives with the lanes rules
            "pink_race": "pink_race", "pink_simple": "pink_simple", "pink_dashes": "pink_dashes", "pink_lanes": "pink_lanes"}


def board_direction(name: str) -> str:
    """The driving direction written in the board's file ("# Direction: clockwise ...")."""
    try:
        text = (BOARDS_DIR / f"{SETTINGS.get(name, name).split('_')[0]}.yaml").read_text(encoding="utf-8")
    except OSError:
        return "clockwise"
    for line in text.splitlines():
        low = line.lower()
        if low.startswith("# direction:"):
            return "counter-clockwise" if "counter" in low else "clockwise"
    return "clockwise"


class Session(threading.Thread):
    """One run of the car (run_car) in the background, driven by the hub's keys."""

    def __init__(self, cfg: dict, hub: Hub, mode: str, duration, dry_run: bool, video=None):
        super().__init__(daemon=True)
        self.cfg, self.hub, self.mode, self.duration = cfg, hub, mode, duration
        self.dry_run, self.video = dry_run, video
        self.result = None

    def run(self):
        from ..pipeline import run_car
        failed = None
        try:
            source = None
            if self.video:
                from ..sources import VideoFileSource
                source = PacedVideo(VideoFileSource(self.video))
            self.result = run_car(self.cfg, self.mode, source=source, show=False, record=True,
                                  duration=self.duration, go=False, dry_run=self.dry_run or bool(self.video),
                                  ui=self.hub)
            why = self.result.get("stopped")
            self.hub.event("end", {"quit": "Finished", "time up": "Time limit reached"}.get(why, f"Ended ({why})"))
        except ConnectionError:
            failed = ("Can't see the car's camera. Check that the car is switched on and that this "
                      "laptop is connected to the car's Wi-Fi (WL_FPV_CAR_...), then press Connect again.")
        except Exception as e:      # noqa: BLE001 - shown on the page
            failed = f"The driving program stopped with an error: {type(e).__name__}: {e}"
        if failed:
            self.hub.event("error", failed)
        with self.hub.lock:
            self.hub.telemetry = {**self.hub.telemetry, "state": "error" if failed else "idle", "error": failed}
            self.hub.lock.notify_all()


class PacedVideo:
    """A recorded video played at its own speed (for trying the page without the car)."""

    def __init__(self, src):
        self.src, self.fps, self.size = src, src.fps, src.size
        self.index, self.live, self.t0 = -1, False, None

    def read(self):
        ok, frame, t = self.src.read()
        if not ok:
            return ok, frame, t
        if self.t0 is None:
            self.t0 = time.monotonic() - t
        wait = self.t0 + t - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.index = self.src.index
        return ok, frame, t

    def close(self):
        self.src.close()


def open_folder(path: Path):
    """Show a folder in this computer's file manager."""
    if sys.platform.startswith("win"):
        os.startfile(str(path))      # noqa: S606 - a local folder the program made
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def make_app(cfg: dict, board: str | None = None, dry_run: bool = False, video: str | None = None):
    from ..config import apply_board

    app = Flask(__name__, static_folder=None)
    hub = Hub()
    state = {"session": None, "board": board if board in BOARDS else "pink"}
    root = Path(cfg.get("recordings_folder", "runs"))

    @app.after_request
    def no_cache(resp):
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/static/<path:name>")
    def static_file(name):
        return send_from_directory(STATIC, name)

    @app.get("/stream.mjpg")
    def stream():
        def frames():
            last = -1
            while True:
                last, jpg = hub.wait_frame(last, timeout=1.0)
                if jpg is None:
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() \
                    + b"\r\n\r\n" + jpg + b"\r\n"
        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/events")
    def events():
        def gen():
            while True:
                yield f"data: {json.dumps(hub.snapshot(), default=str)}\n\n"
                time.sleep(0.1)
        return Response(gen(), mimetype="text/event-stream")

    @app.get("/api/info")
    def info():
        return jsonify({"boards": [{"id": k, "name": v, "direction": board_direction(k)} for k, v in BOARDS.items()],
                        "board": state["board"], "trial": bool(dry_run or video)})

    @app.post("/api/session")
    def start_session():
        s = state["session"]
        if s is not None and s.is_alive():
            return jsonify({"ok": False, "error": "The car is already connected. Press Finish first."}), 409
        body = request.get_json(force=True, silent=True) or {}
        b = body.get("board") if body.get("board") in BOARDS else state["board"]
        mode = body.get("mode", "auto")
        if mode not in ("auto", "manual"):
            return jsonify({"ok": False, "error": "Unknown driving mode."}), 400
        dur = body.get("duration")
        try:
            dur = float(dur) if dur not in (None, "", 0, "0") else None
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "The time limit must be a number of seconds."}), 400
        run_cfg = apply_board(dict(cfg), SETTINGS[b])
        reverse = bool(body.get("reverse"))
        run_cfg["control"] = {**run_cfg.get("control", {}), "line_escape": reverse}
        state["board"] = b
        with hub.lock:
            hub.keys.clear()
            hub.run_folder = None
            hub.telemetry = {"state": "connecting"}
            hub.session = {"board": b, "board_name": BOARDS[b], "mode": mode, "duration": dur, "reverse": reverse,
                           "direction": board_direction(b), "started": time.time()}
        hub.beat()
        hub.event("session", f"{BOARDS[b]}, {'self-driving' if mode == 'auto' else 'manual'}, "
                             + (f"{dur:g} s limit" if dur else "no time limit")
                             + (", backs up at tight turns" if reverse else ""))
        s = Session(run_cfg, hub, mode, dur, dry_run or bool(body.get("dry_run")), video)
        state["session"] = s
        s.start()
        return jsonify({"ok": True})

    @app.post("/api/key")
    def key():
        k = str((request.get_json(force=True, silent=True) or {}).get("key", ""))
        if k:
            hub.push_key(k)
        return jsonify({"ok": True})

    @app.post("/api/pad")
    def pad():
        b = request.get_json(force=True, silent=True) or {}
        hub.set_pad(b.get("gas"), b.get("brake"), b.get("steer", 0))
        return jsonify({"ok": True})

    @app.post("/api/heartbeat")
    def heartbeat():
        hub.beat()
        return jsonify({"ok": True})

    @app.post("/api/open-folder")
    def open_run_folder():
        folder = Path(hub.run_folder) if hub.run_folder else root
        try:
            open_folder(folder.resolve())
        except Exception as e:      # noqa: BLE001
            return jsonify({"ok": False, "error": str(e)}), 500
        return jsonify({"ok": True})

    return app, hub


def serve(cfg: dict, board=None, port: int = 8000, dry_run: bool = False, video=None, open_browser: bool = True):
    import logging
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    app, hub = make_app(cfg, board, dry_run, video)
    print(f"\n  Amazing Race is running: http://localhost:{port}")
    print("  Keep this window open while driving. Closing it (or Ctrl+C) stops the car.\n")
    if open_browser:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    try:
        app.run(host="127.0.0.1", port=port, threaded=True, use_reloader=False)
    finally:
        hub.push_key("q")      # stop the car if it is connected
        time.sleep(0.3)
