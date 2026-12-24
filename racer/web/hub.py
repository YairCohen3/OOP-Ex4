"""What the car's loop and the web pages share (web app): the latest picture, the telemetry, the
keys pressed in the browser, the browsers' heartbeats, and a log of what happened."""
from __future__ import annotations

import json
import threading
import time
from collections import deque

import cv2


class Hub:
    def __init__(self, jpeg_width: int = 960, jpeg_quality: int = 72, heartbeat_timeout: float = 1.5):
        self.lock = threading.Condition()
        self.jpeg = None                 # the overlay picture, JPEG bytes
        self.frame = None                # ...and as it came from the driving loop
        self._jpeg_id = -1
        self.frame_id = 0
        self.telemetry: dict = {"state": "idle"}
        self.keys = deque()
        self.pad = {"gas": False, "brake": False, "steer": 0.0, "t": 0.0}   # game-style manual keys held
        self.events = deque(maxlen=200)
        self.jpeg_width = jpeg_width
        self.jpeg_quality = jpeg_quality
        self.heartbeat_timeout = heartbeat_timeout
        self.last_beat = 0.0             # the page's last heartbeat
        self.run_folder = None
        self.session = None              # the session settings (board, mode, duration)
        self.limits = {}                 # the car's steering angles and throttle cap
        self.t0 = time.time()

    # --- the car's loop -------------------------------------------------------------------
    def key(self) -> int:
        """The next key pressed in the browser (a key code), or 255 when none."""
        with self.lock:
            return self.keys.popleft() if self.keys else 255

    def pad_state(self):
        """The manual keys held in the browser: (gas, brake, steer -1..1). Nothing held when the page
        has not said for 0.5 s (a lost network must not leave the gas on)."""
        with self.lock:
            p = dict(self.pad)
        if time.monotonic() - p["t"] > 0.5:
            return False, False, 0.0
        return p["gas"], p["brake"], p["steer"]

    def set_pad(self, gas, brake, steer):
        with self.lock:
            self.pad = {"gas": bool(gas), "brake": bool(brake), "steer": max(-1.0, min(1.0, float(steer or 0))),
                        "t": time.monotonic()}

    def stale(self) -> bool:
        """No heartbeat from the driver's page for a while (the page or the network is gone)."""
        return self.last_beat > 0 and time.monotonic() - self.last_beat > self.heartbeat_timeout

    def publish(self, overlay, telemetry: dict):
        # the picture is kept as it is: it is made into a JPEG on the web server's thread, only
        # when a page asks for it (not in the driving loop)
        with self.lock:
            self.frame = overlay
            self.frame_id += 1
            self.telemetry = {**telemetry, "server_time": time.time()}
            folder = self.run_folder
            self.lock.notify_all()
        if folder is not None:      # every frame's numbers, for learning from the phone's video later
            try:
                with open(folder / "telemetry.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(self.telemetry, default=str) + "\n")
            except OSError:
                pass

    def started(self, folder):
        with self.lock:
            self.run_folder = folder
        self.event("run folder", str(folder))

    def event(self, kind: str, text: str = ""):
        e = {"t": round(time.time() - self.t0, 2), "time": time.time(), "kind": kind, "text": text}
        with self.lock:
            self.events.append(e)
            folder = self.run_folder
            self.lock.notify_all()
        if folder is not None:
            try:
                with open(folder / "events.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(e) + "\n")
            except OSError:
                pass

    # --- the web pages --------------------------------------------------------------------
    def push_key(self, ch: str):
        code = {"space": 32, "esc": 27}.get(ch, ord(ch[0].lower()) if ch else 255)
        with self.lock:
            self.keys.append(code)

    def beat(self):
        self.last_beat = time.monotonic()

    def wait_frame(self, last_id: int, timeout: float = 1.0):
        """The newest picture as a JPEG (made once per picture, whoever asks)."""
        with self.lock:
            if self.frame_id == last_id:
                self.lock.wait(timeout)
            fid, frame = self.frame_id, self.frame
            if fid == self._jpeg_id:
                return fid, self.jpeg
        if frame is None:
            return fid, None
        h, w = frame.shape[:2]
        if w > self.jpeg_width:
            frame = cv2.resize(frame, (self.jpeg_width, int(h * self.jpeg_width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        with self.lock:
            if ok:
                self.jpeg, self._jpeg_id = buf.tobytes(), fid
            return fid, self.jpeg

    def snapshot(self) -> dict:
        with self.lock:
            return {**self.telemetry,
                    "driver_alive": not self.stale() and self.last_beat > 0,
                    "folder": str(self.run_folder) if self.run_folder else None,
                    "session": self.session, "limits": self.limits, "events": list(self.events)[-12:]}
