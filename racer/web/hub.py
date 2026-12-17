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
        self.frame_id = 0
        self.telemetry: dict = {"state": "idle"}
        self.keys = deque()
        self.events = deque(maxlen=200)
        self.jpeg_width = jpeg_width
        self.jpeg_quality = jpeg_quality
        self.heartbeat_timeout = heartbeat_timeout
        self.last_beat = 0.0             # the driver's page (not the phone)
        self.phone_seen = 0.0
        self.phones = {}                 # phone page id -> (its state, when it last said so)
        self.phone_state = "none"        # none / ready / recording / uploading / saved
        self.run_folder = None
        self.session = None              # the session settings (board, mode, duration)
        self.limits = {}                 # the car's steering angles and throttle cap
        self.t0 = time.time()

    # --- the car's loop -------------------------------------------------------------------
    def key(self) -> int:
        """The next key pressed in the browser (a key code), or 255 when none."""
        with self.lock:
            return self.keys.popleft() if self.keys else 255

    def stale(self) -> bool:
        """No heartbeat from the driver's page for a while (the page or the network is gone)."""
        return self.last_beat > 0 and time.monotonic() - self.last_beat > self.heartbeat_timeout

    def publish(self, overlay, telemetry: dict):
        h, w = overlay.shape[:2]
        if w > self.jpeg_width:
            overlay = cv2.resize(overlay, (self.jpeg_width, int(h * self.jpeg_width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        with self.lock:
            if ok:
                self.jpeg = buf.tobytes()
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
        with self.lock:
            if self.frame_id == last_id:
                self.lock.wait(timeout)
            return self.frame_id, self.jpeg

    def snapshot(self) -> dict:
        with self.lock:
            return {**self.telemetry, "phone": self.phone_state,
                    "phone_alive": time.monotonic() - self.phone_seen < 3.0, "phone_pages": len(self.phones),
                    "driver_alive": not self.stale() and self.last_beat > 0,
                    "folder": str(self.run_folder) if self.run_folder else None,
                    "session": self.session, "limits": self.limits, "events": list(self.events)[-12:]}
