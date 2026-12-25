"""Recording (SRS FR-6): original video, overlay video and a CSV with one row per frame."""
from __future__ import annotations

import csv
import queue
import threading
from datetime import datetime
from pathlib import Path

import cv2


class Recorder:
    def __init__(self, out_dir: str | Path, fps: float, name: str = "run", overlay_scale: float = 1.0):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder = Path(out_dir) / f"{stamp}_{name}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.fps = fps if fps and fps > 0 else 25.0
        # the overlay video at a smaller size (25 Dec.: encoding the two full-size videos took ~14 ms of CPU a
        # frame, beside the driving; the overlay is only for watching, the original stays full size for replays)
        self.overlay_scale = float(overlay_scale) if overlay_scale else 1.0
        self._orig = None
        self._over = None
        self._csv_file = open(self.folder / "commands.csv", "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._csv_file)
        # moved / turned / dt: the odometry of each frame, so a drive can be fitted afterwards
        # (tools/calibrate_car.py fit commands.csv)
        self._csv.writerow(["time", "frame", "wheel", "speed", "dt", "moved", "turned"])
        # the two videos are encoded on another thread: encoding took about a third of each frame's
        # time on the car's laptop, time the driving loop now keeps (17 December 2026). The frames
        # wait in a queue; if the encoder ever falls this far behind, a frame of the videos is
        # skipped (counted in `skipped`), never the driving
        self.skipped = 0
        self._q: queue.Queue = queue.Queue(maxsize=90)
        self._thread = threading.Thread(target=self._encode, name="recorder", daemon=True)
        self._thread.start()

    def _writer(self, name, frame):
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        return cv2.VideoWriter(str(self.folder / name), fourcc, self.fps, (w, h))

    def write(self, t: float, index: int, original, overlay, wheel: float, speed: float,
              dt: float | None = None, moved: float | None = None, turned: float | None = None):
        try:
            self._q.put_nowait((original, overlay))
        except queue.Full:
            self.skipped += 1
        num = lambda x, f: "" if x is None else format(x, f)  # noqa: E731
        self._csv.writerow([f"{t:.3f}", index, f"{wheel:.1f}", f"{speed:.1f}", num(dt, ".4f"),
                            num(moved, ".4f"), num(turned, ".5f")])

    def _encode(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            original, overlay = item
            if self.overlay_scale != 1.0:
                overlay = cv2.resize(overlay, None, fx=self.overlay_scale, fy=self.overlay_scale,
                                     interpolation=cv2.INTER_AREA)
            if self._orig is None:
                self._orig = self._writer("original.mp4", original)
                self._over = self._writer("overlay.mp4", overlay)
            self._orig.write(original)
            self._over.write(overlay)

    def close(self):
        self._q.put(None)                 # after the frames still waiting
        self._thread.join(timeout=30)
        if self._orig is not None:
            self._orig.release()
            self._over.release()
        self._csv_file.close()
