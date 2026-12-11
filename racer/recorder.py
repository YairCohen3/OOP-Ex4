"""Recording (SRS FR-6): original video, overlay video and a CSV with one row per frame."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import cv2


class Recorder:
    def __init__(self, out_dir: str | Path, fps: float, name: str = "run"):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder = Path(out_dir) / f"{stamp}_{name}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.fps = fps if fps and fps > 0 else 25.0
        self._orig = None
        self._over = None
        self._csv_file = open(self.folder / "commands.csv", "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._csv_file)
        # moved / turned / dt: the odometry of each frame, so a drive can be fitted afterwards
        # (tools/calibrate_car.py fit commands.csv)
        self._csv.writerow(["time", "frame", "wheel", "speed", "dt", "moved", "turned"])

    def _writer(self, name, frame):
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        return cv2.VideoWriter(str(self.folder / name), fourcc, self.fps, (w, h))

    def write(self, t: float, index: int, original, overlay, wheel: float, speed: float,
              dt: float | None = None, moved: float | None = None, turned: float | None = None):
        if self._orig is None:
            self._orig = self._writer("original.mp4", original)
            self._over = self._writer("overlay.mp4", overlay)
        self._orig.write(original)
        self._over.write(overlay)
        num = lambda x, f: "" if x is None else format(x, f)  # noqa: E731
        self._csv.writerow([f"{t:.3f}", index, f"{wheel:.1f}", f"{speed:.1f}", num(dt, ".4f"),
                            num(moved, ".4f"), num(turned, ".5f")])

    def close(self):
        if self._orig is not None:
            self._orig.release()
            self._over.release()
        self._csv_file.close()
