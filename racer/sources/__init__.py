"""Video sources (SRS FR-1). Every source gives frames the same way.

    src = VideoFileSource("samples/white_4.mp4")
    ok, frame, t = src.read()     # t = seconds since the start
    src.fps, src.size, src.close()
"""
from __future__ import annotations

import time

import cv2


class VideoFileSource:
    """A recorded video file (Video mode). Time comes from the frame number."""

    def __init__(self, path: str):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 <= fps <= 120 else 25.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.index = -1
        self.live = False

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return False, None, None
        self.index += 1
        return True, frame, self.index / self.fps

    def close(self):
        self.cap.release()


class RtspSource:
    """The real car's camera stream (Real car mode). Time comes from the clock."""

    def __init__(self, url: str):
        self.url = url
        self.cap = cv2.VideoCapture(url)
        if not self.cap.isOpened():
            raise ConnectionError(f"Cannot open the car's video stream: {url}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the newest frame
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 <= fps <= 120 else 25.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.index = -1
        self.t0 = time.monotonic()
        self.live = True

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return False, None, None
        self.index += 1
        return True, frame, time.monotonic() - self.t0

    def close(self):
        self.cap.release()
