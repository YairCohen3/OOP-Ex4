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
    """The real car's camera stream over RTSP (Real car mode), as in the course's starting point
    (cv2.VideoCapture on rtsp://172.16.11.1/live/ch00_1, buffer of 1 frame).

    A reader thread takes every frame as it arrives and keeps only the newest, so the control
    loop never works on an old frame that waited in a queue. read() returns the newest frame and
    whether it is new since the last read (`is_new`); `frame_time` is when it was taken: the
    stream's own timestamp when it gives one, otherwise its arrival time (D41: time between
    frames is what speed is measured over).
    """

    # 24 Dec. 2026: measured on a manual drive, the picture showed a turn of the wheel 0.95 s later
    # (the car itself reacts in about 0.2 s): FFmpeg's own buffering. Low-delay reading, as for
    # live video: no input buffer, no reordering queue, no waiting to analyse the stream
    LOW_DELAY = "fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0|probesize;32768|analyzeduration;0"

    def __init__(self, url: str, open_timeout: float = 10.0, options: str | None = LOW_DELAY):
        import os
        import threading
        self.url = url
        self.cap = None
        if options:
            old = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options
            try:
                self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            finally:
                if old is None:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                else:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = old
            if not self.cap.isOpened():
                print("The low-delay video options did not open the stream: trying without them.")
                self.cap = None
        if self.cap is None:
            self.cap = cv2.VideoCapture(url)
        if not self.cap.isOpened():
            raise ConnectionError(f"Cannot open the car's video stream: {url}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the newest frame
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 <= fps <= 120 else 20.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.index = -1
        self.t0 = time.monotonic()
        self.live = True
        self.is_new = False
        self.frame_time = None
        self.last_arrival = None          # monotonic time the newest frame arrived
        self.lost = 0                     # frames the stream skipped (by its timestamps)
        self._latest = None               # (seq, frame, frame_time, arrival)
        self._seq_read = -1
        self._lock = threading.Lock()
        self._running = True
        self._pts0 = None
        self._thread = threading.Thread(target=self._reader, name="rtsp-reader", daemon=True)
        self._thread.start()
        t_end = time.monotonic() + open_timeout
        while self._latest is None and time.monotonic() < t_end and self._running:
            time.sleep(0.01)
        if self._latest is None:
            self.close()
            raise ConnectionError(f"No video from the car's stream within {open_timeout:.0f} s: {url}")

    def _reader(self):
        seq = 0
        while self._running:
            ok, frame = self.cap.read()
            now = time.monotonic()
            if not ok:
                self._running = False
                break
            pts = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            if pts and pts > 0:               # the stream's own timestamp: when it was taken
                if self._pts0 is None:
                    self._pts0 = (pts / 1000.0, now - self.t0)
                t = self._pts0[1] + pts / 1000.0 - self._pts0[0]
            else:
                t = now - self.t0
            with self._lock:
                self._latest = (seq, frame, t, now)
            seq += 1

    def read(self):
        with self._lock:
            latest = self._latest
        if latest is None:
            return False, None, None
        seq, frame, t, arrival = latest
        self.is_new = seq != self._seq_read
        if self.is_new:
            if self._seq_read >= 0 and seq > self._seq_read + 1:
                self.lost += seq - self._seq_read - 1      # frames the loop never saw
            self._seq_read = seq
            self.index += 1
            self.frame_time = t
            self.last_arrival = arrival
        return True, frame, t

    @property
    def alive(self) -> bool:
        return self._running

    def close(self):
        self._running = False
        if getattr(self, "_thread", None) is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()
