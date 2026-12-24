"""Which video streams the car's camera offers (24 Dec. 2026): the main one (ch00_1, 1280x720) showed
a turn of the wheel 0.95 s late; a smaller second stream, if the camera has one, may come sooner.

    python tools/probe_stream.py
"""
import time, cv2

URLS = ["rtsp://172.16.11.1/live/ch00_1", "rtsp://172.16.11.1/live/ch01_1", "rtsp://172.16.11.1/live/ch00_0",
        "rtsp://172.16.11.1/live/ch01_0", "rtsp://172.16.11.1/live/ch02_1"]
for url in URLS:
    t0 = time.monotonic()
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        print(f"{url}: no stream")
        continue
    n, t_first = 0, None
    while time.monotonic() - t0 < 6 and n < 60:
        ok, f = cap.read()
        if not ok:
            break
        if t_first is None:
            t_first = time.monotonic()
        n += 1
    rate = (n - 1) / (time.monotonic() - t_first) if n > 1 else 0
    print(f"{url}: {int(cap.get(3))}x{int(cap.get(4))}, {rate:.1f} pictures a second")
    cap.release()
