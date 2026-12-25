"""Try the car's UDP video (25 Dec.): python tools/probe_udp.py
Connect to the car's WiFi first. Prints the codec, the size and the frames per second over 5 s, and
saves one picture as udp_frame.jpg. Needs PyAV: pip install av"""
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from racer.sources.udp import UdpSource  # noqa: E402

src = UdpSource()
print(f"UDP video: {src.codec}, {src.size[0]}x{src.size[1]}")
n, t0, frame = 0, time.monotonic(), None
while time.monotonic() - t0 < 5.0:
    ok, frame, _ = src.read()
    n += int(src.is_new)
    time.sleep(0.005)
print(f"{n / 5.0:.1f} frames a second, {src.lost} came incomplete")
if frame is not None:
    cv2.imwrite("udp_frame.jpg", frame)
    print("saved udp_frame.jpg")
src.close()
