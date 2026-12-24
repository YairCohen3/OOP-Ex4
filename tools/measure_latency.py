"""How late the car's picture is (24 Dec. 2026): from a drive (manual is best, with many turns of the
wheel), the delay between a steering command and the picture starting to turn. Includes the car's own
reaction (servo and motor, about 0.2 s); the rest is the video's delay.

    python tools/measure_latency.py runs/<run folder>
"""
import csv, sys
from pathlib import Path
import cv2, numpy as np

run = Path(sys.argv[1])
rows = list(csv.DictReader(open(run / "commands.csv")))
T = np.array([float(r["time"]) for r in rows])
W = np.array([float(r["wheel"]) for r in rows])
S = np.array([float(r["speed"]) for r in rows])
cap = cv2.VideoCapture(str(run / "original.mp4"))
prev, dx = None, []
while len(dx) < len(T):
    ok, im = cap.read()
    if not ok:
        break
    g = cv2.cvtColor(cv2.resize(im, (320, 180)), cv2.COLOR_BGR2GRAY)[10:90].astype(np.float32)   # the room: far away
    dx.append(0.0 if prev is None else cv2.phaseCorrelate(prev, g)[0][0])
    prev = g
n = len(dx)
T, W, S = T[:n], W[:n], S[:n]
yaw = np.clip(np.array(dx) / np.maximum(np.diff(T, prepend=T[0]), 1e-3), -400, 400)
t = np.arange(T[0], T[-1], 0.05)
w = np.interp(t, T, (W - 50) * (S != 0)); w -= w.mean()
y = np.interp(t, T, yaw); y -= y.mean()
if np.std(w) < 1e-6:
    sys.exit("The wheel never turned while driving: nothing to measure.")
r = [(abs(np.corrcoef(w[: len(w) - k], y[k:])[0, 1]), k * 0.05) for k in range(0, 60)]
c, lag = max(r)
print(f"steering to picture: {lag:.2f} s (correlation {c:.2f}; the car's own reaction is about 0.2 s of it)")
