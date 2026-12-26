"""Count laps in a video filmed from above (phone on a stand, board in view, camera still).

    python tools/count_laps.py races/2026-12-26_pink/topdown.mp4

How: the car is whatever moves (each frame minus the median frame). A lap ends each time the car
comes back near the place it started from, after it has been far away. Prints the lap times and the
laps per minute.
"""
import sys

import cv2
import numpy as np


def track(video, step=3):
    """The car's position in every `step`-th frame (None where it is not found) and the times."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, times, i = [], [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
            times.append(i / fps)
        i += 1
    if not frames:
        raise SystemExit(f"cannot read {video}")
    frames = np.array(frames)
    background = np.median(frames[::10], axis=0).astype(np.uint8)
    size = max(frames.shape[1:])
    pos = []
    for g in frames:
        _, m = cv2.threshold(cv2.absdiff(g, background), 40, 255, cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, _, stats, centers = cv2.connectedComponentsWithStats(m)
        if n > 1:
            k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            if stats[k, cv2.CC_STAT_AREA] > (size / 100) ** 2:
                pos.append(centers[k])
                continue
        pos.append(None)
    return pos, np.array(times), size


def count_laps(pos, times, size):
    found = [(t, p) for t, p in zip(times, pos) if p is not None]
    if len(found) < 10:
        raise SystemExit("the car was not found in the video")
    # where it starts: the first moment it keeps moving smoothly for a second (no jumps, no standing)
    pts = np.array([p for _, p in found]); ts = np.array([t for t, _ in found])
    step = np.r_[np.linalg.norm(np.diff(pts, axis=0), axis=1), 0.0]
    moving = (step > size / 400) & (step < size / 15)
    k = next((i for i in range(len(moving) - 10) if moving[i:i + 10].all()), 0)
    start_t, start = ts[k], pts[k]
    found = found[k:]
    near, far = size / 20, size / 5
    laps, away = [start_t], False
    for t, p in found:
        d = np.linalg.norm(p - start)
        if d > far:
            away = True
        elif d < near and away and t - laps[-1] > 3.0:
            laps.append(t)
            away = False
    return laps, found[-1][0]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    pos, times, size = track(sys.argv[1])
    laps, end = count_laps(pos, times, size)
    lap_times = np.diff(laps)
    print(f"{len(lap_times)} full laps: " + ", ".join(f"{x:.1f} s" for x in lap_times))
    if len(lap_times):
        print(f"average lap {lap_times.mean():.1f} s = {60.0 / lap_times.mean():.2f} laps per minute")
    return 0


if __name__ == "__main__":
    sys.exit(main())
