"""Check a driver on a recorded drive, without the car (24 Dec. 2026).

Runs the perception and the controller of a board's settings on every frame of a recorded drive (best: a
manual one, driven by a person along the road) and compares the controller's steering with the person's.
The controller is told what was really sent (the person's commands), so its picture of where the car is
going is the real one. Writes a video: the driver's view, its wheel against the person's, where the
road's middle came from (dashes / walls / none).

    python tools/replay_check.py runs/<run folder> [board] [out.mp4]
"""
import contextlib, csv, io, sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from racer.config import apply_board, load_config, load_profile      # noqa: E402
from racer.control.lap_map import make_controller                    # noqa: E402
from racer.overlay import draw_overlay                               # noqa: E402
from racer.perception import Perception                              # noqa: E402

run = Path(sys.argv[1])
board = sys.argv[2] if len(sys.argv) > 2 else "pink_dashes"
out_path = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
DUMP = tuple(float(v) for v in sys.argv[4].split(",")) if len(sys.argv) > 4 else None
with contextlib.redirect_stdout(io.StringIO()):
    cfg = apply_board(load_config(None), board)
    for _k, _v in list(cfg.get("control", {}).items()):
        if _k.endswith("_udp") and __import__("os").environ.get("UDP"): cfg["control"][_k[:-4]] = _v
rows = list(csv.DictReader(open(run / "commands.csv")))
cap = cv2.VideoCapture(str(run / "original.mp4"))
W, H = int(cap.get(3)), int(cap.get(4))
cam = load_profile(cfg.get("camera_profile", "auto"), W, H)
per = Perception(cam, cfg.get("perception"))
ctl = make_controller(cfg.get("control"))
base = getattr(ctl, "base", ctl)
vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 15, (960, 540)) if out_path else None

src, agree, strong, wheels, human = Counter(), 0, 0, [], []
times, srcs = [], []
prev_t = None
for i, r in enumerate(rows):
    ok, frame = cap.read()
    if not ok:
        break
    t = float(r["time"])
    dt = 0.08 if prev_t is None else max(min(t - prev_t, 0.3), 0.02)
    prev_t = t
    hw, hs = float(r["wheel"]), float(r["speed"])
    view = per.process(frame, dt, hint=ctl.motion_hint(dt))
    base.floor_stopped = False      # a stop at the border waits for G on the car: here, go on judging
    cmd = ctl.step(view, dt)
    # what was really sent: the person's commands (the controller's model of the car's motion)
    # (its own wheel is left alone: it moves at a limited rate, and set to the person's it would only follow it)
    if base.wheel_history:
        base.wheel_history[-1] = hw
    if base.speed_history:
        base.speed_history[-1] = hs
    if hs <= 0:
        continue
    if DUMP and DUMP[0] <= t <= DUMP[1] and i % 4 == 0:
        print(f'    {t:.1f} driver {cmd.wheel:.0f} sent {hw:.0f} middle {view.source} {cmd.limit}')
    src[view.source] += 1
    wheels.append(cmd.wheel)
    human.append(hw)
    times.append(t)
    srcs.append(view.source)
    if abs(hw - 50) >= 30:
        strong += 1
        agree += int(np.sign(cmd.wheel - 50) == np.sign(hw - 50) and abs(cmd.wheel - 50) >= 10)
    if vw is not None:
        over = draw_overlay(frame, cam, view, cmd)
        over = cv2.resize(over, (960, 540))
        for k, (val, col, name) in enumerate(((cmd.wheel, (0, 255, 255), "driver"), (hw, (255, 255, 255), "person"))):
            y = 470 + 30 * k
            cv2.rectangle(over, (330, y), (630, y + 18), (60, 60, 60), -1)
            x = int(330 + 3 * val)
            cv2.rectangle(over, (min(x, 480), y), (max(x, 480), y + 18), col, -1)
            cv2.putText(over, f"{name} {val:.0f}", (640, y + 15), 0, 0.55, col, 2)
        cv2.putText(over, f"t {t:.1f}  middle: {view.source}  {cmd.limit}", (10, 30), 0, 0.7, (0, 255, 255), 2)
        vw.write(over)
if vw is not None:
    vw.release()
n = sum(src.values())
w, h_ = np.array(wheels), np.array(human)
print(f"{run.name} with {board}: {n} frames driving")
print("  road's middle from: " + ", ".join(f"{k} {100 * v / max(n, 1):.0f}%" for k, v in src.most_common()))
if strong:
    print(f"  where the person steered hard: the driver steered the same way {100 * agree / strong:.0f}% ({strong} frames)")
if len(w) > 10:
    print(f"  wheel correlation with the person: {np.corrcoef(w, h_)[0, 1]:.2f}")
    print(f"  wheel jerkiness (mean change per frame, %): driver {np.mean(np.abs(np.diff(w))):.1f}")

if len(w) > 10:
    T = np.array(times)
    # timing: the person also sees the picture late, and presses keys after seeing
    best = max(((np.corrcoef(w[: len(w) - k], h_[k:])[0, 1], k) for k in range(0, 15)), key=lambda a: a[0])
    print(f"  best match when the person is {best[1]} frames later: correlation {best[0]:.2f}")
    # where they steer opposite ways (both clearly): stretches to look at
    opp = (np.sign(w - 50) * np.sign(h_ - 50) < 0) & (np.abs(w - 50) >= 20) & (np.abs(h_ - 50) >= 30)
    spans, i = [], 0
    while i < len(opp):
        if opp[i]:
            j = i
            while j + 1 < len(opp) and (opp[j + 1] or (j + 2 < len(opp) and opp[j + 2])):
                j += 1
            if T[j] - T[i] >= 0.4:
                spans.append((T[i], T[j], Counter(srcs[i:j + 1]).most_common(1)[0][0]))
            i = j + 1
        else:
            i += 1
    print("  steering opposite ways (s, middle from): " + ", ".join(f"{a:.1f}-{b:.1f} {s}" for a, b, s in spans))
