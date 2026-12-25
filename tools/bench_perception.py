"""How fast is this computer at the driving's picture work, alone (no car, no other threads)?
    py tools/bench_perception.py runs\\<a run>\\original.mp4
Prints milliseconds per frame for perception + control. On a run, telemetry.jsonl's proc_ms is the same
work while driving: much more there means the other threads (video, recording, web page) slow it;
the same here means the computer itself is slow (on battery? Windows power mode?)."""
import sys, io, contextlib, time
sys.path.insert(0, ".")
import cv2, numpy as np
from racer.config import load_config, apply_board, load_profile
from racer.perception.perception import Perception
from racer.control.lap_map import make_controller

with contextlib.redirect_stdout(io.StringIO()):
    cfg = apply_board(load_config(None), "pink_lanes")
for k, v in list(cfg["control"].items()):
    if k.endswith("_udp"):
        cfg["control"][k[:-4]] = v
cap = cv2.VideoCapture(sys.argv[1])
frames = []
while len(frames) < 300:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
h, w = frames[0].shape[:2]
cam = load_profile(cfg.get("camera_profile", "auto"), w, h)
if cfg["car"].get("bev_px_per_unit"):
    cam.bev.px_per_unit = float(cfg["car"]["bev_px_per_unit"])
per = Perception(cam, cfg.get("perception"))
ctl = make_controller(cfg["control"])
times = []
for f in frames:
    t = time.perf_counter()
    view = per.process(f, 0.045, hint=ctl.motion_hint(0.045))
    ctl.step(view, 0.045)
    times.append(time.perf_counter() - t)
ms = 1000 * np.array(times[20:])
print(f"{len(ms)} frames: perception + control {np.median(ms):.1f} ms a frame (90%: {np.percentile(ms, 90):.1f} ms)"
      f" -> at most {1000 / np.median(ms):.0f} decisions a second")
