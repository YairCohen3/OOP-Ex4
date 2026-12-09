"""Create a camera profile for a car (perception_design.md, "Camera profiles and calibration").

    python tools/calibrate.py samples/white_4.mp4 --name my_car

1. Move the slider to a frame where the road is STRAIGHT ahead.
2. Press L, then click 3-6 points along the LEFT edge line.
3. Press R, then click 3-6 points along the RIGHT edge line.
4. Press D, then click the centers of 4 or more CONSECUTIVE dashes.
5. Press F to fit. A bird's-eye view opens: edge lines should be straight and
   parallel, and the dashes evenly spaced. If not, press C and mark again.
6. Press S to save the profile to profiles/<name>.yaml.   Q quits.

Optional: --hfov sets the camera's horizontal field of view (default 100).
Once the real car is here, its field of view and lens distortion can be measured
with a printed checkerboard (racer.calibration.intrinsics_from_checkerboard).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from racer.calibration import fit_camera, floor_scale  # noqa: E402
from racer.camera import BevSpec  # noqa: E402

COLORS = {"left": (255, 80, 80), "right": (80, 220, 80), "dash": (0, 0, 255)}
KEYS = {ord("l"): "left", ord("r"): "right", ord("d"): "dash"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--name", default="my_car")
    ap.add_argument("--hfov", type=float, default=100.0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"Cannot read {args.video}")
    h, w = frame.shape[:2]
    state = {"mode": "left", "points": {"left": [], "right": [], "dash": []}, "frame": frame, "cam": None}
    view_scale = min(1.0, 1280 / w)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["points"][state["mode"]].append((x / view_scale, y / view_scale))

    def on_slider(pos):
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok2, f = cap.read()
        if ok2:
            state["frame"] = f

    win = "Calibrate: L / R / D to mark, F fit, S save, C clear, Q quit"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    cv2.createTrackbar("frame", win, 0, max(total - 1, 1), on_slider)

    while True:
        img = state["frame"].copy()
        for kind, pts in state["points"].items():
            for x, y in pts:
                cv2.circle(img, (int(x), int(y)), max(3, w // 200), COLORS[kind], -1)
        cv2.putText(img, f"marking: {state['mode']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    COLORS[state["mode"]], 2)
        cv2.imshow(win, cv2.resize(img, None, fx=view_scale, fy=view_scale))
        key = cv2.waitKey(30) & 0xFF
        if key in KEYS:
            state["mode"] = KEYS[key]
        elif key == ord("c"):
            state["points"] = {"left": [], "right": [], "dash": []}
            state["cam"] = None
        elif key == ord("f"):
            p = state["points"]
            try:
                cam, rms = fit_camera(w, h, p["left"], p["right"], p["dash"], name=args.name,
                                      hfov_deg=args.hfov,
                                      bev=BevSpec(x_half=6.0, y_near=1.0, y_far=14.0, px_per_unit=30.0))
            except ValueError as e:
                print(e)
                continue
            state["cam"] = cam
            info = floor_scale(cam, p["left"], p["right"], p["dash"])
            print(f"fit error {rms:.4f}  tilt {cam.pitch_deg:.1f} deg  roll {cam.roll_deg:.1f} deg  "
                  f"distortion {cam.k1:.3f}  road width {info['road_width']:.2f}  "
                  f"dash spacing {info['dash_period']:.2f} (camera heights)")
            mx, my = cam.bev_maps()
            cv2.imshow("bird's-eye view", cv2.remap(state["frame"], mx, my, cv2.INTER_LINEAR))
        elif key == ord("s"):
            if state["cam"] is None:
                print("Press F to fit first.")
                continue
            out = ROOT / "profiles" / f"{args.name}.yaml"
            state["cam"].save(out)
            print(f"Saved {out}")
        elif key in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
