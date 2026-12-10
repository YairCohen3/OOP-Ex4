"""Measure perception against the simulator's truth.

    python tools/perception_check.py --tracks 20 --seconds 20

For every frame where the real center line is in view: is the detected line on it?
    right - detected, and on average within 10% of the road width (at least `--tolerance`
            camera heights) of the true line
    wrong - detected, but farther than that
    none  - the line was in view, but nothing was detected
Frames where the real line is not in the camera's view (e.g. the car has drifted
off the line) are counted separately as "out of view": they are a driving problem,
not a perception problem.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from racer.camera import CameraModel  # noqa: E402
from racer.config import load_config  # noqa: E402
from racer.control import ControlParams, Controller  # noqa: E402
from racer.perception import Perception  # noqa: E402
from racer.sim.simulator import CarParams, Effects, Simulator  # noqa: E402
from racer.sim.track import random_track  # noqa: E402


def check(seed: int, seconds: float, tol: float, cfg: dict, style=None):
    cam = CameraModel.load(ROOT / cfg.get("sim", {}).get("camera_profile", "profiles/white_848.yaml"))
    rng = np.random.default_rng(seed + 7)
    track = random_track(seed, style)
    sim = Simulator(track, cam, CarParams.random(rng), Effects.random(rng), seed=seed,
                    camera_error=(float(rng.normal(0, 0.5)), float(rng.normal(0, 0.5))))
    per = Perception(cam, cfg.get("perception"))
    ctrl = Controller(ControlParams.from_dict(cfg.get("control")))
    counts = {"right": 0, "wrong": 0, "none": 0, "out_of_view": 0}
    errors = []
    while sim.t < seconds and not sim.exited:
        _, frame, _ = sim.read()
        view = per.process(frame)
        truth = sim.true_center(sim.frame_pose)
        u, v, ok = cam.ground_to_image(truth[:, 0], truth[:, 1])
        seen = ok & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height) & \
            (truth[:, 1] >= cam.bev.y_near) & (truth[:, 1] <= cam.bev.y_far - 2)
        if seen.sum() * 0.05 < 1.0:            # less than one camera height of line in view
            counts["out_of_view"] += 1
        elif view.center is None:
            counts["none"] += 1
        else:
            pts = view.center[::3]
            d = np.min(np.linalg.norm(pts[:, None, :] - truth[None, :, :], axis=2), axis=1)
            err = float(np.mean(d))
            errors.append(err)
            # within 10% of the road width (at least `tol`): close enough to steer by
            counts["right" if err <= max(tol, 0.1 * track.road_width) else "wrong"] += 1
        cmd = ctrl.step(view, 1 / sim.fps)
        sim.send(cmd.wheel, cmd.speed)
        sim.advance(1 / sim.fps)
    return track, counts, errors, sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, default=20)
    ap.add_argument("--first", type=int, default=1000, help="first track seed (held-out tracks start at 1000)")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--tolerance", type=float, default=0.3)
    ap.add_argument("--style", default=None)
    args = ap.parse_args()
    cfg = load_config()
    total = {"right": 0, "wrong": 0, "none": 0, "out_of_view": 0}
    for seed in range(args.first, args.first + args.tracks):
        track, c, errs, sim = check(seed, args.seconds, args.tolerance, cfg, args.style)
        n = max(c["right"] + c["wrong"] + c["none"], 1)
        for k in total:
            total[k] += c[k]
        print(f"track {seed} ({track.style:6s}, road {track.road_width:.1f}): "
              f"right {100*c['right']/n:5.1f}%  wrong {100*c['wrong']/n:5.1f}%  none {100*c['none']/n:5.1f}%"
              f"  (+{c['out_of_view']} frames out of view) | drove {sim.t:5.1f}s, laps {sim.laps}"
              + ("  LEFT TRACK" if sim.exited else ""))
    n = max(total["right"] + total["wrong"] + total["none"], 1)
    print(f"\nALL, line in view ({n} frames): right {100*total['right']/n:.1f}%  "
          f"wrong {100*total['wrong']/n:.1f}%  none {100*total['none']/n:.1f}%")
    print(f"Frames with the line out of view (a driving problem): {total['out_of_view']}")


if __name__ == "__main__":
    main()
