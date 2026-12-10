"""Measure perception against the simulator's truth.

    python tools/perception_check.py --tracks 20 --seconds 20

For every frame where the real center line is in view: is the detected line on it?
And how much of the line that is in view was found ("coverage": the detected length over the
length of the real line in view, up to the perception range) - a short line means a short
planning horizon, which matters most in tight turns.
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


def _length(pts: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0


def _ideal_command(sim):
    """Steer along the true line (a car that can turn sharply): frames from on the track."""
    truth = sim.true_center()
    target = truth[min(40, len(truth) - 1)]
    tx, ty = target[0], target[1] + sim.car.camera_ahead
    steer = np.arctan2(2 * sim.car.wheelbase * np.sin(np.arctan2(tx, ty)), np.hypot(tx, ty))
    side = sim.car.max_steer_right_deg if steer >= 0 else sim.car.max_steer_left_deg
    return 50 + 50 * np.clip(steer / np.radians(side), -1, 1), 45.0


def check(seed: int, seconds: float, tol: float, cfg: dict, style=None, track=None, ideal=False):
    cam = CameraModel.load(ROOT / cfg.get("sim", {}).get("camera_profile", "profiles/car_1280.yaml"))
    rng = np.random.default_rng(seed + 7)
    track = track or random_track(seed, style)
    car = CarParams.random(rng)
    if ideal:
        car.max_steer_left_deg = car.max_steer_right_deg = 40.0
    sim = Simulator(track, cam, car, Effects.random(rng), seed=seed,
                    camera_error=(float(rng.normal(0, 0.5)), float(rng.normal(0, 0.5))))
    per = Perception(cam, cfg.get("perception"))
    ctrl = Controller(ControlParams.from_dict(cfg.get("control")))
    counts = {"right": 0, "wrong": 0, "none": 0, "out_of_view": 0}
    errors, coverage = [], []
    max_range = per.max_range
    while sim.t < seconds and not sim.lost:
        _, frame, _ = sim.read()
        view = per.process(frame)
        truth = sim.true_center(sim.frame_pose)
        u, v, ok = cam.ground_to_image(truth[:, 0], truth[:, 1])
        seen = ok & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height) & \
            (truth[:, 1] >= cam.bev.y_near) & (truth[:, 1] <= max_range)
        # the stretch in view, from where the line first comes into view until it leaves it
        first = np.argmax(seen) if seen.any() else 0
        last = first + (np.argmin(seen[first:]) if not seen[first:].all() else len(seen) - first)
        in_view = _length(truth[first:last])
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
            good = err <= max(tol, 0.1 * track.road_width)
            counts["right" if good else "wrong"] += 1
            if good and in_view > 1.0:
                coverage.append(min(1.0, _length(view.center) / in_view))
        cmd = ctrl.step(view, 1 / sim.fps)
        if ideal:
            sim.send(*_ideal_command(sim))
        else:
            sim.send(cmd.wheel, cmd.speed)
        sim.advance(1 / sim.fps)
    if not coverage and counts["none"]:
        coverage = [0.0]
    return track, counts, errors, sim, coverage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, default=20)
    ap.add_argument("--first", type=int, default=1000, help="first track seed (held-out tracks start at 1000)")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--tolerance", type=float, default=0.3)
    ap.add_argument("--style", default=None)
    ap.add_argument("--boards", action="store_true",
                    help="the real boards in tracks/ (both directions, 3 cars each) instead of random tracks")
    ap.add_argument("--ideal", action="store_true",
                    help="drive along the true line (frames from on the track: perception alone)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override perception settings, e.g. max_turn_deg=50")
    args = ap.parse_args()
    cfg = load_config()
    for kv in args.set:
        k, v = kv.split("=")
        cfg.setdefault("perception", {})[k] = float(v)
    total = {"right": 0, "wrong": 0, "none": 0, "out_of_view": 0}
    all_cov = []
    if args.boards:
        from racer.sim.real_mat import load_track
        runs = []
        for path in sorted((ROOT / "tracks").glob("*.yaml")):
            base = load_track(path)
            for tr in (base, base.reversed()):
                runs += [(seed, tr) for seed in range(args.first, args.first + 3)]
    else:
        runs = [(seed, None) for seed in range(args.first, args.first + args.tracks)]
    for seed, tr in runs:
        track, c, errs, sim, cov = check(seed, args.seconds, args.tolerance, cfg, args.style, tr, args.ideal)
        all_cov += cov
        n = max(c["right"] + c["wrong"] + c["none"], 1)
        for k in total:
            total[k] += c[k]
        print(f"{track.name:16s} car {seed} ({track.style:6s}, road {track.road_width:.1f}): "
              f"right {100*c['right']/n:5.1f}%  wrong {100*c['wrong']/n:5.1f}%  none {100*c['none']/n:5.1f}%"
              f"  coverage {100*np.mean(cov) if cov else 0:5.1f}%"
              f"  (+{c['out_of_view']} frames out of view) | drove {sim.t:5.1f}s, laps {sim.laps}, exits {sim.exits}")
    n = max(total["right"] + total["wrong"] + total["none"], 1)
    print(f"\nALL, line in view ({n} frames): right {100*total['right']/n:.1f}%  "
          f"wrong {100*total['wrong']/n:.1f}%  none {100*total['none']/n:.1f}%")
    print(f"Coverage (found / in view, when right): mean {100*np.mean(all_cov):.1f}%, "
          f"frames under 50%: {100*np.mean(np.array(all_cov) < 0.5):.1f}%")
    print(f"Frames with the line out of view (a driving problem): {total['out_of_view']}")


if __name__ == "__main__":
    main()
