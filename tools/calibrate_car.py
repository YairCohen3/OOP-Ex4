"""Measure the car's own numbers with a calibration drive (FR-13.2, D42).

    python tools/calibrate_car.py sim                 try it on simulated cars whose numbers are known
    python tools/calibrate_car.py sim --full          the same, with the full simulator (real perception)
    python tools/calibrate_car.py fit LOG.csv         fit a logged drive of the real car

The drive: the car follows the line with its normal steering while the throttle runs a fixed
test schedule (racer/car_calibration.py). From the logged motion it fits: speed per Speed %,
the dead zone, how fast the car speeds up and slows down, the total delay, the tightest turn
to each side and the straight-ahead Wheel %. The result is printed as config.yaml settings.

The log of a real drive is a CSV with the columns t (or time), dt, wheel, speed, moved, turned,
one row per frame (moved/turned empty where the odometry could not tell): every recorded run's
commands.csv has them.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from racer.car_calibration import SCHEDULE, CalibrationDrive, LogRow, fit, settings_from  # noqa: E402
from racer.config import load_config  # noqa: E402


def truth_of(car) -> dict:
    """The simulated car's true numbers, in the fitted quantities' terms."""
    from racer.sim.simulator import M_PER_UNIT
    from racer.sim.vehicle import G, Vehicle
    out = {"delay_video": round(car.latency + car.latency_jitter, 3),
           "kmax_right": round(math.tan(math.radians(car.max_steer_right_deg)) / car.wheelbase, 4),
           "kmax_left": round(math.tan(math.radians(car.max_steer_left_deg)) / car.wheelbase, 4)}
    if car.model == "dynamic":
        veh = Vehicle(car.vehicle())
        p = veh.p
        res = p.rolling * p.mass * G / veh.f_stall          # resistance as a share of the stall force
        b = p.battery
        dz = p.dead_zone
        # steady: v = v0 (u_eff b - res), u_eff = (u - dz) / (1 - dz)
        g = veh.v0 * b / (1 - dz) / 100 / M_PER_UNIT        # camera heights / s per Speed %
        u0 = 100 * (dz + (1 - dz) * res / b)
        out.update({"speed_gain": round(g, 4), "dead_zone_pct": round(u0, 1),
                    "top_speed": round(g * (100 - u0), 2), "tau_motor": car.speed_tau,
                    "straight_wheel_pct": round(50 - 50 * car.steer_trim_deg /
                                                (car.max_steer_left_deg if car.steer_trim_deg > 0 else
                                                 car.max_steer_right_deg), 1)})
    return out


def drive_sim(args):
    seed, full, track_name = args
    from racer.camera import CameraModel
    from racer.control.controller import Controller, ControlParams
    from racer.perception.perception import Perception
    from racer.pipeline import _resolve
    from racer.sim.fast import TICK, FastPerception
    from racer.sim.real_mat import load_track
    from racer.sim.simulator import CarParams, Effects, Simulator

    cfg = load_config()
    track = load_track(ROOT / "tracks" / f"{track_name}.yaml")
    cam = CameraModel.load(_resolve(cfg["sim"]["camera_profile"]))
    rng = np.random.default_rng(seed + 7)
    car, fx = CarParams.random(rng), Effects.random(rng)
    cam_err = (float(rng.normal(0, 0.5)), float(rng.normal(0, 0.5)))
    sim = Simulator(track, cam, car, fx, seed=seed, camera_error=cam_err, render=full)
    per = Perception(cam, cfg["perception"]) if full else FastPerception(cam, track, cfg["perception"], seed=seed)
    drive = CalibrationDrive(Controller(ControlParams.from_dict(cfg["control"])))
    last = None
    while sim.t < drive.duration:
        ok, frame, _ = sim.read()
        if sim.frame_is_new:
            dt = sim.frame_time - last if last is not None else 1.0 / sim.fps
            last = sim.frame_time
            view = per.process(frame, dt) if full else per.process(sim)
            cmd = drive.step(view, max(dt, 1e-3), sim.frame_time)
            sim.send(cmd.wheel, cmd.speed)
        sim.advance(TICK)
        if sim.lost:
            break
    fitted = fit(drive.log, wheelbase=cfg["control"].get("wheelbase", 1.375))
    return seed, track_name, fitted, truth_of(car), sim.exits, bool(sim.lost)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sim", "fit"])
    ap.add_argument("log", nargs="?")
    ap.add_argument("--cars", type=int, default=12)
    ap.add_argument("--full", action="store_true", help="full simulator: pictures and the real perception")
    args = ap.parse_args()

    if args.what == "fit":
        rows = []
        with open(args.log, newline="") as f:
            for r in csv.DictReader(f):
                num = lambda k: float(r[k]) if r.get(k) not in (None, "") else None  # noqa: E731
                t = num("t") if "t" in r else num("time")          # our own log, or a run's commands.csv
                rows.append(LogRow(t, num("dt") or 0.05, num("wheel"), num("speed"), num("moved"), num("turned")))
        fitted = fit(rows, wheelbase=load_config()["control"].get("wheelbase", 1.375))
        print(json.dumps(fitted, indent=1))
        print("\nconfig.yaml settings:\n" + json.dumps(settings_from(fitted), indent=1))
        return

    jobs = [(3000 + i, args.full, ("board1", "board2")[i % 2]) for i in range(args.cars)]
    keys = [("top_speed", "top_speed"), ("dead_zone_pct", "dead_zone_pct"), ("kmax_left", "kmax_left"),
            ("kmax_right", "kmax_right"), ("straight_wheel_pct", "straight_wheel_pct"),
            ("delay", "delay_video"), ("tau_up", "tau_motor")]
    errs = {k: [] for k, _ in keys}
    results = []
    with Pool(2) as pool:
        for seed, track, fitted, truth, exits, lost in pool.imap(drive_sim, jobs):
            line = f"car {seed} ({track}, exits {exits}{', LOST' if lost else ''}): "
            for k, tk in keys:
                if k in fitted and tk in truth:
                    line += f"{k} {fitted[k]} (true {truth[tk]})  "
                    errs[k].append(fitted[k] - truth[tk] if k != "kmax_left" and k != "kmax_right"
                                   else (fitted[k] - truth[tk]) / truth[tk])
            print(line, flush=True)
            results.append({"seed": seed, "track": track, "fitted": fitted, "truth": truth, "exits": exits})
    print("\nErrors (fitted - true; steering limits relative):")
    for k, e in errs.items():
        if e:
            e = np.array(e)
            print(f"  {k:20s} median {np.median(e):+.3f}   median |error| {np.median(np.abs(e)):.3f}   worst {e[np.argmax(np.abs(e))]:+.3f}")
    out = ROOT / "runs" / "study"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"calibration_{'full' if args.full else 'fast'}.json").write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
