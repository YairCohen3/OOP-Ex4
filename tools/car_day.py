"""Car day, the fast loop: from our car's measured numbers to settings tuned for it, in about an hour.

    python tools/car_day.py measure --calibration runs/<folder>/calibration.json [--circle-left CM] [--circle-right CM]
        Our car's numbers -> trained/our_car.yaml. From then on the controller uses them, and the simulator
        draws its cars around our car instead of around the hardware report's numbers.
    python tools/car_day.py boards
        Can our car get round each board, in each direction, inside the lane? Which direction to drive.
    python tools/car_day.py tune [--rounds 3] [--workers N]
        Retune the controller for our car (fast simulator, the boards and random tracks), then check the
        result in the full simulator on the boards against the current settings, by valid laps per minute
        (laps with no exit in them; D49). The better one is kept in trained/control.yaml (the old file is
        kept as trained/control_before_car_day.yaml).

Backing up (D56): in manual mode, S below 0 drives backward; at Speed -70% measure how far the car goes in 2 s
and give --reverse-cm-s (cm per second).

The circles: drive full lock at a slow, constant Speed % and measure the diameter of the circle drawn by the
middle of the car (between the axles), in cm, once each way. They are more exact than the calibration drive's
estimate of the tightest turn, so they replace it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from racer.config import load_config  # noqa: E402

CM_PER_UNIT = 3.2          # one camera height
OUR_CAR = ROOT / "trained" / "our_car.yaml"
CONTROL = ROOT / "trained" / "control.yaml"


# ------------------------------------------------------------------ measure
def steer_deg_from_circle(diameter_cm: float, wheelbase: float) -> float:
    """Steering angle from the circle drawn by the middle of the car (half a wheelbase ahead of the
    rear axle): its radius R gives the rear axle's radius sqrt(R^2 - (L/2)^2), and tan(angle) = L / that."""
    r = diameter_cm / 2 / CM_PER_UNIT
    r_rear = math.sqrt(max(r * r - (wheelbase / 2) ** 2, 1e-6))
    return math.degrees(math.atan(wheelbase / r_rear))


def measure(args) -> dict:
    cfg = load_config()
    wheelbase = float(cfg.get("control", {}).get("wheelbase", 1.375))
    control, car = {}, {}
    if args.calibration:
        cal = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
        control.update(cal.get("control", {}))
        car.update(cal.get("sim_car", {}))
    for side, d in (("left", args.circle_left), ("right", args.circle_right)):
        if d:
            deg = round(steer_deg_from_circle(d, wheelbase), 2)
            control[f"max_steer_{side}_deg"] = car[f"max_steer_{side}_deg"] = deg
    if args.latency is not None:
        control["latency"] = car["latency"] = args.latency
    if args.reverse_cm_s:                  # backing up (D56): distance in 2 s at Speed -70%, measured
        top = float(car.get("max_speed", cfg.get("control", {}).get("ff_top_speed", 26.0)))   # camera heights / s
        v_back = args.reverse_cm_s / CM_PER_UNIT
        dz = float(car.get("min_speed_pct", 12.0)) / 100
        u_eff = (0.7 - dz) / (1 - dz)
        car["reverse_share"] = round(min(1.0, v_back / max(top * u_eff, 1e-6)), 3)
        # back up for about 3 cm (one camera height): enough to swing away from the border
        control["reverse_time"] = round(min(3.0, max(0.6, 1.0 / max(v_back, 1e-6) + 0.3)), 2)
    if not control and not car:
        sys.exit("Nothing measured: give --calibration and/or --circle-left / --circle-right.")
    car["wheelbase"] = wheelbase
    out = {"measured": time.strftime("%Y-%m-%d %H:%M"), "control": control, "sim_car": car}
    OUR_CAR.parent.mkdir(exist_ok=True)
    OUR_CAR.write_text("# Our car, as measured on car day (tools/car_day.py measure). Delete to go back to\n"
                       "# the hardware report's numbers.\n" + yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    print(f"Saved {OUR_CAR.relative_to(ROOT)}:")
    print(yaml.safe_dump(out, sort_keys=False))
    for side in ("left", "right"):
        deg = car.get(f"max_steer_{side}_deg")
        if deg:
            r = wheelbase / math.tan(math.radians(deg)) * CM_PER_UNIT
            print(f"Tightest turn {side}: radius {r:.1f} cm at the rear axle ({deg:.1f} degrees of steering)")
    return out


# ------------------------------------------------------------------ boards
def our_kmax(cfg) -> dict:
    c = cfg.get("control", {})
    L = float(c.get("wheelbase", 1.375))
    return {s: math.tan(math.radians(float(c.get(f"max_steer_{s}_deg", 19.0)))) / L for s in ("left", "right")}


def needed_curvature(track, kmax: dict, car_half_width: float = 0.47, margin: float = 0.1, step: int = 0):
    """The sharpest turn to each side that the gentlest path inside the lane asks for, along the whole
    track (camera heights^-1): at every point, the planner (racer/control/planner.py) is given the center
    line 12 camera heights ahead and the lane, and its path's curvature is read over the next 3."""
    from racer.control.planner import curvature, plan_path
    c = track.center
    n = len(c)
    seg = np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    hl = np.asarray(track.half_left) if track.half_left is not None else np.full(n, track.road_width / 2)
    hr = np.asarray(track.half_right) if track.half_right is not None else np.full(n, track.road_width / 2)
    worst = {"left": 0.0, "right": 0.0}
    where = {"left": 0.0, "right": 0.0}
    for i in range(0, n, step or max(1, n // 150)):
        idx = np.arange(i, i + n) % n
        ahead = (s[idx] - s[i]) % s[-1]
        sel = idx[ahead < 12]
        f = c[(i + 1) % n] - c[i]
        f = f / max(np.linalg.norm(f), 1e-9)
        r = np.array([-f[1], f[0]])                    # the car's right, as the simulator has it
        rel = c[sel] - c[i]
        loc = np.column_stack([rel @ r, rel @ f])
        band = max(0.0, float(min(hl[sel].min(), hr[sel].min())) - car_half_width - margin)
        path = plan_path(loc[1:], band, kmax["left"], kmax["right"], horizon=12)
        k = curvature(path)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        near = (d > 0.5) & (d < 3.0)
        if not near.any():
            continue
        kr, kl = float(max(k[near].max(), 0.0)), float(max(-k[near].min(), 0.0))
        if kr > worst["right"]:
            worst["right"], where["right"] = kr, s[i] / s[-1]
        if kl > worst["left"]:
            worst["left"], where["left"] = kl, s[i] / s[-1]
    return worst, where


def boards(args):
    from control_study import get_track
    cfg = load_config()
    kmax = our_kmax(cfg)
    print(f"Our car ({cfg.get('car_source', 'the hardware report, not measured yet')}): tightest turn "
          f"left {CM_PER_UNIT / kmax['left']:.1f} cm, right {CM_PER_UNIT / kmax['right']:.1f} cm (radius)\n")
    rows = []
    for name in ("board1", "board1_r", "board2", "board2_r"):
        need, where = needed_curvature(get_track(name), kmax)
        ratio = {sd: need[sd] / kmax[sd] for sd in ("left", "right")}
        worst = max(ratio.values())
        rows.append((name, worst))
        print(f"{name:9s} needs left {CM_PER_UNIT / max(need['left'], 1e-6):5.1f} cm ({100 * ratio['left']:3.0f}% of "
              f"our lock), right {CM_PER_UNIT / max(need['right'], 1e-6):5.1f} cm ({100 * ratio['right']:3.0f}%)"
              f"  -> {'OK' if worst <= 0.9 else 'tight' if worst <= 1.0 else 'TOO SHARP'}")
    print()
    for b in ("board1", "board2"):
        fwd = dict(rows)[b]
        rev = dict(rows)[b + "_r"]
        best = "as drawn" if fwd <= rev else "reversed (_r)"
        print(f"{b}: drive it {best} (the hardest point asks {100 * min(fwd, rev):.0f}% of our lock, "
              f"the other way {100 * max(fwd, rev):.0f}%)")
    print("\nAbove 100%: no path inside the lane exists there for our car; it will leave the lane at that "
          "turn whatever the controller does.")


# ------------------------------------------------------------------ tune
def valid_metrics(res, seconds):
    from racer.sim.simulator import valid_laps
    T = len(res) * seconds / 60
    return {"valid_laps_per_min": round(sum(valid_laps(r["lap_times"], r["exit_times"]) for r in res) / T, 3),
            "exits_per_min": round(sum(r["exits"] for r in res) / T, 3),
            "laps_per_min": round(sum(r["laps"] for r in res) / T, 3),
            "lost": int(sum(bool(r["lost"]) for r in res)),
            "lap_under_60s_clean": int(sum(bool(r["clean_lap"]) for r in res))}


def tune_for_our_car(args):
    import control_study as cs
    cfg = load_config()
    if cfg.get("sim", {}).get("car_mode") != "ours":
        print("Note: no trained/our_car.yaml yet; tuning for cars like the hardware report's. "
              "Run 'measure' first to tune for our car.\n")
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    boards = ["board1", "board1_r", "board2", "board2_r"]
    train = [(b, s) for b in boards for s in range(4)] + [(f"rand:{s}", s) for s in range(16)]
    check = cs.board_set(cars=(7000, 7001, 7002))
    current = dict(cfg["control"])
    t0 = time.time()
    with Pool(workers) as pool:
        print(f"1/3 tuning (fast simulator, {len(train)} runs per try, {args.rounds} rounds, {workers} workers)...",
              flush=True)
        best, sc, summ, _ = cs.tune(pool, cfg, current.get("steering", "mpc"), current.get("speed_mode", "profile"),
                                     rounds=args.rounds, extra={"feedforward": current.get("feedforward", False)},
                                     log=lambda m: print(m, flush=True), runs=train)
        print(f"   [{(time.time() - t0) / 60:.0f} min]\n2/3 the current settings, full simulator, "
              f"{len(check)} board runs x {args.seconds:.0f} s...", flush=True)
        res_cur = cs.evaluate(pool, "full", cfg, current, check, args.seconds)
        m_cur = valid_metrics(res_cur, args.seconds)
        print(f"   current: {m_cur}  [{(time.time() - t0) / 60:.0f} min]\n3/3 the tuned settings...", flush=True)
        res_new = cs.evaluate(pool, "full", cfg, best, check, args.seconds)
        m_new = valid_metrics(res_new, args.seconds)
        print(f"   tuned:   {m_new}  [{(time.time() - t0) / 60:.0f} min]", flush=True)
    better = (m_new["valid_laps_per_min"], -m_new["exits_per_min"]) > (m_cur["valid_laps_per_min"], -m_cur["exits_per_min"])
    report = {"current": m_cur, "tuned": m_new, "tuned_params": best, "kept": "tuned" if better else "current"}
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / f"car_day_tune_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(report, indent=1, default=float))
    if not better:
        print("\nThe current settings stay (the tuned ones were not better on the boards).")
        return report
    space = cs.space_for(current.get("steering", "mpc"), current.get("speed_mode", "profile"))
    keep = {k: round(float(best[k]), 3) for k in space}
    keep.update({"steering": best.get("steering", "mpc"), "speed_mode": best.get("speed_mode", "profile")})
    old = yaml.safe_load(CONTROL.read_text(encoding="utf-8")) if CONTROL.exists() else {}
    if CONTROL.exists():
        shutil.copy(CONTROL, CONTROL.with_name("control_before_car_day.yaml"))
    old.setdefault("control", {}).update(keep)
    old["training"] = {**old.get("training", {}), "car_day": time.strftime("%Y-%m-%d %H:%M"),
                       "car_day_result": {"before": m_cur, "after": m_new}}
    CONTROL.write_text("# Controller settings; retuned for our car on car day (tools/car_day.py tune).\n"
                       + yaml.safe_dump(old, sort_keys=False), encoding="utf-8")
    print(f"\nKept the tuned settings in {CONTROL.relative_to(ROOT)} (the old file: control_before_car_day.yaml).")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    m = sub.add_parser("measure", help="our car's numbers -> trained/our_car.yaml")
    m.add_argument("--calibration", help="calibration.json from 'python run.py car --calibrate'")
    m.add_argument("--circle-left", type=float, help="diameter of the full-lock circle to the left, cm")
    m.add_argument("--circle-right", type=float, help="diameter of the full-lock circle to the right, cm")
    m.add_argument("--latency", type=float, help="video delay in seconds, if measured separately")
    m.add_argument("--reverse-cm-s", type=float, help="backward speed at Speed -70 percent, cm per second (D56)")
    sub.add_parser("boards", help="can our car get round the boards; which direction to drive")
    t = sub.add_parser("tune", help="retune for our car and keep the better settings")
    t.add_argument("--rounds", type=int, default=3)
    t.add_argument("--workers", type=int, default=0)
    t.add_argument("--seconds", type=float, default=60.0)
    args = ap.parse_args()
    {"measure": measure, "boards": boards, "tune": tune_for_our_car}[args.what](args)


if __name__ == "__main__":
    main()
