"""How right is the perception? Measured in the simulator against the true road (20 Dec. 2026).

The simulated car is driven by an ideal driver that follows the true centre line (a car that turns
sharply, slowly - the driving is not under test), with the simulator's random camera, light and lens
imperfections. Every new frame goes through the same perception as on the real car, and its road
middle is compared with the true one.

    python tools/sim_perception.py [tracks] [seeds] [seconds] [perception overrides as JSON]
    python tools/sim_perception.py real_pink,col:pink:rand:1_cw 1,2,3 40 '{"infer_edge": -1}'

Per run and in total: share of frames with a road middle, its sideways error at 1.5 and 3 camera
heights ahead (median and 90th percentile), and frames where it was more than half a road off
(a wrong road - the fake-lane kind of mistake).
20 Dec. 2026 (loop, cycle 5): also wrong3 (more than 1.6 off 3 ahead) and the distance to the true line
(d15/d30, median and p90, and wrong_d: either more than 1.6 from it), which does not blow up in sharp bends.
21 Dec. 2026 (loop, cycle 8): dn (median, p90, and n_dn12: frames over 1.2): the largest distance to the true line over
the middle's first camera height, from its near end wherever that is.
"""
import contextlib, io, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np


def x_at(c, y):
    c = np.asarray(c, float)[:, :2]
    if len(c) < 2:
        return None
    k = np.nonzero((c[:-1, 1] - y) * (c[1:, 1] - y) <= 0)[0]
    if not len(k):
        return None
    i = k[0]
    a, b = c[i], c[i + 1]
    t = (y - a[1]) / (b[1] - a[1]) if abs(b[1] - a[1]) > 1e-9 else 0.0
    return float(a[0] + t * (b[0] - a[0]))


WEAVE = float(os.environ.get("WEAVE", 0.0))


def perp_dist(p, line):
    """20 Dec. 2026 (loop, cycle 5): the distance from a point of the perceived middle to the true middle line
    (nearest point of the polyline). The sideways error at a fixed y exaggerates in sharp bends, where the true
    middle crosses that y nearly sideways: a middle right on the line but a little ahead reads as metres off."""
    c = np.asarray(line, float)[:, :2]
    if len(c) < 2:
        return None
    a, b = c[:-1], c[1:]
    ab = b - a
    t = np.clip(((p[0] - a[:, 0]) * ab[:, 0] + (p[1] - a[:, 1]) * ab[:, 1]) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
    q = a + ab * t[:, None]
    return float(np.min(np.hypot(q[:, 0] - p[0], q[:, 1] - p[1])))


def run(track_name, seed, seconds, per_over):
    from racer.config import load_config, apply_board
    from racer.camera import CameraModel
    from racer.perception import Perception
    from racer.sim.simulator import Simulator, Effects, draw_car
    import control_study as cs
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = apply_board(load_config(None), "pink_race")
    cfg["perception"].update(per_over)
    sim_cfg = cfg["sim"]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cam = CameraModel.load(os.path.join(root, sim_cfg.get("camera_profile", "profiles/car_1280.yaml")))
    rng = np.random.default_rng(seed + 7)
    car, fx = draw_car(sim_cfg, rng), Effects.random(rng)
    car.max_steer_left_deg = car.max_steer_right_deg = 40.0      # the ideal driver's car turns sharply
    # 20 Dec. 2026 (loop, cycle 6): ...with a linear servo (the measured car's left lock at Wheel 17%, see
    # trained/our_car.yaml, would change the ideal driver's path - and this measure - for nothing)
    car.steer_lock_wheel_left, car.steer_lock_wheel_right = 0.0, 100.0
    sim = Simulator(cs.get_track(track_name), cam, car, fx, fps=sim_cfg.get("fps"), seed=seed,
                    camera_error=(float(rng.normal(0, 0.5)), float(rng.normal(0, 0.5))))
    per = Perception(cam, cfg["perception"])
    rows = []
    last = None
    while sim.t < seconds and not sim.lost:
        # the ideal driver: Pure Pursuit on the true line, 2 camera heights ahead, slowly
        truth_now = sim.true_center()
        tg = truth_now[min(40, len(truth_now) - 1)]
        if WEAVE > 0:
            # 20 Dec. 2026 (loop, cycle 5): WEAVE=<share of the road width> - the ideal driver weaves across the
            # road (a sine of that amplitude, period 8 s) instead of keeping to its middle: the bench's wrong roads
            # came with the car near an edge line (the strip beyond the outer line, another leg), which a driver
            # on the middle never sees
            k_ = min(40, len(truth_now) - 1)
            d_ = truth_now[min(k_ + 1, len(truth_now) - 1)] - truth_now[max(k_ - 1, 0)]
            n_ = np.array([d_[1], -d_[0]]) / max(float(np.hypot(*d_)), 1e-9)
            tg = tg[:2] + n_ * WEAVE * sim.track.road_width * np.sin(2 * np.pi * sim.t / 8.0)
        tx, ty = tg[0], tg[1] + sim.car.camera_ahead
        steer = np.arctan2(2 * sim.car.wheelbase * np.sin(np.arctan2(tx, ty)), np.hypot(tx, ty))
        wheel = 50 + 50 * np.clip(steer / np.radians(40.0), -1, 1)
        sim.send(wheel, 13.0)
        ok, frame, t = sim.read()
        if sim.frame_is_new and frame is not None:
            dt = sim.frame_time - last if last is not None else 1.0 / sim.fps
            last = sim.frame_time
            with contextlib.redirect_stdout(io.StringIO()):
                v = per.process(frame, max(dt, 1e-3))
            truth = sim.true_center(sim.frame_pose)
            row = {"has": v.center is not None and len(v.center) >= 2, "e15": None, "e30": None,
                   "d15": None, "d30": None, "dn": None}
            if row["has"]:
                # 21 Dec. 2026 (loop, cycle 8): the middle's first camera height (from its near end, wherever that is):
                # its largest distance to the true line. d15 has a value only where the middle reaches 1.5 ahead, so a
                # change that only makes the same wrong middle reach nearer read as more wrong frames
                c_ = np.asarray(v.center, float)[:, :2]
                s_ = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c_, axis=0), axis=1))])
                row["dn"] = max(perp_dist(q, truth) for q in c_[s_ <= 1.0][::3])
                for y, key in ((1.5, "e15"), (3.0, "e30")):
                    a, b = x_at(v.center, y), x_at(truth, y)
                    if a is not None and b is not None:
                        row[key] = a - b
                    if a is not None:
                        row["d" + key[1:]] = perp_dist((a, y), truth)
            rows.append(row)
        sim.advance(0.01)
    return rows


def summary(rows):
    has = np.mean([r["has"] for r in rows]) if rows else 0.0
    e15 = np.abs([r["e15"] for r in rows if r["e15"] is not None])
    e30 = np.abs([r["e30"] for r in rows if r["e30"] is not None])
    wrong = float(np.mean(e15 > 1.2)) if len(e15) else 0.0
    # 20 Dec. 2026 (loop, cycle 5): wrong roads 3 ahead too - the middle seldom reaches 1.5 ahead (its near end is at
    # ~1.7), and the bench's wrong roads (the strip beyond the outer line, another leg) showed only there: a middle
    # more than half a road (1.6) off 3 ahead, as a share of the frames with a middle at 3
    wrong3 = float(np.mean(e30 > 1.6)) if len(e30) else 0.0
    # ...and by the distance to the true line (perp_dist): the middle 1.5 or 3 ahead more than half a road (1.6)
    # from the true middle, as a share of the frames with a middle at either
    d15 = np.array([r.get("d15") for r in rows if r.get("d15") is not None])
    d30 = np.array([r.get("d30") for r in rows if r.get("d30") is not None])
    dn = np.array([r.get("dn") for r in rows if r.get("dn") is not None])
    dd = [max(x for x in (r.get("d15"), r.get("d30")) if x is not None) for r in rows
          if r.get("d15") is not None or r.get("d30") is not None]
    wrong_d = float(np.mean(np.array(dd) > 1.6)) if dd else 0.0
    f = lambda a, q: float(np.percentile(a, q)) if len(a) else float("nan")
    return {"frames": len(rows), "has": round(float(has), 3), "e15_med": round(f(e15, 50), 3),
            "e15_p90": round(f(e15, 90), 3), "e30_med": round(f(e30, 50), 3), "e30_p90": round(f(e30, 90), 3),
            "wrong_road": round(wrong, 3), "wrong3": round(wrong3, 3),
            "d15_med": round(f(d15, 50), 3), "d15_p90": round(f(d15, 90), 3), "d30_med": round(f(d30, 50), 3),
            "d30_p90": round(f(d30, 90), 3), "wrong_d": round(wrong_d, 3),
            "dn_med": round(f(dn, 50), 3), "dn_p90": round(f(dn, 90), 3), "n_dn12": int((dn > 1.2).sum()),
            # 20 Dec. 2026 (loop, cycle 6b): the counts behind the shares - a change can add frames with a middle 1.5
            # ahead, and a share of more frames hides more wrong ones
            "n15": int(len(e15)), "n_wrong": int((e15 > 1.2).sum()), "n30": int(len(e30)), "n_wrong3": int((e30 > 1.6).sum())}


def main():
    tracks = (sys.argv[1] if len(sys.argv) > 1 else "real_pink,col:pink:rand:1_cw").split(",")
    seeds = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "1,2").split(",")]
    seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
    per_over = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    allrows = []
    for tn in tracks:
        for sd in seeds:
            rows = run(tn, sd, seconds, per_over)
            allrows += rows
            print(tn, sd, summary(rows), flush=True)
    print("TOTAL", summary(allrows))


if __name__ == "__main__":
    main()
