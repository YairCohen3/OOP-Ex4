"""How right is the perception on the drives themselves? (21 Dec. 2026, simulator loop cycle 8)

tools/sim_perception.py measures the perception with an ideal driver on the road's middle, and without the car's own
motion model (no hint): the remembered walls stay put there, and the situations of the bench's exits - full lock in a
U-turn, the car near or over an edge line - never come up. This tool drives one bench run once (as tools/sim_bench.py:
the runs are deterministic), keeps the commands sent, and then plays the same commands back with any perception /
motion-hint setting: every setting sees exactly the same pictures, so before and after compare frame by frame.

    BOARD=pink_race python tools/sim_replay.py real_pink_r+68,col:pink:rand:1_cw 1,3,4 60 '{"base":{}, "hint":{"control":{"hint_delay":0.32}}}'

`BASE='{"u_lock_count_scale":0.83}'` (default): the control overrides of the drive itself. Per run and setting:
  has      share of the pictures with a road middle
  d30      distance of the perceived middle, 3 ahead, from the true middle line (median, 90th percentile)
  wrong_d  share of those (1.5 or 3 ahead) more than half a road (1.6) from it
  wall     share of the edge lines reported (left, right) that lie on the wrong line: their first 3 camera heights
           (median) more than 0.6 from the true edge line of that side
  move     the motion used for the remembered walls against the truth, where the dashes' odometry had none: the mean
           distance error and turn error per second, and how much of the drive that is
"""
import contextlib, io, json, os, sys
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/tools")
import numpy as np


def drive(tname, seed, dur, control, per_over, commands=None):
    """One simulated drive; with `commands` (from an earlier one) the controller's own are replaced by them."""
    from racer.config import load_config, apply_board
    import racer.pipeline as pl
    import control_study as cs
    from sim_perception import perp_dist, x_at
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = apply_board(load_config(None), os.environ.get("BOARD", "pink_race"))
    cfg["perception"] = {**cfg.get("perception", {}), **per_over}
    from racer.sim import simulator as sm
    st = {"sim": None, "pose": None, "rows": [], "cmds": []}
    orig_init, orig_make, orig_per = sm.Simulator.__init__, pl.make_controller, pl.Perception

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        st["sim"] = self

    class Per(orig_per):
        def process(self, frame, dt=None, hint=None):
            v = orig_per.process(self, frame, dt, hint=hint)
            st["hint"] = hint
            return v

    def make(params):
        c = orig_make(params)
        base = getattr(c, "base", c)
        step0 = c.step

        def step(view, dt, enabled=True):
            sim = st["sim"]
            row = truth_row(sim, view, dt, st, perp_dist, x_at)
            st["rows"].append(row)
            k = len(st["cmds"])
            if commands is None or k >= len(commands):
                cmd = step0(view, dt, enabled)
            else:
                from racer.control.controller import Command
                w, s = commands[k]
                base.wheel, base.speed = w, max(s, 0.0)
                base.cmd_log.append((dt, w, s))
                cmd = Command(wheel=w, speed=s, limit="replay")
            row["limit"] = cmd.limit
            st["cmds"].append((cmd.wheel, cmd.speed))
            return cmd
        c.step = step
        return c

    sm.Simulator.__init__, pl.make_controller, pl.Perception = init, make, Per
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = pl.run_sim(cfg, seed=seed, duration=dur, realtime=False, show=False, record=False,
                           params={**cfg["control"], **control}, track=cs.get_track(tname))
    finally:
        sm.Simulator.__init__, pl.make_controller, pl.Perception = orig_init, orig_make, orig_per
    return st["rows"], st["cmds"], r


def truth_row(sim, view, dt, st, perp_dist, x_at):
    pose = sim.frame_pose
    truth = sim.true_center(pose, max_dist=14.0)
    tr = sim.track
    row = {"t": round(sim.t, 2), "dt": dt, "has": view.center is not None and len(view.center) >= 2,
           "d15": None, "d30": None, "wall": [], "src": view.source, "outside": getattr(view, "outside", 0)}
    if row["has"]:
        for y, key in ((1.5, "d15"), (3.0, "d30")):
            a = x_at(view.center, y)
            if a is not None:
                row[key] = perp_dist((a, y), truth)
    # the true edge lines, whole loop, in the picture's floor coordinates
    if "edges" not in st:
        c = tr.center
        d = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        n = np.column_stack([-d[:, 1], d[:, 0]])                 # the car's right (as in Simulator.true_center)
        st["edges"] = (c - n * np.asarray(tr.half_left)[:, None], c + n * np.asarray(tr.half_right)[:, None])
    x0, y0, h = pose
    f, r = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
    for side, w in ((0, getattr(view, "left_wall", None)), (1, getattr(view, "right_wall", None))):
        if w is None or len(w) < 3:
            row["wall"].append(None)
            continue
        w = np.asarray(w, float)[:, :2]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))])
        w = w[s <= 3.0]
        e = st["edges"][side] - np.array([x0, y0])
        e = np.column_stack([e @ r, e @ f])
        e = e[np.hypot(e[:, 0], e[:, 1]) < 12.0]
        if not len(e):
            row["wall"].append(None)
            continue
        dd = np.min(np.linalg.norm(w[:, None, :] - e[None, :, :], axis=2), axis=1)
        row["wall"].append(float(np.median(dd)))
    # the car's true motion between the last two pictures against the one used
    prev = st["pose"]
    st["pose"] = pose
    if prev is not None:
        dh = (pose[2] - prev[2] + np.pi) % (2 * np.pi) - np.pi
        row["true"] = (float(np.hypot(pose[0] - prev[0], pose[1] - prev[1])), float(dh))
        row["odo"] = None if view.moved is None else (float(view.moved), float(view.turned))
        row["hint"] = None if st.get("hint") is None else tuple(float(v) for v in st["hint"])
    return row


def summary(rows):
    d30 = np.array([r["d30"] for r in rows if r["d30"] is not None])
    dd = [max(x for x in (r["d15"], r["d30"]) if x is not None) for r in rows if r["d15"] is not None or r["d30"] is not None]
    walls = [w for r in rows for w in r["wall"] if w is not None]
    blind = [r for r in rows if r.get("true") is not None and r["odo"] is None]
    T = sum(r["dt"] for r in blind)
    hint = [(r["hint"] or (0.0, 0.0)) for r in blind]
    ed = sum(abs(h[0] - r["true"][0]) for h, r in zip(hint, blind)) / max(T, 1e-9)
    et = np.degrees(sum(abs(h[1] - r["true"][1]) for h, r in zip(hint, blind))) / max(T, 1e-9)
    f = lambda a, q: round(float(np.percentile(a, q)), 3) if len(a) else None
    return {"frames": len(rows), "has": round(float(np.mean([r["has"] for r in rows])), 3), "d30_med": f(d30, 50),
            "d30_p90": f(d30, 90), "n_wrong_d": int(np.sum(np.array(dd) > 1.6)) if dd else 0, "n_d": len(dd),
            "wall_wrong": round(float(np.mean(np.array(walls) > 0.6)), 3) if walls else None, "n_wall": len(walls),
            "blind": round(len(blind) / max(len(rows), 1), 2), "move_err": round(ed, 2), "turn_err_deg": round(float(et), 1)}


def job(a):
    tname, seed, dur, variants = a
    base = json.loads(os.environ.get("BASE", '{"u_lock_count_scale":0.83}'))
    rows, cmds, r = drive(tname, seed, dur, base, {})
    out = {"drive": (r["exit_times"], r["exit_durations"])}
    for name, v in variants.items():
        rr, _, _ = drive(tname, seed, dur, {**base, **v.get("control", {})}, v.get("perception", {}), commands=cmds)
        out[name] = rr
    return tname, seed, out


def main():
    tracks, seeds = sys.argv[1].split(","), [int(s) for s in sys.argv[2].split(",")]
    dur, variants = float(sys.argv[3]), json.loads(sys.argv[4])
    with Pool(int(os.environ.get("JOBS", 2))) as pool:
        res = pool.map(job, [(t, s, dur, variants) for t in tracks for s in seeds], chunksize=1)
    for t, s, out in res:
        print(t, s, "exits", out["drive"][0], "lasting", out["drive"][1])
        for n in variants:
            print(f"   {n:16s}", summary(out[n]))
    for n in variants:
        print(f"TOTAL {n:16s}", summary([r for _, _, out in res for r in out[n]]))
    if os.environ.get("OUT"):
        json.dump([[t, s, out] for t, s, out in res], open(os.environ["OUT"], "w"))


if __name__ == "__main__":
    main()
