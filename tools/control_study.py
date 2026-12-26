"""Compare control methods in the simulator (decision D40).

    python tools/control_study.py calibrate      fast mode against the full simulator
    python tools/control_study.py compare        all methods, fast mode, many tracks and cars
    python tools/control_study.py tune METHOD    search one method's settings (fast mode)
    python tools/control_study.py recovery       starting off the line: does the car come back?
    python tools/control_study.py validate       the best candidates in the full simulator

Results are written to runs/study/*.json and summarised in docs/training_and_benchmark.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from racer.config import load_config  # noqa: E402

OUT = ROOT / "runs" / "study"
_TRACKS = {}


def get_track(name: str):
    """'board1', 'board1_r' (reversed), or 'rand:SEED'; '@k' at the end scales the board k times
    (D64: 'board1_r@1.23' is board 1 reversed with lanes as wide as the real boards')."""
    if name not in _TRACKS and "+" in name:
        # '+S': the same loop starting S camera heights further round (a start on a straight,
        # like the real car's, not in the middle of a U-turn)
        import dataclasses
        base, shift = name.rsplit("+", 1)
        t = get_track(base)
        c = t.center
        seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
        i = int(np.searchsorted(np.concatenate([[0.0], np.cumsum(seg)]), float(shift)))
        roll = (lambda a: None if a is None else np.roll(a, -i, axis=0))
        _TRACKS[name] = dataclasses.replace(t, center=roll(t.center), half_left=roll(t.half_left),
                                            half_right=roll(t.half_right), name=f"{t.name}+{shift}")
    if name not in _TRACKS and "@" in name:
        base, k = name.rsplit("@", 1)
        _TRACKS[name] = get_track(base).scaled(float(k))
    if name not in _TRACKS:
        if name.startswith("col:"):            # a board of one color on a random floor (D70)
            from racer.sim.boards import clockwise, make_color_track
            way = "r" if name.endswith("_r") else "cw" if name.endswith("_cw") else ""
            _, color, shape, seed = (name.rsplit("_", 1)[0] if way else name).split(":")
            t = make_color_track(color, shape, int(seed))
            if way == "r" or (way == "cw" and not clockwise(t)):
                t = t.reversed()
            _TRACKS[name] = t
        elif name.startswith("rand:"):
            from racer.sim.track import random_track
            parts = name.split(":")
            _TRACKS[name] = random_track(int(parts[1]), parts[2] if len(parts) > 2 else None,
                                         tight=(True if parts[3] == "tight" else "real") if len(parts) > 3 else False)
        else:
            from racer.sim.real_mat import load_track
            rev = name.endswith("_r")
            base = load_track(ROOT / "tracks" / f"{name[:-2] if rev else name}.yaml")
            _TRACKS[name] = base.reversed() if rev else base
    return _TRACKS[name]


def board_set(cars=(2000, 2001, 2002)):
    return [(t, c) for t in ("board1", "board1_r", "board2", "board2_r") for c in cars]


def random_set(n=12, first=1000):
    """Held-out random tracks, the three surface styles in turn (light, dark with colorful
    patches and curbs, random colors)."""
    styles = ("light", "dark", "random")
    return [(f"rand:{s}:{styles[i % 3]}", s) for i, s in enumerate(range(first, first + n))]


def test_set():
    return board_set() + random_set(24)


def board_color(track_name: str) -> str | None:
    """The board color of a simulator track (D70): col:<color>:..., or the real boards' own."""
    if track_name.startswith("col:"):
        return track_name.split(":")[1]
    base = track_name.split("@")[0].removesuffix("_r")
    return {"real_pink": "pink", "real_board1": "white", "real_board2": "white"}.get(base)


def with_board(cfg: dict, color: str | None) -> dict:
    """The settings with boards/<color>.yaml's perception (the board known by its colors, D70)."""
    if not color:
        return cfg
    import yaml
    b = yaml.safe_load((ROOT / "boards" / f"{color}.yaml").read_text(encoding="utf-8")) or {}
    out = dict(cfg)
    for section in ("perception", "control"):
        if section in b:
            out[section] = {**cfg.get(section, {}), **b[section]}
    return out


def _job(args):
    mode, cfg, params, track_name, seed, duration, start = args
    track = get_track(track_name)
    cfg = with_board(cfg, board_color(track_name))
    if params and "perception" in params:           # a candidate may change perception settings too
        cfg = {**cfg, "perception": {**cfg.get("perception", {}), **params["perception"]}}
    if mode == "fast":
        from racer.sim.fast import run_fast
        r = run_fast(cfg, track, seed=seed, duration=duration, params=params, start=start)
    else:
        from racer.pipeline import run_sim
        r = run_sim(cfg, seed=seed, duration=duration, realtime=False, show=False, record=False,
                    params=params, track=track)
    r["track"], r["seed"] = track_name, seed
    return r


def evaluate(pool, mode, cfg, params, runs, duration, starts=None):
    jobs = [(mode, cfg, params, t, s, duration, (starts or {}).get((t, s))) for t, s in runs]
    return pool.map(_job, jobs)


def summarise(results) -> dict:
    exits = np.array([r["exits"] for r in results])
    lpm = np.array([r["laps_per_min"] for r in results])
    return {"runs": len(results), "exits": int(exits.sum()), "clean_runs": int((exits == 0).sum()),
            "laps_per_min": round(float(lpm.mean()), 3),
            "clean_laps_per_min": round(float(np.mean([r.get("clean_laps_per_min", 0.0) for r in results])), 3),
            "laps_per_min_clean": round(float(lpm[exits == 0].mean()), 3) if (exits == 0).any() else 0.0,
            "lost": int(sum(r["lost"] for r in results)),
            "clean_first_lap": int(sum(bool(r.get("clean_lap")) for r in results)),
            "laps_before_first_exit": round(float(np.mean([
                sum(1 for t in r.get("lap_times", []) if r["exit_time"] is None or t < r["exit_time"])
                for r in results])), 2),
            "time_off": round(float(np.mean([r["time_off"] for r in results])), 2)}


def score(s: dict) -> float:
    """The goal (D42): laps driven before the first exit, per minute ("clean laps per minute"),
    minus exits. A clean but slow car and a fast car that leaves the track both score low.
    (The physics round was tuned with a share of runs without exit added; that also rewarded a
    car that got stuck somewhere without leaving the track, so it was dropped afterwards.)"""
    if "clean_laps_per_min" not in s:                       # results from before this score
        return s["clean_runs"] / s["runs"] * 10 - s["exits"] / s["runs"] * 4 + s["laps_per_min"]
    return 3 * s["clean_laps_per_min"] - s["exits"] / s["runs"]


def params_for(cfg, **over):
    p = dict(cfg["control"])
    p.update(over)
    return p


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=1, default=float))


# ------------------------------------------------------------------ methods and their settings
COMMON = {"max_speed": (2.5, 14.0), "lat_accel": (2.0, 40.0), "wheel_rate": (150.0, 800.0),
          "min_speed": (1.0, 4.0), "recovery_speed": (15.0, 50.0),
          # the speed regulator (the motor is no longer a simple lag, D41)
          "speed_kp": (0.5, 8.0), "speed_ki": (0.5, 10.0), "slow_down_gain": (1.0, 8.0), "accel": (20.0, 300.0)}
SPEED_SPACE = {
    "limits": {"react_time": (0.2, 1.5), "vis_margin": (0.0, 2.5), "plan_time": (0.2, 2.0)},
    "profile": {"decel_rate": (2.0, 40.0), "unknown_factor": (0.5, 2.0)},
}
STEER_SPACE = {
    "pursuit": {"lookahead_base": (1.0, 4.0), "lookahead_time": (0.0, 0.8)},
    "stanley": {"stanley_k": (0.2, 5.0), "stanley_soft": (0.2, 5.0)},
    "feedback": {"fb_len": (0.8, 5.0), "fb_zeta": (0.3, 1.5), "fb_preview": (0.0, 4.0), "fb_at": (-1.0, 2.0),
                 "lookahead_time": (0.0, 0.8)},
    "mpc": {"mpc_horizon": (0.4, 1.5), "mpc_switch": (0.1, 0.6), "mpc_heading": (0.0, 5.0),
            "mpc_change": (0.0, 2.0)},
}


def space_for(steering, speed):
    return {**COMMON, **SPEED_SPACE[speed], **STEER_SPACE[steering]}


def parse_pair(pair: str):
    """'mpc/profile' or 'mpc/profile+ff' (learned motor feedforward) / '+noff'."""
    name, _, flag = pair.partition("+")
    steering, speed = name.split("/")
    extra = {}
    if flag == "ff":
        extra["feedforward"] = True
    elif flag == "noff":
        extra["feedforward"] = False
    return steering, speed, extra


def training_set(n=32):
    """Board-like random tracks, never the test ones (seeds 0..n-1; test tracks are 1000+)."""
    return [(f"rand:{s}", s) for s in range(n)]


def tune(pool, cfg, steering, speed, rounds=5, tries=10, keep=4, duration=40.0, seed=0, log=print, extra=None,
         runs=None):
    """Cross-entropy search of one method's settings, in fast mode, on the training tracks."""
    space = space_for(steering, speed)
    keys = list(space)
    lo = np.array([space[k][0] for k in keys])
    hi = np.array([space[k][1] for k in keys])
    base = params_for(cfg, steering=steering, speed_mode=speed, **(extra or {}))
    mean = np.clip(np.array([float(base.get(k, (space[k][0] + space[k][1]) / 2)) for k in keys]), lo, hi)
    std = (hi - lo) * 0.25
    rng = np.random.default_rng(seed)
    runs = runs or training_set()
    best, best_s, best_sum = None, -1e9, None
    history = []
    for rnd in range(rounds + 1):
        cands = [mean] if rnd == 0 else [np.clip(mean + rng.normal(0, 1, len(keys)) * std, lo, hi) for _ in range(tries)]
        scored = []
        for vec in cands:
            p = {**base, **dict(zip(keys, map(float, vec)))}
            p["min_speed"] = min(p["min_speed"], p["max_speed"])
            s = summarise(evaluate(pool, "fast", cfg, p, runs, duration))
            sc = score(s)
            scored.append((sc, vec, s))
            if sc > best_s:
                best, best_s, best_sum = p, sc, s
        scored.sort(key=lambda t: -t[0])
        if rnd > 0:
            elite = np.array([t[1] for t in scored[:keep]])
            mean = 0.5 * mean + 0.5 * elite.mean(axis=0)
            std = np.maximum(0.6 * std + 0.4 * elite.std(axis=0), 0.03 * (hi - lo))
        history.append({"round": rnd, "best": scored[0][2], "score": scored[0][0]})
        log(f"  {steering}/{speed} round {rnd}: best {scored[0][0]:.2f} {scored[0][2]}  overall {best_s:.2f}")
    return best, best_s, best_sum, history


# ------------------------------------------------------------------ returning to the track
SCENARIOS = {   # offset to the right of the line (camera heights), heading turned right (degrees)
    "drifting":       {"offset": 1.0, "heading_deg": 20},
    "on the edge":    {"offset": 1.6, "heading_deg": 30},
    "off, facing in": {"offset": 2.2, "heading_deg": -30},
    "sharp angle":    {"offset": 0.0, "heading_deg": 60},
    "off, going out": {"offset": 2.0, "heading_deg": 45},
}
RECOVERY = {    # what the car does when it no longer sees (or remembers) the line
    "stop":            {"recovery_time": 0.0},
    "turn back 1.5 s": {"recovery_time": 1.5, "recovery_speed": 25.0},
    "turn back 4 s":   {"recovery_time": 4.0, "recovery_speed": 25.0},
    "turn back slow":  {"recovery_time": 4.0, "recovery_speed": 15.0},
}


def recovery_runs(tracks=("board1", "board1_r", "board2", "board2_r", "rand:1000", "rand:1001",
                          "rand:1002", "rand:1003"), positions=6, mirror=True):
    """(track, seed) runs and their starting situations: every scenario at several places,
    to the right and (mirrored) to the left of the line."""
    runs, starts = [], {}
    seed = 5000
    for t in tracks:
        n = len(get_track(t).center)
        for i in range(positions):
            for name, sc in SCENARIOS.items():
                for side in ((1, -1) if mirror else (1,)):
                    seed += 1
                    runs.append((t, seed))
                    starts[(t, seed)] = {"index": int(i * n / positions), "offset": side * sc["offset"],
                                         "heading_deg": side * sc["heading_deg"], "scenario": name}
    return runs, starts


def recovery_study(pool, cfg, base_params, duration=10.0):
    runs, starts = recovery_runs()
    table = {}
    for rname, over in RECOVERY.items():
        for mem in (True, False):
            c = {**cfg, "perception": {**cfg.get("perception", {}), "use_memory": mem}}
            res = evaluate(pool, "fast", c, {**base_params, **over}, runs, duration, starts)
            rows = {}
            for sc in SCENARIOS:
                rs = [r for r, (t, sd) in zip(res, runs) if starts[(t, sd)]["scenario"] == sc]
                back = [r["back_at"] for r in rs if r.get("back_at") is not None]
                rows[sc] = {"back": round(len(back) / len(rs), 3),
                            "median_s": round(float(np.median(back)), 2) if back else None,
                            "lost": round(sum(r["lost"] for r in rs) / len(rs), 3)}
            back_all = np.mean([r.get("back_at") is not None for r in res])
            key = f"{rname}, memory {'on' if mem else 'off'}"
            table[key] = {"back": round(float(back_all), 3), "by_scenario": rows}
            print(f"{key:28s} back on the track in {100 * back_all:5.1f}% of {len(res)} starts", flush=True)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["calibrate", "tune", "compare", "recovery", "validate"])
    ap.add_argument("--methods", nargs="*", default=None, help="steering/speed pairs, e.g. mpc/profile")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--tag", default="validate_full", help="file name of the validation results")
    ap.add_argument("--study", default="", help="study round prefix, e.g. phys (the simulator with physics, D41)")
    args = ap.parse_args()
    cfg = load_config(trained=True)       # shared settings (speed regulator...) from the trained set
    pairs = args.methods or [f"{a}/{b}" for a in STEER_SPACE for b in SPEED_SPACE if a != "stanley"]
    with Pool(args.workers) as pool:
        if args.what == "tune":
            found = {}
            for pair in pairs:
                st, sp, extra = parse_pair(pair)
                t0 = time.time()
                best, sc, summ, hist = tune(pool, cfg, st, sp, rounds=args.rounds, extra=extra,
                                            log=lambda m: print(m, flush=True))
                found[pair] = {"params": best, "score": sc, "train": summ, "history": hist,
                               "minutes": round((time.time() - t0) / 60, 1)}
                save((args.study + "_" if args.study else "") + "tuned_" + "_".join(p.replace("/", "-").replace("+", "_") for p in pairs), found)
                print(f"{pair}: score {sc:.2f} {summ}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
        elif args.what == "compare":
            tuned = load_tuned(args.study or None)
            cands = {"current default (trained)": load_config()["control"]}
            cands.update({k: v["params"] for k, v in tuned.items()})
            table = {}
            for name, p in cands.items():
                res = evaluate(pool, "fast", cfg, p, test_set(), 40.0)
                boards = summarise(res[:12])
                rand = summarise(res[12:])
                allr = summarise(res)
                table[name] = {"boards": boards, "random": rand, "all": allr, "score": score(allr)}
                if name in tuned:
                    tuned[name]["test_score"] = score(allr)
                print(f"{name:28s} all {allr}\n{'':28s} boards {boards}\n{'':28s} random {rand}", flush=True)
            save((args.study + "_" if args.study else "") + "compare_fast", table)
        elif args.what == "validate":
            tuned = load_tuned(args.study or None)
            names = args.methods or []
            cands = {"current default (trained)": load_config()["control"]}
            cands.update({k: tuned[k]["params"] for k in names})
            runs = board_set() + random_set(12)
            old = OUT / f"{args.tag}.json"
            table = json.loads(old.read_text()) if old.exists() else {}
            for name, p in cands.items():
                if name in table:                   # done before (a stopped validation goes on)
                    continue
                t0 = time.time()
                res = evaluate(pool, "full", cfg, p, runs, args.seconds)
                table[name] = {"boards": summarise(res[:12]), "random": summarise(res[12:]), "all": summarise(res),
                               "runs": res}
                table[name]["score"] = score(table[name]["all"])
                print(f"{name:28s} all {table[name]['all']}\n{'':28s} boards {table[name]['boards']}"
                      f"\n{'':28s} random {table[name]['random']}  [{(time.time() - t0) / 60:.0f} min]", flush=True)
                save(args.tag, table)
        elif args.what == "recovery":
            tuned = load_tuned(args.study or None)
            pair = args.methods[0] if args.methods else max(tuned, key=lambda k: tuned[k]["test_score"]
                                                              if "test_score" in tuned[k] else tuned[k]["score"])
            print(f"recovery with {pair}", flush=True)
            table = recovery_study(pool, cfg, tuned[pair]["params"])
            save("recovery", {"method": pair, "table": table})


def load_tuned(tag: str | None = None) -> dict:
    """Tuned settings; with tag (e.g. 'phys'), only those of that study round."""
    found = {}
    pattern = f"{tag}_tuned_*.json" if tag else "tuned_*.json"     # (tuned_* never matches phys_tuned_*)
    for f in sorted(OUT.glob(pattern)):
        found.update(json.loads(f.read_text()))
    return found


if __name__ == "__main__":
    main()
