"""Tune our car's controller on the boards by color (D70): cross-entropy search in the fast simulator.

    python tools/color_tune.py ROUNDS TRIES [--runs N] [--seed S]

Training boards: the real boards' shapes and random boards like them, driven clockwise (D70: the
way we put the car down, most turns right), each on a random floor, with cars drawn around ours (racer/sim/boards.py). The fast
simulator does not draw pictures, so the board's color does not matter there; it matters in the
full simulator, where tools/color_study.py checks the result per color.

Score (the goal, D70): laps per minute, counted along the road (driving off the lane on the board is
forgiven), minus 3 for every run that ends off the board (the car cannot climb back).
Training seeds 500+; the check sets (tools/color_study.py) use 0-99 and 100-199.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import control_study as cs  # noqa: E402
from color_study import all_colors  # noqa: E402
from fastscan import metrics  # noqa: E402

SPACE = {
    "max_speed": (2.0, 6.5), "min_speed": (1.0, 3.0),
    "fear_base": (1.0, 4.0), "fear_time": (0.3, 2.0), "fear_soft": (0.1, 1.0), "fear_hard": (0.0, 0.3),
    "fear_weight": (5.0, 80.0), "goal_offset": (0.0, 1.0), "goal_heading": (0.0, 3.0), "progress_reach": (0.8, 2.0),
    "corridor_change": (0.2, 4.0), "fear_slow": (0.1, 0.8), "goal_effort": (0.5, 4.0),
    "border_stop": (1.0, 3.0), "decel_rate": (0.3, 3.0), "lat_accel": (0.3, 3.0), "latency": (0.15, 0.5),
    "wheel_rate": (150.0, 600.0), "wheel_tau": (0.0, 0.2), "accel": (5.0, 40.0),
    "floor_slow": (0.05, 0.4), "floor_stop": (0.2, 0.9),
    "reverse_escape": (0.0, 1.0),          # > 0.5: back up and drive on after a stop at the board's border
    "floor_arc_len": (1.0, 3.5),           # perception: how far along the turn the floor is looked for
    "active_brake": (0.0, 1.5),            # brake with backward pulses when this much too fast (D70; < 0.1: off)
    "active_brake_pct": (15.0, 60.0),
    "unknown_factor": (0.5, 2.0),
}
# the corner-hugging line (D71)
RACE_SPACE = {
    "race_margin": (0.0, 0.4), "race_aim": (0.4, 0.9), "race_center": (0.0, 0.4), "race_end": (0.0, 1.0),
    "race_extend": (0.0, 6.0), "race_horizon": (6.0, 14.0),
    "min_speed": (1.5, 4.5), "max_speed": (3.0, 7.0), "decel_rate": (0.5, 4.0),
    "race_fast_below": (0.2, 0.6), "race_slow_above": (0.6, 1.0),
    "lookahead_base": (0.6, 2.5), "lookahead_time": (0.0, 0.6), "latency": (0.1, 0.5),
    "corridor_keep": (12.0, 80.0), "wheel_rate": (200.0, 800.0),
}
PERCEPTION = {"floor_arc_len", "corridor_keep"}


def to_params(base, keys, vec) -> dict:
    p = {**base, **{k: float(v) for k, v in zip(keys, vec) if k not in PERCEPTION}}
    p["min_speed"] = min(p["min_speed"], p["max_speed"])
    p["fear_hard"] = min(p["fear_hard"], p["fear_soft"])
    p["reverse_escape"] = bool(p.get("reverse_escape", 0.0) > 0.5)
    if p.get("active_brake", 0.0) < 0.1:
        p["active_brake"] = 0.0
    p["perception"] = {k: float(v) for k, v in zip(keys, vec) if k in PERCEPTION}
    return p


SCORE = "progress"


def score(res) -> tuple[float, dict]:
    m = metrics(res)
    lpm = float(np.mean([r["laps_per_min"] for r in res]))
    m["progress_pm"] = round(lpm, 3)
    if SCORE == "clean":
        # D71: laps per minute (along the road) that count only while the car stays inside the
        # lines: each exit costs half a lap, a fall three
        return lpm - 0.5 * m["exits_pm"] - 3.0 * m["fell"] / len(res), m
    return lpm - 3.0 * m["fell"] / len(res), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rounds", type=int)
    ap.add_argument("tries", type=int)
    ap.add_argument("--rand", type=int, default=4, help="random boards per set")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--duration", type=float, default=50.0)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--tag", default="", help="suffix of the saved best file")
    ap.add_argument("--space", default="control", choices=["control", "race"])
    ap.add_argument("--score", default="progress", choices=["progress", "clean"])
    ap.add_argument("--base", default=None, help="JSON file of settings every try starts from")
    ap.add_argument("--mode", default="fast", choices=["fast", "full"], help="full: the simulator with pictures (slow)")
    ap.add_argument("--resume", default=None, help="start from these parameters (a color_tune_best.json)")
    a = ap.parse_args()
    cfg = cs.load_config()
    # all three colors' shapes both ways, one board of each on its own floor: 21 runs
    # the fast simulator draws no pictures: one color's boards are enough (the shapes, both ways)
    from color_study import color_set
    runs = color_set("pink", n_rand=a.rand, first=500) + ([] if a.space == "race" else
                                                           color_set("white", n_rand=0, first=520))
    global SCORE
    SCORE = a.score
    space = RACE_SPACE if a.space == "race" else SPACE
    keys = list(space)
    lo = np.array([space[k][0] for k in keys])
    hi = np.array([space[k][1] for k in keys])
    base = dict(cfg["control"])
    if a.base:
        extra = json.load(open(a.base))
        per = extra.pop("perception", {})
        base.update(extra)
        cfg["perception"] = {**cfg["perception"], **per}
    mean = np.clip(np.array([float(base.get(k, cfg["perception"].get(k, (space[k][0] + space[k][1]) / 2)))
                             for k in keys]), lo, hi)
    std = (hi - lo) * 0.2
    if a.resume:
        prev = json.load(open(a.resume))["params"]
        mean = np.clip(np.array([float(prev.get(k, m)) for k, m in zip(keys, mean)]), lo, hi)
        std = (hi - lo) * 0.12
    rng = np.random.default_rng(a.seed)
    best, best_s, best_m = None, -1e9, None
    out = ROOT / "runs" / "study"
    out.mkdir(parents=True, exist_ok=True)
    with Pool(2) as pool:
        for rnd in range(a.rounds + 1):
            cands = [mean] if rnd == 0 else [np.clip(mean + rng.normal(0, 1, len(keys)) * std, lo, hi)
                                             for _ in range(a.tries)]
            scored = []
            t0 = time.time()
            for vec in cands:
                p = to_params(base, keys, vec)
                if a.space == "race":
                    p["min_speed"] = min(p["min_speed"], p["max_speed"])
                    p["race_slow_above"] = max(p["race_slow_above"], p["race_fast_below"] + 0.05)
                res = cs.evaluate(pool, a.mode, cfg, p, runs, a.duration)
                sc, m = score(res)
                scored.append((sc, vec, m))
                if sc > best_s:
                    best, best_s, best_m = p, sc, m
                    json.dump({"params": {k: best.get(k, best["perception"].get(k)) for k in keys}, "score": best_s, "metrics": best_m,
                               "round": rnd}, open(out / f"color_tune_best{a.tag}.json", "w"), indent=1, default=float)
            scored.sort(key=lambda t: -t[0])
            if rnd > 0:
                elite = np.array([t[1] for t in scored[:a.keep]])
                mean = 0.5 * mean + 0.5 * elite.mean(axis=0)
                std = np.maximum(0.6 * std + 0.4 * elite.std(axis=0), 0.03 * (hi - lo))
            print(f"round {rnd}: best {scored[0][0]:.3f} {scored[0][2]}  overall {best_s:.3f} "
                  f"[{time.time() - t0:.0f} s]", flush=True)
    print("BEST", json.dumps({k: float(best.get(k, best["perception"].get(k))) for k in keys}), flush=True)


if __name__ == "__main__":
    main()
