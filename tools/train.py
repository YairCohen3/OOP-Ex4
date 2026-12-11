"""Training (SRS FR-11): search for the best controller parameters in the simulator.

    python tools/train.py                        default: 10 tracks x 20 s, 6 rounds of 10 tries
    python tools/train.py --tracks 6 --rounds 3  a quicker search
The best set so far is saved after every round, so a training that is stopped keeps its result.

How it works (a "cross-entropy" search, simple and robust):
  1. Start from the current parameters in config.yaml.
  2. Each round, try 10 parameter sets drawn around the current best guess.
  3. Drive every set on the same training tracks (seeds 0..N-1, never the held-out ones)
     with the same random cars, so the comparison is fair.
  4. Keep the 3 best, move the guess toward them and narrow the search. Repeat.

Score of one run: laps per minute, minus 100 if the car left the track. Averaged over the runs,
one exit still costs more than any speed gain, so sets that never leave the track always win
(an exit fails the run in class, D10). The score of a parameter set is the mean over tracks.

The best set is saved to trained/control.yaml, which the controller then uses (FR-3.6).
Same seed, same result (FR-11.4).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from racer.config import load_config  # noqa: E402
from racer.pipeline import run_sim  # noqa: E402

# parameter: (lowest, highest) allowed
SPACE = {
    "lookahead_base": (1.0, 4.0),
    "lookahead_time": (0.0, 0.8),
    "max_speed": (2.5, 14.0),
    "min_speed": (1.0, 4.0),
    "react_time": (0.2, 1.5),
    "vis_margin": (0.0, 2.5),
    "lat_accel": (3.0, 40.0),
    "plan_time": (0.2, 2.0),
    "speed_kp": (0.5, 6.0),
    "speed_ki": (0.5, 8.0),
    "accel": (15.0, 120.0),
    "slow_down_gain": (1.0, 6.0),
    "wheel_rate": (150.0, 800.0),
    "recovery_time": (0.0, 3.0),
}
# kept from the current settings when saving (the methods chosen by the control study, D40)
METHOD_KEYS = ["steering", "speed_mode", "decel_rate", "unknown_factor", "mpc_horizon", "mpc_switch",
               "mpc_heading", "mpc_change", "recovery_time", "recovery_speed"]
# Per run. The score of a set is the mean over N runs, so each exit costs EXIT_PENALTY / N on it.
# With 100 and 10 runs, one exit costs 10 laps/min: more than the whole typical score, so a set
# that never leaves the track always beats a faster set that does.
EXIT_PENALTY = 100.0


def fix(p: dict) -> dict:
    """Keep a parameter set sensible."""
    for k, (lo, hi) in SPACE.items():
        p[k] = float(np.clip(p[k], lo, hi))
    p["min_speed"] = min(p["min_speed"], p["max_speed"])
    return p


def save(best: dict, best_score: float, history: list, args, final: bool):
    """Save the best set so far (after every round, so a stopped training keeps its result)."""
    out = ROOT / "trained"
    out.mkdir(exist_ok=True)
    meta = {"trained": datetime.now().isoformat(timespec="seconds"), "score": round(best_score, 3),
            "tracks": args.tracks, "seconds": args.seconds, "rounds": args.rounds, "tries": args.tries,
            "seed": args.seed, "finished": final}
    with open(out / "control.yaml", "w", encoding="utf-8") as f:
        f.write("# Controller parameters found by tools/train.py. Delete this file to use config.yaml's.\n")
        # only the trained parameters: the car's measured numbers (wheelbase, steering limits,
        # delay...) stay in config.yaml, so that updating them there takes effect
        kept = {k: best[k] for k in METHOD_KEYS if k in best}      # the chosen methods (D40)
        yaml.safe_dump({"training": meta, "control": {**kept, **{k: round(float(best[k]), 3) for k in SPACE}}}, f,
                       sort_keys=False)
    (out / "history.json").write_text(json.dumps(history, indent=2))


def run_one(job):
    cfg, params, seed, seconds = job
    r = run_sim(cfg, seed=seed, duration=seconds, realtime=False, show=False, record=False,
                params=params)
    score = r["laps_per_min"] - (EXIT_PENALTY if r["exited"] else 0.0)
    return seed, score, r["exited"], r["laps_per_min"]


def evaluate(pool, cfg, params, seeds, seconds):
    jobs = [(cfg, params, s, seconds) for s in seeds]
    res = pool.map(run_one, jobs)
    scores = [r[1] for r in res]
    return float(np.mean(scores)), sum(r[2] for r in res), float(np.mean([r[3] for r in res]))


def main():
    ap = argparse.ArgumentParser(description="Train the controller in the simulator")
    ap.add_argument("--tracks", type=int, default=10, help="training tracks (seeds 0..N-1)")
    ap.add_argument("--seconds", type=float, default=20.0, help="seconds per run")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--tries", type=int, default=10, help="parameter sets per round")
    ap.add_argument("--keep", type=int, default=3, help="best sets kept per round")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config(trained=False)       # always start from config.yaml
    base = dict(cfg.get("control", {}))
    rng = np.random.default_rng(args.seed)
    keys = list(SPACE)
    mean = np.array([base.get(k, sum(SPACE[k]) / 2) for k in keys], float)
    std = np.array([(SPACE[k][1] - SPACE[k][0]) * 0.25 for k in keys])
    seeds = list(range(args.tracks))
    history = []
    t0 = time.time()

    with Pool(args.workers) as pool:
        start = fix({**base})
        best_score, exits, lpm = evaluate(pool, cfg, start, seeds, args.seconds)
        best = start
        print(f"start: score {best_score:.2f}  (laps/min {lpm:.2f}, exits {exits}/{len(seeds)})", flush=True)
        history.append({"round": 0, "score": best_score, "exits": exits, "params": start})

        for rnd in range(1, args.rounds + 1):
            tried = []
            for _ in range(args.tries):
                vec = mean + rng.normal(0, 1, len(keys)) * std
                p = fix({**base, **dict(zip(keys, vec))})
                score, exits, lpm = evaluate(pool, cfg, p, seeds, args.seconds)
                tried.append((score, exits, lpm, p))
                if score > best_score:
                    best_score, best = score, p
            tried.sort(key=lambda t: -t[0])
            elite = np.array([[t[3][k] for k in keys] for t in tried[:args.keep]])
            mean = 0.5 * mean + 0.5 * elite.mean(axis=0)
            std = np.maximum(0.6 * std + 0.4 * elite.std(axis=0), 0.03 * np.array([h - l for l, h in SPACE.values()]))
            top = tried[0]
            print(f"round {rnd}: best this round {top[0]:.2f} (laps/min {top[2]:.2f}, exits {top[1]}/{len(seeds)})"
                  f"   best so far {best_score:.2f}   [{(time.time() - t0) / 60:.0f} min]", flush=True)
            history.append({"round": rnd, "score": top[0], "exits": top[1], "params": top[3]})
            if best is not start:
                save(best, best_score, history, args, final=rnd == args.rounds)

    if best is start:
        print("\nNothing beat the starting values; trained/control.yaml not written.")
    else:
        print(f"\nBest score {best_score:.2f}. Saved {ROOT / 'trained' / 'control.yaml'}")


if __name__ == "__main__":
    main()
