"""Tune for laps per minute under the strict rules (D54/D55): fast simulator with the floor guard (from truth),
score = laps/min - 2 x falls per run - 0.1 x exits/min. Cross-entropy as control_study.tune."""
import sys, json, time
import pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import numpy as np
from multiprocessing import Pool
import control_study as cs
from fastscan import metrics

def score(m, n):
    return m["laps_pm"] - 2.0 * m["fell"] / n - 0.1 * m["exits_pm"]

if __name__ == "__main__":
    rounds, tries, keep = int(sys.argv[1]), int(sys.argv[2]), 3
    cfg = cs.load_config()
    runs = cs.board_set(cars=(2000, 2001, 2002, 2003, 2004, 2005)) + cs.random_set(24)
    space = {**cs.space_for("mpc", "profile"), "floor_slow": (0.05, 0.4), "floor_stop": (0.4, 0.95)}
    keys = list(space); lo = np.array([space[k][0] for k in keys]); hi = np.array([space[k][1] for k in keys])
    base = dict(cfg["control"])
    mean = np.clip(np.array([float(base.get(k, (space[k][0] + space[k][1]) / 2)) for k in keys]), lo, hi)
    std = (hi - lo) * 0.2
    rng = np.random.default_rng(7)
    best, best_s, hist = None, -1e9, []
    with Pool(2) as pool:
        for rnd in range(rounds + 1):
            cands = [mean] if rnd == 0 else [np.clip(mean + rng.normal(0, 1, len(keys)) * std, lo, hi) for _ in range(tries)]
            scored = []
            for vec in cands:
                p = {**base, **dict(zip(keys, map(float, vec)))}
                p["min_speed"] = min(p["min_speed"], p["max_speed"])
                res = cs.evaluate(pool, "fast", cfg, p, runs, 60)
                m = metrics(res); sc = score(m, len(res))
                scored.append((sc, vec, m))
                if sc > best_s:
                    best, best_s = p, sc
                    json.dump({"params": best, "score": best_s, "metrics": m}, open(ROOT / "runs" / "safety_tune_best.json", "w"), default=float)
            scored.sort(key=lambda t: -t[0])
            if rnd > 0:
                elite = np.array([t[1] for t in scored[:keep]])
                mean = 0.5 * mean + 0.5 * elite.mean(axis=0)
                std = np.maximum(0.6 * std + 0.4 * elite.std(axis=0), 0.03 * (hi - lo))
            print(f"round {rnd}: best {scored[0][0]:.3f} {scored[0][2]}  overall {best_s:.3f}", flush=True)
    print("BEST", json.dumps({k: round(float(best[k]), 3) for k in keys}), flush=True)
