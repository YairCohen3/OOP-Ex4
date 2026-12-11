"""Fast-mode scan of control variants under the board rules (D54): boards x 6 cars + 24 random tracks, 60 s.
Usage: fastscan.py NAME=JSON_OVERRIDES ..."""
import sys, json, time
import pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from multiprocessing import Pool
import control_study as cs
from racer.sim.simulator import valid_laps

def metrics(res, seconds=60):
    T = len(res) * seconds / 60
    return {"laps_pm": round(sum(r["laps"] for r in res) / T, 3), "fell": sum(bool(r.get("fell_off")) for r in res),
            "exits_pm": round(sum(r["exits"] for r in res) / T, 2),
            "valid_pm": round(sum(valid_laps(r["lap_times"], r["exit_times"]) for r in res) / T, 3),
            "stuck": sum(1 for r in res if r["laps"] == 0 and not r.get("fell_off"))}

if __name__ == "__main__":
    cfg = cs.load_config()
    runs = cs.board_set(cars=(2000, 2001, 2002, 2003, 2004, 2005)) + cs.random_set(24)
    with Pool(2) as pool:
        for arg in sys.argv[1:]:
            name, _, js = arg.partition("=")
            over = json.loads(js) if js else {}
            per = over.pop("perception", None)
            p = {**cfg["control"], **over}
            if per: p["perception"] = per
            t0 = time.time()
            res = cs.evaluate(pool, "fast", cfg, p, runs, 60)
            print(f"{name:22s} all {metrics(res)} | boards {metrics(res[:24])} | random {metrics(res[24:])} [{time.time()-t0:.0f}s]", flush=True)
