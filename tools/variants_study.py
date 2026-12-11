"""Compare settings in the full simulator by valid laps per minute (laps with no exit in them, per
scheduled minute: a car lost early drives no more laps), then exits per minute.
Usage: variants.py SET NAME [NAME...]   SET = main (the validation set) | indep (other cars and tracks)"""
import sys, json, time
import pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from multiprocessing import Pool
import control_study as cs
from racer.sim.simulator import valid_laps

VARIANTS = {
    "A_guard_only":  ({"use_motion_hint": False}, {}),
    "B_hint_crawl":  ({}, {}),
    "C_hint_nocrawl": ({}, {"memory_crawl": False}),
    "D_hint_smartcrawl": ({}, {"crawl_below": 0.4}),
    "E_nohint_nocrawl": ({"use_motion_hint": False}, {"memory_crawl": False}),
    "F_latch4": ({}, {"turn_latch": True, "latch_frames": 4}),
    "G_latch12": ({}, {"turn_latch": True, "latch_frames": 12}),
    "H_surround90": ({"dash_surround": 0.9}, {}),
    "I_surround80": ({"dash_surround": 0.8}, {}),
    "R_current": ({}, {}),
    "S_floor": ({"use_floor": True}, {"floor_guard": True}),
    "B0_nofilter": ({"dash_surround": 0.0}, {}),
}

def metrics(res, seconds=60):
    T = len(res) * seconds / 60
    vl = sum(valid_laps(r["lap_times"], r["exit_times"]) for r in res)
    return {"valid_lpm": round(vl / T, 3), "exits_pm": round(sum(r["exits"] for r in res) / T, 3),
            "laps_pm": round(sum(r["laps"] for r in res) / T, 3), "lost": sum(bool(r["lost"]) for r in res),
            "fell_off": sum(bool(r.get("fell_off")) for r in res),
            "clean_first_lap": sum(bool(r["clean_lap"]) for r in res)}

if __name__ == "__main__":
    which, names = sys.argv[1], sys.argv[2:]
    cfg = cs.load_config()
    if which == "main":
        runs = cs.board_set() + cs.random_set(12)
    else:
        runs = cs.board_set(cars=(3000, 3001, 3002)) + cs.random_set(12, first=5000)
    tag = sys.argv[0] and __import__("os").environ.get("VTAG", "")
    out_f = cs.OUT / f"variants_{which}{tag}.json"
    table = json.loads(out_f.read_text()) if out_f.exists() else {}
    with Pool(2) as pool:
        for name in names:
            if name in table:
                continue
            per, ctl = VARIANTS[name]
            params = {**cfg["control"], **ctl}
            if per:
                params["perception"] = per
            t0 = time.time()
            res = cs.evaluate(pool, "full", cfg, params, runs, 60)
            table[name] = {"all": metrics(res), "boards": metrics(res[:12]), "random": metrics(res[12:]), "runs": res}
            out_f.write_text(json.dumps(table, default=float))
            print(name, "all", table[name]["all"], "| boards", table[name]["boards"], f"[{(time.time()-t0)/60:.0f} min]", flush=True)
