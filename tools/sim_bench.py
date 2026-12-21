"""Simulator experiment (20 Dec. 2026): the full pipeline (perception + controller) on simulated boards with
the recalibrated car, several variants side by side. Each variant: {"control": {...}, "sim": {...}}; the
environment variable PERO adds perception overrides to every run.

    BOARD=pink_race TRACKS=real_pink_r+68,col:pink:rand:1_cw python tools/sim_bench.py '{"base":{}, "fast":{"control":{"max_speed":5.8}}}' 1,3,4,5 100

Per variant: exits per run, falls off the board, clean first laps, clean progress (laps before the first
exit), laps per minute, processing time, time of the first exit. Fewer exits and later first exits are
better; the runs differ by random car, light and camera, so compare variants on the same seeds.
(u_lock_count_scale 0.83 in the variants: the simulated car's turn count differs from the real one's.)"""
import json, sys, time
from multiprocessing import Pool
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/tools")
from racer.config import load_config, apply_board
import control_study as cs

TRACK = __import__("os").environ.get("TRACK", "real_pink_r")

def bench_pass(r, laps_needed=3, max_exit=1.5):
    """(passes, laps completed, exits longer than max_exit within the first laps_needed laps)."""
    lt = r.get("lap_times") or []; laps = r.get("laps", len(lt))
    end = lt[laps_needed - 1] if len(lt) >= laps_needed else r.get("time", 1e9)
    long_ex = sum(1 for t0, d in zip(r.get("exit_times", []), r.get("exit_durations", []))
                  if t0 <= end and d > max_exit)
    return (laps >= laps_needed and not r.get("fell_off") and long_ex == 0), laps, long_ex


def stop_before(r, laps_needed=3):
    """21 Dec. 2026 (loop, cycle 8): the first time the real car would have stopped and waited for G (run_sim
    car_stops: no line for too long, or the board's border ahead) before the 3rd lap's end, or None. Printed beside
    the owner's bar, not part of it."""
    lt = r.get("lap_times") or []
    end = lt[laps_needed - 1] if len(lt) >= laps_needed else r.get("time", 1e9)
    return next((s for s in r.get("car_stops") or [] if s[0] <= end), None)


def job(a):
    name, over, sim_over, seed, dur = a
    over = dict(over); per_over = over.pop("perception", {}); tname = over.pop("_t", TRACK)
    per_over = {**per_over, **json.loads(__import__("os").environ.get("PERO", "{}"))}
    cfg = apply_board(load_config(None), __import__("os").environ.get("BOARD", "pink"))
    sim_over = dict(sim_over); oco = sim_over.pop("our_car_over", None)
    cfg["sim"] = {**cfg.get("sim", {}), **sim_over}
    if oco:
        cfg["sim"]["our_car"] = {**cfg["sim"].get("our_car", {}), **oco}
    cfg["perception"] = {**cfg.get("perception", {}), **per_over}
    params = {**cfg["control"], **over}
    from racer.pipeline import run_sim
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        r = run_sim(cfg, seed=seed, duration=dur, realtime=False, show=False, record=False,
                    params=params, track=cs.get_track(tname))
    return name, seed, r

if __name__ == "__main__":
    variants = json.loads(sys.argv[1]); seeds = [int(x) for x in sys.argv[2].split(",")]; dur = float(sys.argv[3])
    tracks = __import__("os").environ.get("TRACKS")
    if tracks:
        jobs = [(n, {**v.get("control", {}), "_t": t}, v.get("sim", {}), s, dur) for n, v in variants.items() for t in tracks.split(",") for s in seeds]
    else:
        jobs = [(n, v.get("control", {}), v.get("sim", {}), s, dur) for n, v in variants.items() for s in seeds]
    t = time.time()
    with Pool(2) as pool:
        res = pool.map(job, jobs)
    for n in variants:
        rs = [r for m, s, r in res if m == n]
        ex = [r["exits"] for r in rs]; fell = [bool(r.get("fell_off")) for r in rs]
        print(f"{n:22s} exits {ex} fell {sum(fell)}  clean_first_lap {sum(bool(r.get('clean_lap')) for r in rs)}/{len(rs)}"
              f"  clean {[r["clean_progress"] for r in rs]} prog {[r["laps_per_min"] for r in rs]}  ms {[round(r["median_ms"]) for r in rs]}  first_exit {[r['exit_time'] for r in rs]}")
    if __import__("os").environ.get("OUT"):   # 20 Dec. 2026: every run's summary, to find its exits later
        json.dump([[m, s, r] for m, s, r in res], open(__import__("os").environ["OUT"], "w"), default=str)
    # 20 Dec. 2026: the owner's bar - a run passes if it completes 3 laps without falling off the board and
    # every exit up to the end of the 3rd lap is small (back on the road by itself within 1.5 s)
    print("pass bar: 3 laps, no fall, every exit in them back on the road within 1.5 s")
    for n in variants:
        rows = [(s, r) for m, s, r in res if m == n]
        cells = []
        for s, r in rows:
            p, laps, long_ex = bench_pass(r)
            cells.append(f"{r.get('track', '?')[:10]}/{s}:{'PASS' if p else 'fail'}(laps {laps}, long exits {long_ex}"
                         f"{', FELL' if r.get('fell_off') else ''}"
                         f"{', the real car stops at %.0f s: %s' % tuple(stop_before(r)) if stop_before(r) else ''})")
        print(f"{n:22s} passing {sum(bench_pass(r)[0] for s, r in rows)}/{len(rows)}, without a stop "
              f"{sum(bench_pass(r)[0] and not stop_before(r) for s, r in rows)}/{len(rows)}  " + "  ".join(cells))
        print(f"{'':22s} exit durations {[r.get('exit_durations') for s, r in rows]}")
    print("seconds", round(time.time() - t))
