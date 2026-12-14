"""One simulation per board color (D70): pink, white and green boards, any floor.

    python tools/color_study.py eval [NAME=JSON_OVERRIDES ...] [--mode full|fast] [--colors pink,white,green]

For each color: the three real boards' shapes, both ways round, plus random boards like test day's,
each on its own random floor (racer/sim/boards.py), with cars drawn around ours. 60 s runs. A run
ends when the car drives off the board (D54); leaving the lane on the board is forgiven.
Prints, per color and overall: laps per minute, valid laps per minute (no exit in them), falls off
the board, lane exits per minute, runs stuck without a lap.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import control_study as cs  # noqa: E402
from fastscan import metrics  # noqa: E402

COLORS = ("pink", "white", "green")


def color_set(color: str, n_rand: int = 4, first: int = 0, car_first: int = 3000) -> list:
    """(track, car seed) runs for one board color: the real shapes both ways, and random boards."""
    runs = []
    k = first
    for shape in ("pink", "board1", "board2"):
        for rev in ("", "_r"):
            runs.append((f"col:{color}:{shape}:{k}{rev}", car_first + k))
            k += 1
    for i in range(n_rand):
        runs.append((f"col:{color}:rand:{k}{'_r' if i % 2 else ''}", car_first + k))
        k += 1
    return runs


def all_colors(colors=COLORS, n_rand=4, first=0) -> list:
    return [r for c in colors for r in color_set(c, n_rand, first)]


def report(name: str, res: list, colors) -> dict:
    out = {"all": metrics(res)}
    for c in colors:
        sub = [r for r in res if r["track"].startswith(f"col:{c}:")]
        if sub:
            out[c] = metrics(sub)
    print(f"{name:20s} all {out['all']}", flush=True)
    for c in colors:
        if c in out:
            print(f"{'':20s} {c:6s} {out[c]}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["eval"])
    ap.add_argument("variants", nargs="*", help="NAME=JSON control overrides (perception under 'perception')")
    ap.add_argument("--mode", default="full", choices=["full", "fast"])
    ap.add_argument("--colors", default=",".join(COLORS))
    ap.add_argument("--rand", type=int, default=4)
    ap.add_argument("--first", type=int, default=0, help="first seed (another value: another set of boards)")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--out", default=None, help="save the results here (runs/study/<out>.json)")
    a = ap.parse_args()
    colors = tuple(a.colors.split(","))
    cfg = cs.load_config()
    runs = all_colors(colors, a.rand, a.first)
    variants = a.variants or ["current="]
    table = {}
    with Pool(2) as pool:
        for arg in variants:
            name, _, js = arg.partition("=")
            over = json.loads(js) if js else {}
            per = over.pop("perception", None)
            p = {**cfg["control"], **over}
            if per:
                p["perception"] = per
            t0 = time.time()
            res = cs.evaluate(pool, a.mode, cfg, p, runs, a.duration)
            table[name] = {"summary": report(name, res, colors),
                           "runs": [{k: r.get(k) for k in ("track", "seed", "laps", "exits", "fell_off", "lap_times",
                                                           "exit_times", "lost")} for r in res]}
            print(f"{'':20s} [{time.time() - t0:.0f} s]", flush=True)
    if a.out:
        cs.save(a.out, table)


if __name__ == "__main__":
    main()
