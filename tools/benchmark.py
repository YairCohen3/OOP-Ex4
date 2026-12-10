"""Benchmark in the simulator (SRS FR-12.1).

    python tools/benchmark.py                   20 held-out tracks, 60 s each
    python tools/benchmark.py --tracks 5 --seconds 30

Held-out tracks are seeds 1000 and up; training never uses them. Each run draws its
own random car, latency and camera imperfections (same seed = same run, FR-11.4).
Results are printed and saved to runs/benchmark_<date>_<time>.json (FR-12.3).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from racer.config import load_config  # noqa: E402
from racer.pipeline import run_sim  # noqa: E402

HELD_OUT_FIRST = 1000


def benchmark(cfg, tracks=20, seconds=60.0, first=HELD_OUT_FIRST, params=None, verbose=True):
    results = []
    for seed in range(first, first + tracks):
        r = run_sim(cfg, seed=seed, duration=seconds, realtime=False, show=False, record=False,
                    params=params)
        results.append(r)
        if verbose:
            status = f"LEFT TRACK at {r['exit_time']}s" if r["exited"] else "ok"
            print(f"track {seed} ({r['style']:6s} road {r['road_width']:.1f}): "
                  f"{r['laps_per_min']:5.2f} laps/min  {status:22s} mean offset {r['mean_offset']:.2f}  "
                  f"no line {r['no_line_pct']:.0f}%")
    ok = [r for r in results if not r["exited"]]
    summary = {
        "tracks": len(results),
        "exits": len(results) - len(ok),
        "laps_per_min_mean": float(np.mean([r["laps_per_min"] for r in results])),
        "laps_per_min_no_exit": float(np.mean([r["laps_per_min"] for r in ok])) if ok else 0.0,
        "mean_offset": float(np.mean([r["mean_offset"] for r in results])),
    }
    return summary, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--first", type=int, default=HELD_OUT_FIRST)
    args = ap.parse_args()
    cfg = load_config()
    summary, results = benchmark(cfg, args.tracks, args.seconds, args.first)
    print(f"\nTracks: {summary['tracks']}   left the track: {summary['exits']}   "
          f"laps per minute: {summary['laps_per_min_mean']:.2f} "
          f"(runs without exit: {summary['laps_per_min_no_exit']:.2f})")
    out = ROOT / cfg.get("recordings_folder", "runs") / f"benchmark_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    clean = [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in results]
    out.write_text(json.dumps({"summary": summary, "control": cfg.get("control"), "runs": clean}, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
