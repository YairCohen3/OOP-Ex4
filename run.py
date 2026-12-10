"""The Amazing Race: autonomous FPV RC car.

Usage:
    python run.py video samples/white_4.mp4        overlay + commands for a recorded video
    python run.py video samples/white_4.mp4 --no-window
    python run.py video samples/white_4.mp4 --debug     also show what perception sees
    python run.py sim                                  drive the simulated car on random track 0
    python run.py sim --seed 5 --style dark --fast     another track, as fast as possible
    python run.py sim --track tracks/board1.yaml       the real white board #1
"""
from __future__ import annotations

import argparse
import sys

from racer.config import load_config
from racer.pipeline import run_sim, run_video


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous FPV RC car")
    parser.add_argument("--config", default=None, help="settings file (default: config.yaml)")
    sub = parser.add_subparsers(dest="mode", required=True)

    v = sub.add_parser("video", help="show and record the overlay for a recorded FPV video")
    v.add_argument("path", help="video file")
    v.add_argument("--profile", default=None, help="camera profile file (default: auto)")
    v.add_argument("--no-window", action="store_true", help="do not open a window")
    v.add_argument("--no-record", action="store_true", help="do not save the run")
    v.add_argument("--debug", action="store_true", help="show the bird's-eye view and status text")

    s = sub.add_parser("sim", help="drive the simulated car")
    s.add_argument("--seed", type=int, default=0, help="which random track (and car) to use")
    s.add_argument("--style", choices=["light", "dark", "random"], default=None, help="board style")
    s.add_argument("--track", default=None, help="a real board made by tools/make_real_track.py, "
                                                  "e.g. tracks/board1.yaml")
    s.add_argument("--duration", type=float, default=60.0, help="seconds (default 60)")
    s.add_argument("--fast", action="store_true", help="as fast as possible instead of real time")
    s.add_argument("--no-window", action="store_true", help="do not open a window")
    s.add_argument("--no-record", action="store_true", help="do not save the run")
    s.add_argument("--debug", action="store_true", help="show the bird's-eye view and status text")
    s.add_argument("--keep-going", action="store_true", help="do not stop when the car leaves the track")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.mode == "video":
        if args.profile:
            cfg["camera_profile"] = args.profile
        if args.debug:
            cfg["debug_overlay"] = True
        summary = run_video(args.path, cfg, show=False if args.no_window else None,
                            record=not args.no_record)
        print(f"Frames: {summary['frames']}   camera profile: {summary['profile']}")
        print(f"Processing: {summary['median_ms']:.1f} ms per frame (median), "
              f"up to {summary['fps_possible']:.0f} fps")
        print(f"Center line from dashes {summary['dashes_pct']:.0f}% / edges {summary['edges_pct']:.0f}% "
              f"/ not found {summary['none_pct']:.0f}% of frames")
        if summary["folder"]:
            print(f"Saved to: {summary['folder']}")
    if args.mode == "sim":
        if args.debug:
            cfg["debug_overlay"] = True
        track = None
        if args.track:
            from racer.sim.real_mat import load_track
            track = load_track(args.track)
        r = run_sim(cfg, seed=args.seed, style=args.style, duration=args.duration, track=track,
                    realtime=not args.fast, show=False if args.no_window else None,
                    record=not args.no_record, stop_on_exit=not args.keep_going)
        print(f"Track: {r['track']} ({r['style']})   time: {r['time']} s")
        print(f"Laps: {r['laps']}   laps per minute: {r['laps_per_min']}")
        print("Left the track: " + (f"YES, at {r['exit_time']} s" if r["exited"] else "no"))
        print(f"Distance from the center line: mean {r['mean_offset']}, max {r['max_offset']} "
              f"(road width {r['road_width']}, camera heights)")
        print(f"No line seen in {r['no_line_pct']}% of frames.  Processing {r['median_ms']:.1f} ms per frame")
        if r["folder"]:
            print(f"Saved to: {r['folder']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
