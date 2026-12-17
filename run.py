"""The Amazing Race: autonomous FPV RC car.

Usage:
    python run.py video samples/white_4.mp4        overlay + commands for a recorded video
    python run.py video samples/white_4.mp4 --no-window
    python run.py video samples/white_4.mp4 --debug     also show what perception sees
    python run.py sim                                  drive the simulated car on random track 0
    python run.py sim --seed 5 --style dark --fast     another track, as fast as possible
    python run.py sim --track tracks/board1.yaml       the real white board #1
    python run.py car                                  drive the real car (G go, SPACE stop, Q quit)
    python run.py car --calibrate                      the calibration drive: measures the car (D42)
    python run.py car --manual                         keyboard driving, to check directions and trim
    python run.py car --dry-run --video run.mp4        the real-car loop on a video, nothing sent
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from racer.config import load_config
from racer.pipeline import run_car, run_sim, run_video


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
    s.add_argument("--stop-on-exit", action="store_true",
                   help="stop at the first exit from the lane (default: go on; only driving off the board ends a run, D54)")

    c = sub.add_parser("car", help="drive the real car (video over RTSP, commands over UDP, as in the "
                                    "course's starting point)")
    c.add_argument("--calibrate", action="store_true", help="the calibration drive: measures the car (D42)")
    c.add_argument("--manual", action="store_true", help="keyboard driving (A/D steer, W/S speed, X stop)")
    c.add_argument("--go", action="store_true", help="start driving at once (default: wait for G)")
    c.add_argument("--duration", type=float, default=None, help="stop after this many seconds of driving")
    c.add_argument("--dry-run", action="store_true", help="send nothing to the car")
    c.add_argument("--video", default=None, help="a recorded video instead of the car's stream (with --dry-run)")
    c.add_argument("--profile", default=None, help="camera profile file (default: auto)")
    c.add_argument("--no-window", action="store_true", help="do not open a window")
    c.add_argument("--no-record", action="store_true", help="do not save the run")
    c.add_argument("--debug", action="store_true", help="show the bird's-eye view and status text")

    w = sub.add_parser("web", help="drive the real car from a web page (and film it from above with a phone)")
    w.add_argument("--port", type=int, default=8000, help="the page on this laptop (default 8000)")
    w.add_argument("--https-port", type=int, default=8443, help="the phone's page, https (default 8443)")
    w.add_argument("--dry-run", action="store_true", help="send nothing to the car")
    w.add_argument("--video", default=None, help="a recorded video instead of the car's stream (implies --dry-run)")
    w.add_argument("--profile", default=None, help="camera profile file (default: auto)")
    w.add_argument("--debug", action="store_true", help="the bird's-eye view and status text in the picture")
    w.add_argument("--no-browser", action="store_true", help="do not open the page")

    for sp in (v, s, c, w):
        sp.add_argument("--board", default=None,
                        help="a board's settings from boards/<name>.yaml (D68), e.g. pink, board1, board2")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if getattr(args, "board", None) and args.mode != "web":
        from racer.config import apply_board
        cfg = apply_board(cfg, args.board)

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
                    record=not args.no_record, stop_on_exit=args.stop_on_exit)
        print(f"Track: {r['track']} ({r['style']})   time: {r['time']} s")
        minutes = max(r["time"], 1e-6) / 60
        print(f"Laps: {r['laps']} ({r['laps'] / minutes:.2f} per minute)   "
              f"valid laps, no exit in them: {r['valid_laps_per_min']:.2f} per minute (D49)")
        print("Left the lane: " + (f"{r['exits']} times, first at {r['exit_time']} s" if r["exited"] else "no")
              + ("   DROVE OFF THE BOARD at " + str(r["fell_time"]) + " s (run over)" if r.get("fell_off") else ""))
        print(f"Distance from the center line: mean {r['mean_offset']}, max {r['max_offset']} "
              f"(road width {r['road_width']}, camera heights)")
        print(f"No line seen in {r['no_line_pct']}% of frames.  Processing {r['median_ms']:.1f} ms per frame")
        if r["folder"]:
            print(f"Saved to: {r['folder']}")
    if args.mode == "web":
        from racer.web.server import serve
        if args.profile:
            cfg["camera_profile"] = args.profile
        if args.debug:
            cfg["debug_overlay"] = True
        serve(cfg, board=args.board, port=args.port, https_port=args.https_port,
              dry_run=args.dry_run or bool(args.video), video=args.video, open_browser=not args.no_browser)
        return 0
    if args.mode == "car":
        if args.profile:
            cfg["camera_profile"] = args.profile
        if args.debug:
            cfg["debug_overlay"] = True
        source = None
        if args.video:
            from racer.sources import VideoFileSource
            source = VideoFileSource(args.video)
        mode = "calibrate" if args.calibrate else ("manual" if args.manual else "auto")
        r = run_car(cfg, mode, source=source, show=False if args.no_window else None,
                    record=not args.no_record, duration=args.duration, go=args.go,
                    dry_run=args.dry_run or bool(args.video))
        print(f"Stopped ({r['stopped']}). Frames: {r['frames']}, lost frames: {r['lost_frames']}, "
              f"packets sent: {r['packets_sent']}, processing {r['median_ms']:.1f} ms per frame, "
              f"no line in {r['no_line_pct']}% of frames")
        if "settings" in r:
            import yaml
            print("\nThe car's numbers (copy into config.yaml):")
            print(yaml.safe_dump(r["settings"], sort_keys=False))
        if r["folder"]:
            print(f"Saved to: {r['folder']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
