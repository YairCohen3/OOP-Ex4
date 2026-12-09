"""The Amazing Race: autonomous FPV RC car.

Usage:
    python run.py video samples/white_4.mp4        overlay + commands for a recorded video
    python run.py video samples/white_4.mp4 --no-window
    python run.py video samples/white_4.mp4 --debug     also show what perception sees
"""
from __future__ import annotations

import argparse
import sys

from racer.config import load_config
from racer.pipeline import run_video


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
              f"/ previous line kept {summary['held_pct']:.0f}% / not found {summary['none_pct']:.0f}% of frames")
        if summary["folder"]:
            print(f"Saved to: {summary['folder']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
