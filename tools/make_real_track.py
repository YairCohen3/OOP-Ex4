"""Make a simulator track from a top-down video of a real board ("real mat" mode).

    python tools/make_real_track.py samples/topdown_board1.mp4 --name board1

Film the board from above, with the car somewhere on it. The tool straightens two frames by
the board's corners (--frames), removes the car, finds the dashes and the center line, and
saves tracks/<name>.png and tracks/<name>.yaml. Then:  python run.py sim --track tracks/<name>.yaml
Choose two frames where the car is in different places.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from racer.sim.real_mat import board_from_video, save_track, track_from_board  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--name", default="board1")
    ap.add_argument("--frames", type=int, nargs=2, default=[540, 300])
    ap.add_argument("--road-width", type=float, default=2.9,
                    help="road width in camera heights (default 2.9, from the FPV calibration)")
    args = ap.parse_args()
    img = board_from_video(args.video, frames=tuple(args.frames))
    track, _ = track_from_board(img, road_width=args.road_width, name=args.name)
    path = save_track(track, ROOT / "tracks")
    print(f"Track length {track.length:.1f}, road width {track.road_width:.2f}, "
          f"dash {track.dash_len:.2f}, gap {track.gap_len:.2f}, line {track.line_width:.2f} (camera heights)")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
