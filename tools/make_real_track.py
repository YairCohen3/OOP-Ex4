"""Make a simulator track from a photo (preferred) or a top-down video of a real board ("real mat" mode).

    python tools/make_real_track.py photo.jpg --name board2 --corners 157 322 910 428 866 1322 134 1346
    python tools/make_real_track.py samples/topdown_board1.mp4 --name board1

Photo: give the board's four corners in the photo (top-left, top-right, bottom-right, bottom-left,
as x y pairs) and its size (--size, default 70 100 cm). The track then has the true scale.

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

from racer.sim.real_mat import board_from_photo, board_from_video, save_track, track_from_board  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--name", default="board1")
    ap.add_argument("--frames", type=int, nargs=2, default=[540, 300])
    ap.add_argument("--road-width", type=float, default=2.9,
                    help="video only: road width in camera heights (default 2.9, from the FPV calibration)")
    ap.add_argument("--corners", type=float, nargs=8, default=None, help="photo: the board's 4 corners")
    ap.add_argument("--size", type=float, nargs=2, default=[70, 100], help="photo: board width and height, cm")
    args = ap.parse_args()
    if args.corners:
        c = args.corners
        img = board_from_photo(args.video, [c[0:2], c[2:4], c[4:6], c[6:8]], size_cm=tuple(args.size))
        track, _ = track_from_board(img, name=args.name, mm_per_px=1.0)
    else:
        img = board_from_video(args.video, frames=tuple(args.frames))
        track, _ = track_from_board(img, road_width=args.road_width, name=args.name)
    path = save_track(track, ROOT / "tracks")
    print(f"Track length {track.length:.1f}, road width {track.road_width:.2f}, "
          f"dash {track.dash_len:.2f}, gap {track.gap_len:.2f}, line {track.line_width:.2f} (camera heights)")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
