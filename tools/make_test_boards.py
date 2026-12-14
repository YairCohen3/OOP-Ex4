"""The three boards we drive on, as simulator tracks with their floors (D69).

    python tools/make_test_boards.py

From tracks/board1.yaml, tracks/board2.yaml (made from photos earlier, at a 4 cm camera height:
scaled by 4/3.2 to our camera's 3.2 cm) and tracks/pink.yaml (from tracks/photos/pink.jpg),
saves tracks/real_board1.yaml (white, light beige tiles), tracks/real_board2.yaml (white, gray
tiles) and tracks/real_pink.yaml (pink, wooden floor). Floor colors are taken from the photos.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from racer.sim.real_mat import FLOOR, load_track, save_track  # noqa: E402
from racer.sim.track import PPU  # noqa: E402

TILE = 60 / 3.2          # floor tiles are 60 cm: camera heights


def tiles(h, w, color, grout, seed):
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.float32)
    img[:] = color
    img += rng.normal(0, 4, (h, w, 1))
    step = int(TILE * PPU)
    off = rng.integers(0, step, 2)
    for x in range(int(off[0]) % step, w, step):
        img[:, max(x - 2, 0):x + 2] = grout
    for y in range(int(off[1]) % step, h, step):
        img[max(y - 2, 0):y + 2, :] = grout
    return np.clip(img, 0, 255).astype(np.uint8)


def wood(h, w, color, seed):
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.float32)
    img[:] = color
    plank = int(0.12 / 0.032 * PPU)          # 12 cm planks
    for x in range(0, w, plank):              # each plank a little lighter or darker
        img[:, x:x + plank] *= rng.uniform(0.85, 1.12)
        img[:, x:x + 1] *= 0.7
    grain = cv2.resize(rng.normal(0, 1, (h // 40 + 2, w // 3 + 2)).astype(np.float32), (w, h))
    img *= (1 + 0.08 * grain)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def floor_color(photo, box):
    img = cv2.imread(str(ROOT / "tracks" / "photos" / photo))
    x0, y0, x1, y1 = box
    return np.median(img[y0:y1, x0:x1].reshape(-1, 3), axis=0)


def with_floor(track, floor_img):
    pad = int(FLOOR * PPU)
    img = track.image.copy()
    out = floor_img[:img.shape[0], :img.shape[1]].copy()
    out[pad:img.shape[0] - pad, pad:img.shape[1] - pad] = img[pad:img.shape[0] - pad, pad:img.shape[1] - pad]
    track.image = out
    return track


def main():
    made = []
    for src, name, style, scale, make in (
            ("board1.yaml", "real_board1", "light", 4.0 / 3.2,
             lambda h, w: tiles(h, w, floor_color("board1_floor.jpg", (40, 300, 280, 600)), (150, 160, 165), 1)),
            ("board2.yaml", "real_board2", "light", 4.0 / 3.2,
             lambda h, w: tiles(h, w, floor_color("board2_floor.jpg", (950, 1500, 1070, 1800)), (95, 100, 105), 2)),
            ("pink.yaml", "real_pink", "pink", 1.0,
             lambda h, w: wood(h, w, floor_color("pink.jpg", (900, 300, 1150, 1500)), 3))):
        tr = load_track(ROOT / "tracks" / src)
        if scale != 1.0:
            tr = tr.scaled(scale)
        tr.name, tr.style = name, style
        h, w = tr.image.shape[:2]
        with_floor(tr, make(h, w))
        made.append(save_track(tr, ROOT / "tracks"))
        print(f"{name}: length {tr.length:.1f}, road {tr.road_width:.2f}, dash {tr.dash_len:.2f}, "
              f"gap {tr.gap_len:.2f} (camera heights)")
    return made


if __name__ == "__main__":
    main()
