"""Boards by color for the simulator (D70): one simulation per board color, any floor.

A board is known by its own colors only (boards/<color>.yaml): the board's color and the dark marker
drawn on it. So the simulator makes, for each board color (pink, white, green), boards of every shape
we know - the three real boards and random boards shaped like them - and puts each on a random floor:
wood, tiles, carpet or concrete, in many colors. Nothing the car learns can lean on one floor.

A floor in the board's own color cannot be told from the board by color at all; it is left out
(re-drawn), and said so in boards/white.yaml.

Track names (tools/control_study.get_track):
    col:<color>:<shape>:<seed>      shape: pink | board1 | board2 (the real boards' shapes) or
                                    rand (a random board like test day's)
    ..._r                           driven the other way round
    ..._cw                          driven clockwise (seen from above): most turns right, the way
                                    car1 turns tighter (D70: the direction we drive every board)
"""
from __future__ import annotations

import zlib
from pathlib import Path

import cv2
import numpy as np

from .track import PPU, Track, draw_board, random_track

ROOT = Path(__file__).resolve().parents[2]
SHAPES = {"pink": "real_pink", "board1": "real_board1", "board2": "real_board2"}

# How each board color looks through a camera (Lab, OpenCV 8-bit): middle and spread per board.
# pink: measured on tracks/photos/pink.jpg (L 156, a 160, b 125); white: board1/board2.jpg;
# green: a typical green poster board (no photo yet).
LOOKS = {
    "pink":  {"L": (150, 15), "a": (158, 5), "b": (124, 4)},
    "white": {"L": (178, 12), "a": (128, 1.5), "b": (125, 3)},
    "green": {"L": (150, 18), "a": (100, 7), "b": (148, 7)},
}


def _lab2bgr(lab: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def recolor(img: np.ndarray, box: tuple, color: str, rng) -> np.ndarray:
    """The board inside box (x0, y0, x1, y1, pixels) in the given board color: its shading and
    texture kept, the dark marker kept dark, things of another color on it (a road sign) kept."""
    x0, y0, x1, y1 = box
    out = img.copy()
    lab = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    Lm = float(np.median(L))
    am, bm = float(np.median(a)), float(np.median(b))
    # the marker: thin dark strokes (a shadow is dark too, but wide: it is shading, kept as shading)
    k = int(0.5 * PPU) | 1
    bh = cv2.morphologyEx(L.astype(np.uint8), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    marker = bh > 30
    # the board: its own hue, also in shade or glare (a shadow darkens and greys it together)
    f = np.clip(L / Lm, 0.3, 1.0)
    board = ~marker & ((np.hypot(a - am, b - bm) < 22) |
                       (np.hypot(a - 128 - f * (am - 128), b - 128 - f * (bm - 128)) < 22))
    look = LOOKS[color]
    tL = rng.normal(*look["L"])
    ta, tb = rng.normal(*look["a"]), rng.normal(*look["b"])
    new = lab.copy()
    new[..., 0] = np.where(board, np.clip(L * (tL / Lm), 0, 255), L)
    # shade greys the board's own color with it; what is left over is the board's texture
    ra, rb = (a - 128) - f * (am - 128), (b - 128) - f * (bm - 128)
    glare = L > Lm + 8                       # glare is white light: no hue of its own
    ra, rb = np.where(glare, 0.0, ra), np.where(glare, 0.0, rb)
    new[..., 1] = np.where(board, 128 + f * (ta - 128) + 0.3 * ra, a)
    new[..., 2] = np.where(board, 128 + f * (tb - 128) + 0.3 * rb, b)
    # the marker: dark ink, a little of the board's hue around its soft edges
    ink = rng.uniform(0.0, 1.0)
    new[..., 1] = np.where(marker, 128 + ink * 0.15 * (ta - 128) + 0.3 * (a - am), new[..., 1])
    new[..., 2] = np.where(marker, 128 + ink * 0.15 * (tb - 128) + 0.3 * (b - bm), new[..., 2])
    out[y0:y1, x0:x1] = _lab2bgr(new)
    return out


def wood(h, w, color, seed):
    """Planks 8-15 cm wide, each a little lighter or darker, with grain."""
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.float32)
    img[:] = color
    plank = int(rng.uniform(0.08, 0.15) / 0.032 * PPU)
    for x in range(0, w, plank):
        img[:, x:x + plank] *= rng.uniform(0.85, 1.12)
        img[:, x:x + 1] *= 0.7
    grain = cv2.resize(rng.normal(0, 1, (h // 40 + 2, w // 3 + 2)).astype(np.float32), (w, h))
    img *= (1 + 0.08 * grain)[..., None]
    if rng.random() < 0.5:
        img = np.ascontiguousarray(np.rot90(img)[:h, :w]) if h == w else cv2.resize(np.rot90(img), (w, h))
    return np.clip(img, 0, 255).astype(np.uint8)


def tiles(h, w, color, grout, rng, size_cm=None):
    step = int((size_cm or rng.choice([30, 45, 60])) / 3.2 * PPU)
    img = np.empty((h, w, 3), np.float32)
    img[:] = color
    for y in range(0, h, step):                 # each tile a little different
        for x in range(0, w, step):
            img[y:y + step, x:x + step] *= rng.uniform(0.94, 1.06)
    img += rng.normal(0, 3, (h, w, 1))
    off = rng.integers(0, step, 2)
    for x in range(int(off[0]), w, step):
        img[:, max(x - 2, 0):x + 2] = grout
    for y in range(int(off[1]), h, step):
        img[max(y - 2, 0):y + 2, :] = grout
    return np.clip(img, 0, 255).astype(np.uint8)


def carpet(h, w, color, rng):
    img = np.empty((h, w, 3), np.float32)
    img[:] = color
    img += rng.normal(0, 10, (h, w, 1))                                  # fine fibres
    blot = cv2.resize(rng.normal(0, 8, (h // 30 + 2, w // 30 + 2)).astype(np.float32), (w, h))
    img += blot[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def concrete(h, w, color, rng):
    img = np.empty((h, w, 3), np.float32)
    img[:] = color
    for k, amp in ((60, 12), (15, 6)):
        n = cv2.resize(rng.normal(0, amp, (h // k + 2, w // k + 2)).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)
        img += n[..., None]
    img += rng.normal(0, 3, (h, w, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def random_floor(h: int, w: int, rng, color: str):
    """A floor of a random kind and color, never in the board's own color (D70). Returns (image, kind)."""
    from racer.perception.corridor import board_pixels
    for _ in range(50):
        kind = str(rng.choice(["wood", "tiles", "carpet", "concrete"]))
        if kind == "wood":
            c = np.array([rng.uniform(40, 130), rng.uniform(70, 150), rng.uniform(100, 210)])
            c *= rng.uniform(0.6, 1.2)
        elif kind == "tiles":
            g = rng.uniform(70, 235)
            c = np.array([g, g, g]) + rng.normal(0, 1, 3) * np.array([6, 4, 3]) - np.array([rng.uniform(0, 18), rng.uniform(0, 8), 0])
        elif kind == "carpet":
            c = rng.choice([[90, 90, 90], [60, 60, 65], [120, 70, 50], [50, 50, 120], [70, 100, 70], [140, 140, 140],
                            [60, 80, 110]]).astype(float) * rng.uniform(0.7, 1.3)
        else:
            g = rng.uniform(90, 190)
            c = np.array([g, g + rng.uniform(-3, 4), g + rng.uniform(-2, 8)])
        c = np.clip(c, 0, 255)
        lab = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        # the same color as this kind of board (the board's own color, with room for its spread)
        if board_pixels(lab[None, None, :], {"kind": "color", "color": color},
                        ref=(LOOKS[color]["L"][0], LOOKS[color]["a"][0], LOOKS[color]["b"][0]))[0, 0]:
            continue
        if kind == "wood":
            return wood(h, w, c, int(rng.integers(0, 1 << 30))), kind
        if kind == "tiles":
            grout = np.clip(c * rng.uniform(0.6, 1.1), 0, 255)
            return tiles(h, w, c, grout, rng), kind
        if kind == "carpet":
            return carpet(h, w, c, rng), kind
        return concrete(h, w, c, rng), kind
    raise RuntimeError("no floor")


def make_color_track(color: str, shape: str, seed: int) -> Track:
    """A board of the given color and shape on a random floor (seeded: the same name, the same board)."""
    rng = np.random.default_rng([seed, zlib.crc32(color.encode()), zlib.crc32(shape.encode())])
    if shape == "rand":
        for k in range(20):                     # a few seeds give no valid shape: the next one
            try:
                tr = random_track(seed + 100000 * k, "pink", tight="real")
                break
            except RuntimeError:
                continue
        img = draw_board(tr)
    else:
        from .real_mat import load_track
        tr = load_track(ROOT / "tracks" / f"{SHAPES[shape]}.yaml")
        img = tr.image
    pad = np.round(np.asarray(tr.origin, float) * PPU).astype(int)
    h, w = img.shape[:2]
    box = (int(pad[0]), int(pad[1]), int(w - pad[0]), int(h - pad[1]))
    img = recolor(img, box, color, rng)
    floor, kind = random_floor(h, w, rng, color)
    out = floor.copy()
    x0, y0, x1, y1 = box
    out[y0:y1, x0:x1] = img[y0:y1, x0:x1]
    # a little shadow of the board's thickness on the floor along its border
    sh = np.zeros((h, w), np.float32)
    cv2.rectangle(sh, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), 1.0, 6)
    sh = cv2.GaussianBlur(sh, (0, 0), 3) * (1 - np.pad(np.ones((y1 - y0, x1 - x0)), ((y0, h - y1), (x0, w - x1))))
    out = np.clip(out.astype(np.float32) * (1 - 0.25 * sh[..., None]), 0, 255).astype(np.uint8)
    tr.image = out
    tr.style = color
    tr.name = f"{color}_{shape}_{seed}_{kind}"
    return tr


def clockwise(track: Track) -> bool:
    """Is the track driven clockwise, seen from above? (the image's y axis points down)"""
    c = np.asarray(track.center, float)
    area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    return bool(area > 0)
