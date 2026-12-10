"""Tracks for the simulator (simulator_design.md, part 1).

A track is a closed center line plus a road width. From these we draw a top-down
image of the board, in one of three styles:
    "light"  - light road and board, dark lines (like the white board)
    "dark"   - dark road, light lines, colorful areas around it (like the colorful mat)
    "random" - any two colors with enough contrast (e.g. a pink road with green lines)

All sizes are in camera heights (decision D19, D25) and are randomized relative to the car.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

PPU = 30  # board image pixels per camera height


@dataclass
class Track:
    center: np.ndarray            # N x 2 closed loop (last point != first), board units
    road_width: float             # between the OUTER edges of the two edge lines
    line_width: float
    dash_len: float
    gap_len: float
    style: str = "light"
    seed: int = 0
    origin: np.ndarray = field(default_factory=lambda: np.zeros(2))  # board offset on the canvas
    canvas_size: tuple = (0.0, 0.0)   # (width, height) of the whole image, board units
    name: str = ""
    image: np.ndarray | None = None   # a real board photo (real mat mode); None = draw one

    def __post_init__(self):
        seg = np.linalg.norm(np.diff(np.vstack([self.center, self.center[:1]]), axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg[:-1])])   # arc length at each point
        self.length = float(seg.sum())
        d = np.roll(self.center, -1, axis=0) - np.roll(self.center, 1, axis=0)
        self.tangent = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
        self.normal = np.column_stack([-self.tangent[:, 1], self.tangent[:, 0]])  # to the right

    # ---------- ground truth ----------
    def locate(self, pts: np.ndarray):
        """For floor points (M x 2): nearest center index, signed offset (+ = right of travel), arc length."""
        pts = np.atleast_2d(pts)
        d = np.linalg.norm(pts[:, None, :] - self.center[None, :, :], axis=2)
        idx = np.argmin(d, axis=1)
        rel = pts - self.center[idx]
        offset = np.einsum("ij,ij->i", rel, self.normal[idx])
        return idx, offset, self.s[idx]

    def start_pose(self, index: int = 0, offset: float = 0.0):
        """A pose on the center line facing the direction of travel."""
        p = self.center[index] + offset * self.normal[index]
        t = self.tangent[index]
        return float(p[0]), float(p[1]), float(np.arctan2(t[1], t[0]))


# ---------------------------------------------------------------- generation
def _curvature_radius(c: np.ndarray) -> np.ndarray:
    d1 = (np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)) / 2
    d2 = np.roll(c, -1, axis=0) - 2 * c + np.roll(c, 1, axis=0)
    cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    speed = np.linalg.norm(d1, axis=1)
    return speed ** 3 / (cross + 1e-12)


def _resample(c: np.ndarray, spacing: float) -> np.ndarray:
    closed = np.vstack([c, c[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(s[-1] / spacing), 50)
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])


def _clearance_ok(c: np.ndarray, s: np.ndarray, length: float, min_gap: float) -> bool:
    """Parts of the road that are far apart along the track must also be far apart on the board."""
    sub = c[::4]
    ss = s[::4]
    d = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=2)
    along = np.abs(ss[:, None] - ss[None, :])
    along = np.minimum(along, length - along)
    far_along = along > 3.0 * min_gap
    return bool(np.all(d[far_along] > min_gap))


def random_track(seed: int, style: str | None = None, max_tries: int = 200) -> Track:
    rng = np.random.default_rng(seed)
    style = style or rng.choice(["light", "dark", "random"], p=[0.4, 0.4, 0.2])
    for _ in range(max_tries):
        road_width = rng.uniform(2.4, 6.0)
        # proportions measured on the real boards: a dash is 7% (colorful mat) to 14% (white board)
        # of the road width; lines are 1.5% to 5% of it. Ranges reach a little beyond both.
        line_width = max(0.06, road_width * rng.uniform(0.015, 0.06))
        # a dash is 2.5-5x longer than it is wide on the real boards; the gap is never
        # thinner than the line (or camera blur would merge the dashes into one line)
        dash_len = max(road_width * rng.uniform(0.06, 0.20), 2.5 * line_width)
        gap_len = max(dash_len * rng.uniform(0.6, 1.6), 2.0 * line_width)
        # as tight as the real board #1 (radius 2.15 = 0.74 road widths, D32); the random cars
        # can always turn tighter than this
        min_radius = max(2.0, 0.7 * road_width)

        # a smooth closed loop: a wobbly, stretched circle
        th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        r = np.ones_like(th)
        for k in range(2, 6):
            r += rng.uniform(0, 0.32 / k ** 0.8) * np.cos(k * th + rng.uniform(0, 2 * np.pi))
        sx, sy = rng.uniform(0.7, 1.3), rng.uniform(0.7, 1.3)
        c = np.column_stack([sx * r * np.cos(th), sy * r * np.sin(th)])
        rad = _curvature_radius(c)
        scale = min_radius / rad.min()
        c *= scale
        size = np.ptp(c, axis=0)
        if size.max() > 45 or size.min() < 2.2 * road_width:
            continue
        c = _resample(c, 0.05)
        seg = np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg[:-1])])
        if not _clearance_ok(c, s, float(seg.sum()), road_width + 1.0):
            continue
        if rng.random() < 0.5:
            c = c[::-1].copy()  # drive the other way round
        # place on a board with a margin, and the board on the floor
        margin = rng.uniform(1.0, 3.0) + road_width / 2
        floor = 4.0
        origin = np.array([floor, floor])
        c = c - c.min(axis=0) + margin + origin
        board = np.ptp(c, axis=0) + 2 * margin
        canvas = tuple(board + 2 * floor)
        return Track(center=c, road_width=road_width, line_width=line_width, dash_len=dash_len,
                     gap_len=gap_len, style=str(style), seed=seed, origin=origin,
                     canvas_size=canvas, name=f"random_{seed}")
    raise RuntimeError("Could not generate a valid track")


# ---------------------------------------------------------------- drawing
def _smooth_noise(rng, n: int, scale: float, amp: float) -> np.ndarray:
    """Slowly varying random values along the track (for hand-drawn wobble)."""
    k = max(int(n / max(scale, 1)), 4)
    knots = rng.normal(0, amp, k + 1)
    knots[-1] = knots[0]
    return np.interp(np.linspace(0, k, n, endpoint=False), np.arange(k + 1), knots)


def _contrast(a, b) -> float:
    la = cv2.cvtColor(np.uint8([[a]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    lb = cv2.cvtColor(np.uint8([[b]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return float(np.linalg.norm(la - lb))


def _colors(style: str, rng):
    if style == "light":
        board = tuple(int(v) for v in rng.integers(205, 250) + rng.integers(-8, 8, 3))
        return {"road": board, "board": board, "line": tuple(int(v) for v in rng.integers(0, 60, 3))}
    if style == "dark":
        g = int(rng.integers(35, 85))
        road = (g + int(rng.integers(0, 25)), g + int(rng.integers(-5, 10)), g + int(rng.integers(-10, 5)))
        line = tuple(int(v) for v in rng.integers(200, 256, 3))
        board = tuple(int(v) for v in rng.choice([[60, 170, 70], [70, 190, 220], [200, 150, 60], [150, 200, 210]]))
        return {"road": road, "board": board, "line": line}
    while True:  # any two colors that stand apart
        road = tuple(int(v) for v in rng.integers(0, 256, 3))
        line = tuple(int(v) for v in rng.integers(0, 256, 3))
        if _contrast(road, line) > 60:
            board = tuple(int(v) for v in rng.integers(0, 256, 3))
            return {"road": road, "board": board, "line": line}


def _pl(img, pts, color, width, closed=False):
    """Anti-aliased polyline with sub-pixel precision (points in board units)."""
    p = np.round(pts * PPU * 16).astype(np.int32)
    cv2.polylines(img, [p], closed, color, max(1, int(round(width * PPU))), cv2.LINE_AA, shift=4)


def draw_board(track: Track, extras: bool = True) -> np.ndarray:
    """Top-down image of the board, PPU pixels per camera height."""
    rng = np.random.default_rng(track.seed + 1000)
    col = _colors(track.style, rng)
    w, h = int(track.canvas_size[0] * PPU), int(track.canvas_size[1] * PPU)

    # floor around the board (wood-like, textured)
    floor_c = np.array(rng.choice([[60, 90, 130], [90, 110, 140], [70, 70, 75], [150, 150, 150]]), float)
    img = np.empty((h, w, 3), np.float32)
    img[:] = floor_c
    grain = cv2.resize(rng.normal(0, 12, (h // 8 + 1, w // 40 + 1)).astype(np.float32), (w, h))
    img += grain[..., None]

    # the board
    c = track.center
    board_px = (np.round(track.origin * PPU).astype(int),
                np.round((np.array(track.canvas_size) - track.origin) * PPU).astype(int))
    (x0, y0), (x1, y1) = board_px
    img[y0:y1, x0:x1] = col["board"]
    if track.style == "dark":  # colorful patches around the road, inside the board
        board_view = img[y0:y1, x0:x1]
        for _ in range(int(rng.integers(5, 15))):
            center = (int(rng.integers(0, x1 - x0)), int(rng.integers(0, y1 - y0)))
            axes = (int(rng.integers(20, 200)), int(rng.integers(20, 200)))
            cv2.ellipse(board_view, center, axes, float(rng.uniform(0, 180)), 0, 360,
                        tuple(float(v) for v in rng.integers(40, 255, 3)), -1)
    img = np.clip(img, 0, 255).astype(np.uint8)

    n = len(c)
    nrm = track.normal
    # road surface
    _pl(img, np.vstack([c, c[:1]]), col["road"], track.road_width, closed=False)

    # edge lines (hand-drawn: slight wobble and varying thickness)
    lw = track.line_width
    for side in (-1, 1):
        wob = _smooth_noise(rng, n, 40, 0.15 * lw) if track.style != "dark" else np.zeros(n)
        off = side * (track.road_width / 2 - lw / 2) + wob
        edge = c + nrm * off[:, None]
        _pl(img, np.vstack([edge, edge[:1]]), col["line"], lw)

    # red-and-white curbs on parts of a dark-style road
    if extras and track.style == "dark" and rng.random() < 0.6:
        for _ in range(int(rng.integers(1, 4))):
            i0 = int(rng.integers(0, n))
            span = int(rng.integers(60, 200))
            side = rng.choice([-1, 1])
            curb_off = side * (track.road_width / 2 + 0.15)
            for j in range(0, span, 8):
                a, b = (i0 + j) % n, (i0 + j + 8) % n
                seg = np.array([c[a] + nrm[a] * curb_off, c[b] + nrm[b] * curb_off])
                _pl(img, seg, (40, 40, 220) if (j // 8) % 2 else (240, 240, 240), 0.3)

    # dashed center line
    wob = _smooth_noise(rng, n, 30, 0.05 * track.road_width) if track.style != "dark" else np.zeros(n)
    period = track.dash_len + track.gap_len
    phase = (track.s % period) < track.dash_len
    start = None
    for i in range(n + 1):
        on = phase[i % n] and i < n
        if on and start is None:
            start = i
        if not on and start is not None:
            idx = np.arange(start, i) % n
            pts = c[idx] + nrm[idx] * wob[idx, None]
            if len(pts) >= 2:
                _pl(img, pts, col["line"], lw * rng.uniform(0.9, 1.4))
            start = None

    if extras:
        _decorate(img, track, rng, col)
    return img


def _decorate(img, track: Track, rng, col):
    c, nrm, tng = track.center, track.normal, track.tangent
    n = len(c)
    W = track.road_width
    if track.style == "dark":
        # chevrons and crosswalks: look-alike markings on the road
        for _ in range(int(rng.integers(0, 4))):
            i = int(rng.integers(0, n))
            gray = tuple(int(v) for v in rng.integers(110, 200, 3))
            for off in (-W / 4, W / 4):
                tip = c[i] + nrm[i] * off
                arm = W * 0.12
                pts = np.array([tip - tng[i] * arm + nrm[i] * arm, tip, tip - tng[i] * arm - nrm[i] * arm])
                _pl(img, pts, gray, track.line_width * 0.8)
        if rng.random() < 0.5:
            i = int(rng.integers(0, n))
            for k in np.linspace(-W / 2 + 0.3, W / 2 - 0.3, 6):
                p = c[i] + nrm[i] * k
                _pl(img, np.array([p - tng[i] * 0.35, p + tng[i] * 0.35]), col["line"], W * 0.06)
        # checkered start line at the start of the track
        if rng.random() < 0.6:
            sq = W / 10
            for a in range(10):
                for b in range(2):
                    color = (240, 240, 240) if (a + b) % 2 else (20, 20, 20)
                    p = c[0] + nrm[0] * (-W / 2 + (a + 0.5) * sq) + tng[0] * (b - 0.5) * sq
                    _pl(img, np.array([p - tng[0] * sq / 2, p + tng[0] * sq / 2]), color, sq)
    else:
        # seams where board panels meet: thin straight lines across the board
        for _ in range(int(rng.integers(0, 3))):
            hgt, wid = img.shape[:2]
            if rng.random() < 0.5:
                x = int(rng.integers(0, wid))
                cv2.line(img, (x, 0), (x, hgt), tuple(int(v * 0.8) for v in col["board"]), 1)
            else:
                y = int(rng.integers(0, hgt))
                cv2.line(img, (0, y), (wid, y), tuple(int(v * 0.8) for v in col["board"]), 1)
    # soft shadows and glare spots
    hgt, wid = img.shape[:2]
    layer = np.zeros((hgt, wid), np.float32)
    for _ in range(int(rng.integers(0, 4))):
        cv2.ellipse(layer, (int(rng.integers(0, wid)), int(rng.integers(0, hgt))),
                    (int(rng.integers(40, 250)), int(rng.integers(40, 250))), float(rng.uniform(0, 180)),
                    0, 360, float(rng.choice([-0.35, 0.3])), -1)
    if layer.any():
        layer = cv2.GaussianBlur(layer, (0, 0), 25)
        f = img.astype(np.float32)
        f = np.where(layer[..., None] < 0, f * (1 + layer[..., None]), f + (255 - f) * layer[..., None])
        img[:] = np.clip(f, 0, 255).astype(np.uint8)
