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
    half_left: np.ndarray | None = None    # per point: distance from the center line to the outer
    half_right: np.ndarray | None = None   # edge of the left / right edge line (None = road_width / 2)

    def __post_init__(self):
        seg = np.linalg.norm(np.diff(np.vstack([self.center, self.center[:1]]), axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg[:-1])])   # arc length at each point
        self.length = float(seg.sum())
        d = np.roll(self.center, -1, axis=0) - np.roll(self.center, 1, axis=0)
        self.tangent = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
        self.normal = np.column_stack([-self.tangent[:, 1], self.tangent[:, 0]])  # to the right
        n = len(self.center)
        if self.half_left is None:
            self.half_left = np.full(n, self.road_width / 2)
        if self.half_right is None:
            self.half_right = np.full(n, self.road_width / 2)

    # ---------- ground truth ----------
    def locate(self, pts: np.ndarray):
        """For floor points (M x 2): nearest center index, signed offset (+ = right of travel), arc length."""
        pts = np.atleast_2d(pts)
        d = np.linalg.norm(pts[:, None, :] - self.center[None, :, :], axis=2)
        idx = np.argmin(d, axis=1)
        rel = pts - self.center[idx]
        offset = np.einsum("ij,ij->i", rel, self.normal[idx])
        return idx, offset, self.s[idx]

    def outside(self, pts: np.ndarray) -> np.ndarray:
        """For floor points: True where the point is beyond the outer edge of an edge line (D10)."""
        idx, off, _ = self.locate(pts)
        return (off > self.half_right[idx]) | (-off > self.half_left[idx])

    def on_board(self, pts: np.ndarray) -> np.ndarray:
        """For floor points: True where the point is on the board (not beyond its border, on the
        floor around it). The board fills the canvas but for the floor margin, `origin` wide (D54)."""
        pts = np.atleast_2d(pts)
        lo = np.asarray(self.origin, float)
        hi = np.asarray(self.canvas_size, float) - lo
        return np.all((pts >= lo) & (pts <= hi), axis=1)

    def scaled(self, k: float) -> "Track":
        """The same board k times bigger, relative to the car and its camera (D64: the real boards'
        lanes are 3.7 camera heights wide, the simulated boards' 3.0). A board photo is resized
        with it; the floor margin around the board stays as it was."""
        import cv2
        floor = np.asarray(self.origin, float)
        img = None
        if self.image is not None:
            pad = int(round(floor[0] * PPU))
            board = self.image[pad:self.image.shape[0] - pad, pad:self.image.shape[1] - pad]
            board = cv2.resize(board, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
            img = cv2.copyMakeBorder(board, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            canvas = (img.shape[1] / PPU, img.shape[0] / PPU)
        else:
            canvas = tuple(float(c - 2 * f) * k + 2 * f for c, f in zip(self.canvas_size, floor))
        center = (self.center - floor) * k + floor
        return Track(center=center, road_width=self.road_width * k, line_width=self.line_width * k,
                     dash_len=self.dash_len * k, gap_len=self.gap_len * k, style=self.style, seed=self.seed,
                     origin=self.origin, canvas_size=canvas, name=f"{self.name}_x{k:g}", image=img,
                     half_left=None if self.half_left is None else self.half_left * k,
                     half_right=None if self.half_right is None else self.half_right * k)

    def reversed(self) -> "Track":
        """The same track driven the other way round."""
        t = Track(center=self.center[::-1].copy(), road_width=self.road_width, line_width=self.line_width,
                  dash_len=self.dash_len, gap_len=self.gap_len, style=self.style, seed=self.seed,
                  origin=self.origin, canvas_size=self.canvas_size, name=self.name + "_reversed",
                  image=self.image, half_left=self.half_right[::-1].copy(),
                  half_right=self.half_left[::-1].copy())
        return t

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


def _window_radius(c: np.ndarray, k: int = 10) -> np.ndarray:
    """Turn radius at each point of a closed line, measured over +-k points (robust to pixel noise)."""
    d1 = (np.roll(c, -k, axis=0) - np.roll(c, k, axis=0)) / (2 * k)
    d2 = (np.roll(c, -k, axis=0) - 2 * c + np.roll(c, k, axis=0)) / k ** 2
    return np.linalg.norm(d1, axis=1) ** 3 / (np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) + 1e-12)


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


BOARD = (21.9, 31.25)   # 70 x 100 cm in camera heights (1 = 3.2 cm), the real boards' size (D37)


def _grid_loop(rng, board, road_width, radius):
    """A loop like the real boards: the outline of a random shape made of grid cells
    (a loop round the board with dents that make S-bends and U-turns), corners rounded."""
    margin = road_width / 2 + 0.8
    usable = board - 2 * margin
    smallest = max(2 * radius + 0.6, road_width + 2.0)      # a dent must fit a U-turn and clear the lanes
    max_x, max_y = int(usable[0] // smallest), int(usable[1] // smallest)
    if max_x < 2 or max_y < 2:
        return None
    nx, ny = int(rng.integers(2, max_x + 1)), int(rng.integers(2, max_y + 1))
    cell = usable / np.array([nx, ny])
    keep = np.ones((ny, nx), bool)
    target = int(rng.integers(1, max(2, nx * ny // 2)))
    removed = 0
    for _ in range(60):
        if removed >= target:
            break
        y, x = int(rng.integers(0, ny)), int(rng.integers(0, nx))
        if not keep[y, x]:
            continue
        on_edge = y in (0, ny - 1) or x in (0, nx - 1) or not keep[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].all()
        if not on_edge:
            continue
        trial = keep.copy()
        trial[y, x] = False
        if _simple_shape(trial):
            keep, removed = trial, removed + 1
    # raster the shape (10 px per camera height), round its corners, take the outline
    ppu = 10
    img = np.zeros((int(board[1] * ppu), int(board[0] * ppu)), np.uint8)
    for y in range(ny):
        for x in range(nx):
            if keep[y, x]:
                x0, y0 = (margin + x * cell[0]) * ppu, (margin + y * cell[1]) * ppu
                cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + cell[0] * ppu), int(y0 + cell[1] * ppu)), 255, -1)
    k = 2 * int(radius * ppu) + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    img = cv2.morphologyEx(cv2.morphologyEx(img, cv2.MORPH_OPEN, disk), cv2.MORPH_CLOSE, disk)
    cs, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(cs) != 1:
        return None
    c = cs[0].reshape(-1, 2).astype(float) / ppu
    # light smoothing of the pixel outline
    w = 9
    ext = np.vstack([c[-w:], c, c[:w]])
    c = np.column_stack([np.convolve(ext[:, i], np.ones(w) / w, "same") for i in range(2)])[w:-w]
    return c - board / 2     # centered on the origin


def _simple_shape(keep: np.ndarray) -> bool:
    """Cells form one piece, with no holes and no cells touching only at a corner."""
    ny, nx = keep.shape
    cells = list(zip(*np.nonzero(keep)))
    if not cells:
        return False
    seen, stack = {cells[0]}, [cells[0]]
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (y + dy, x + dx)
            if 0 <= q[0] < ny and 0 <= q[1] < nx and keep[q] and q not in seen:
                seen.add(q)
                stack.append(q)
    if len(seen) != len(cells):
        return False
    pad = np.pad(keep, 1)
    for y in range(ny + 1):        # corner-only contacts (checkerboard 2x2) make the outline cross itself
        for x in range(nx + 1):
            b = pad[y:y + 2, x:x + 2]
            if (b[0, 0] and b[1, 1] and not b[0, 1] and not b[1, 0]) or \
               (b[0, 1] and b[1, 0] and not b[0, 0] and not b[1, 1]):
                return False
    empty = ~pad                    # holes: empty cells not reachable from outside
    seen, stack = {(0, 0)}, [(0, 0)]
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (y + dy, x + dx)
            if 0 <= q[0] < ny + 2 and 0 <= q[1] < nx + 2 and empty[q] and q not in seen:
                seen.add(q)
                stack.append(q)
    return len(seen) == int(empty.sum())


def random_track(seed: int, style: str | None = None, max_tries: int = 2000, tight: bool | str = False) -> Track:
    """A random track shaped like the real boards (D37): a closed loop on a 70 x 100 cm board,
    a lane 9-13.5 cm wide that varies along the way, corners and U-turns as tight as the real ones.
    Most tracks follow the outline of a random grid shape (like the real boards); some are smooth loops."""
    rng = np.random.default_rng(seed)
    style = style or rng.choice(["light", "dark", "random"], p=[0.5, 0.3, 0.2])
    board = np.array(BOARD) * rng.uniform(0.9, 1.1)
    grid_style = (tight is True) or rng.random() < 0.75
    for _ in range(max_tries):
        road_width = rng.uniform(3.1, 3.9) if tight else rng.uniform(2.8, 4.2)
        # proportions measured on the real boards (D27): dash 6-20% of the road width, lines 1.5-6%;
        # a dash is 2.5-5x longer than wide; the gap is never thinner than the line
        line_width = max(0.06, road_width * rng.uniform(0.015, 0.06))
        dash_len = max(road_width * rng.uniform(0.06, 0.20), 2.5 * line_width)
        gap_len = max(dash_len * rng.uniform(0.6, 1.6), 2.0 * line_width)
        if tight:                  # test day's boards: 4 cm dashes, 1 cm gaps, ~2 mm lines
            line_width = rng.uniform(0.07, 0.12)
            dash_len, gap_len = rng.uniform(1.0, 1.4), rng.uniform(0.25, 0.45)
        # tightest turn of the center line: real boards have 9-12 cm corners and 12-17 cm U-turns
        # "real": test day's boards (road, dashes, border) with the corners measured on the real boards (D37)
        min_radius = rng.uniform(1.9, 2.5) if tight is True else rng.uniform(2.4, 3.2) if tight else rng.uniform(2.6, 3.8)

        if grid_style:
            c = _grid_loop(rng, board, road_width, min_radius)
            if c is None:
                continue
            c = _resample(c, 0.05)
            if _window_radius(c).min() < 0.8 * min_radius:
                continue
            seg = np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1)
            s_ = np.concatenate([[0], np.cumsum(seg[:-1])])
            if not _clearance_ok(c, s_, float(seg.sum()), road_width + 1.5):
                continue
            return _finish(rng, c, board, road_width, line_width, dash_len, gap_len, style, seed, tight)
        # a smooth closed loop: a wobbly, stretched circle (stronger wobble makes S-bends and U-turns)
        th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        r = np.ones_like(th)
        for k in range(2, 7):
            r += rng.uniform(0, 0.45 / k ** 0.7) * np.cos(k * th + rng.uniform(0, 2 * np.pi))
        if r.min() < 0.15:
            continue
        sx, sy = rng.uniform(0.6, 1.0), rng.uniform(1.0, 1.6)
        c = np.column_stack([sx * r * np.cos(th), sy * r * np.sin(th)])
        rad = _curvature_radius(c)
        c *= min_radius / rad.min()
        margin = road_width / 2 + 0.6
        size = np.ptp(c, axis=0)
        if size[0] > board[0] - 2 * margin or size[1] > board[1] - 2 * margin:
            continue
        c = _resample(c, 0.05)
        seg = np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1)
        s_ = np.concatenate([[0], np.cumsum(seg[:-1])])
        if not _clearance_ok(c, s_, float(seg.sum()), road_width + 1.5):
            continue
        return _finish(rng, c, board, road_width, line_width, dash_len, gap_len, style, seed, tight)
    raise RuntimeError("Could not generate a valid track")


def _finish(rng, c, board, road_width, line_width, dash_len, gap_len, style, seed, tight=False) -> Track:
    if rng.random() < 0.5:
        c = c[::-1].copy()  # drive the other way round
    if tight:   # test day's boards: the road runs 2-3 cm from the board's border
        board = c.max(axis=0) - c.min(axis=0) + road_width + 2 * rng.uniform(0.6, 0.9)
        # the car is put down on a straight, as on test day: start in the middle of the straightest stretch
        straight = np.convolve(np.minimum(_window_radius(c), 50.0), np.ones(61) / 61, "same")
        c = np.roll(c, -int(np.argmax(straight)), axis=0)
    floor = 4.0
    origin = np.array([floor, floor])
    c = c - (c.min(axis=0) + c.max(axis=0)) / 2 + board / 2 + origin   # centered on the board
    canvas = tuple(board + 2 * floor)
    n = len(c)
    # hand-drawn lanes: width varies along the way, the dashes are not exactly in the middle
    wobble = 1 + _smooth_noise(rng, n, 120, 0.08)
    shift = _smooth_noise(rng, n, 160, 0.04 * road_width)
    half_left = road_width / 2 * wobble - shift
    half_right = road_width / 2 * wobble + shift
    return Track(center=c, road_width=road_width, line_width=line_width, dash_len=dash_len,
                 gap_len=gap_len, style=str(style), seed=seed, origin=origin, canvas_size=canvas,
                 name=f"random_{seed}", half_left=half_left, half_right=half_right)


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
    if style == "pink":            # the boards met on test day: pink paper, black lines
        board = tuple(int(v) for v in np.array([175, 125, 235]) + rng.integers(-15, 15, 3))
        return {"road": board, "board": board, "line": tuple(int(v) for v in rng.integers(10, 50, 3))}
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
    lw = track.line_width
    left = c - nrm * track.half_left[:, None]
    right = c + nrm * track.half_right[:, None]
    # road surface: the area between the outer edges of the two edge lines
    road = np.vstack([left, right[::-1]])
    for i in range(0, n, 40):   # filled in pieces (the loop is not convex)
        j = min(i + 41, n)
        piece = np.vstack([left[i:j], right[i:j][::-1]])
        cv2.fillPoly(img, [np.round(piece * PPU).astype(np.int32)], col["road"], cv2.LINE_AA)
    piece = np.vstack([left[-1:], left[:1], right[:1], right[-1:]])
    cv2.fillPoly(img, [np.round(piece * PPU).astype(np.int32)], col["road"], cv2.LINE_AA)

    # edge lines, drawn just inside the outer edge (hand-drawn: slight wobble)
    for side, half in ((-1, track.half_left), (1, track.half_right)):
        wob = _smooth_noise(rng, n, 40, 0.15 * lw) if track.style != "dark" else np.zeros(n)
        off = side * (half - lw / 2) + wob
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
