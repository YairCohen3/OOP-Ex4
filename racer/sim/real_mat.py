"""'Real mat' mode (simulator_design.md, part 1): a simulator track from a photo of a real board.

From a still photo (preferred, D37): `board_from_photo` straightens it by the board's four corners
to true scale (1 pixel = 1 mm), knowing the board's size. Then the scale is exact.
From a top-down video (D31):

1. From a top-down video of the board: straighten two frames by the board's corners, and
   replace the car in one frame with the same area from the other (where the car is elsewhere).
2. Find the dashes, link them into a closed loop, and fit a smooth center line.
3. Measure the road width (from the center line to the edge lines) and the dash sizes in pixels.
4. Scale: the board photo has no ruler, so the road width is set to a value in camera heights
   (default 2.9, as calibrated from the white-board FPV videos, D25).

The result is saved as tracks/<name>.png (the board photo) and tracks/<name>.yaml (the line).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from .track import PPU, Track

FLOOR = 4.0   # floor margin around the board, camera heights
CAMERA_HEIGHT_CM = 3.2   # our car's camera height (hardware report, D36): 1 camera height = 3.2 cm


def _board_corners(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, lab = cv2.connectedComponents(m)
    m = (lab == lab[frame.shape[0] // 2, frame.shape[1] // 2]).astype(np.uint8) * 255
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    for eps in np.linspace(0.005, 0.08, 40):
        a = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(a) == 4:
            break
    else:
        raise RuntimeError("Could not find the board's four corners")
    q = a.reshape(4, 2).astype(np.float32)
    s, d = q.sum(1), np.diff(q, axis=1).ravel()
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]], np.float32)


def board_from_video(path: str, frames=(540, 300), size=(600, 800)) -> np.ndarray:
    """A straight, car-free top-down image of the board."""
    cap = cv2.VideoCapture(str(path))
    W, H = size
    rect = []
    for i in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot read frame {i} of {path}")
        M = cv2.getPerspectiveTransform(_board_corners(f), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
        rect.append(cv2.warpPerspective(f, M, (W, H)))
    cap.release()
    a, b = rect
    # align the second frame precisely to the first (the camera is hand-held)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    warp = np.eye(3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(ga, gb, warp, cv2.MOTION_HOMOGRAPHY,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
        b = cv2.warpPerspective(b, warp, (W, H), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    except cv2.error:
        pass
    # the car: colorful and moved between the frames, plus the glow of its blue light
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    diff = np.abs(a.astype(int) - b.astype(int)).sum(2)
    car = ((hsv[..., 1] > 80) & (diff > 60)) | ((hsv[..., 0] > 95) & (hsv[..., 0] < 135) & (hsv[..., 1] > 35))
    n, lab, st, _ = cv2.connectedComponentsWithStats(car.astype(np.uint8))
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 30]
    mask = cv2.dilate(np.isin(lab, keep).astype(np.uint8), np.ones((31, 31), np.uint8))
    clean = a.copy()
    clean[mask > 0] = b[mask > 0]
    return remove_objects(clean)


def remove_objects(img: np.ndarray) -> np.ndarray:
    """Remove things standing on the board (e.g. a plant pot): they are not drawings on the floor.

    Drawn lines are thin; a dark or colorful region much thicker than any line is an object.
    It is painted over with the surrounding board. Shadows (soft and gray) are kept.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    solid = ((hsv[..., 2] < 110) | (hsv[..., 1] > 90)).astype(np.uint8)
    thick = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))  # lines vanish
    n, lab, st, _ = cv2.connectedComponentsWithStats(thick)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 400]
    if not big:
        return img
    obj = np.isin(lab, big).astype(np.uint8)
    # grow into the object's thin parts (leaves, stems) connected to it
    grown = cv2.dilate(obj, np.ones((9, 9), np.uint8), iterations=3) & cv2.dilate(solid, np.ones((3, 3), np.uint8))
    obj = cv2.dilate(obj | grown, np.ones((7, 7), np.uint8))
    return cv2.inpaint(img, obj * 255, 7, cv2.INPAINT_TELEA)


def board_from_photo(path: str, corners, size_cm=(70, 100)) -> np.ndarray:
    """A straight top-down image of the board at 1 pixel = 1 mm, from a photo taken at any angle.

    corners: the board's four corners in the photo, in the order top-left, top-right,
    bottom-right, bottom-left (as seen in the photo); size_cm: the board's width and height.
    """
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    W, H = int(size_cm[0] * 10), int(size_cm[1] * 10)
    M = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return remove_objects(cv2.warpPerspective(img, M, (W, H)))


def _lane_edges(center_px: np.ndarray, edge_px: np.ndarray, normal: np.ndarray, tangent: np.ndarray,
                fallback: float) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each center point to the nearest edge-line pixel on its left and on its right,
    looking straight sideways (within a narrow window along the line)."""
    left = np.full(len(center_px), np.nan)
    right = np.full(len(center_px), np.nan)
    for i in range(len(center_px)):
        rel = edge_px - center_px[i]
        along = rel @ tangent[i]
        across = rel @ normal[i]
        near = np.abs(along) < 4.0
        r = across[near & (across > 0)]
        l = -across[near & (across < 0)]
        if len(r):
            right[i] = r.min()
        if len(l):
            left[i] = l.min()
    for a in (left, right):    # fill gaps (no edge pixel found, or a line missed) from neighbours
        med = np.nanmedian(a) if np.isfinite(a).any() else fallback
        bad = ~np.isfinite(a) | (a > 1.5 * med)
        if bad.all():
            a[:] = fallback
        elif bad.any():
            idx = np.arange(len(a))
            a[bad] = np.interp(idx[bad], idx[~bad], a[~bad], period=len(a))
    k = 15                      # smooth over ~3 cm (hand-drawn lines wobble)
    smooth = lambda a: np.convolve(np.r_[a[-k:], a, a[:k]], np.ones(k) / k, "same")[k:-k]
    return smooth(left), smooth(right)


def _order_loop(pts: np.ndarray) -> np.ndarray:
    """Like _walk_loop, from several starting dashes: a stray mark (a letter, a smudge) can be a
    bad start; the longest walk wins, and marks it never reaches are left out."""
    best = None
    for start in range(min(len(pts), 25)):
        try:
            o = _walk_loop(pts, start)
        except RuntimeError:
            continue
        if best is None or len(o) > len(best):
            best = o
    if best is None or len(best) < 0.75 * len(pts):
        raise RuntimeError(f"Could only link {0 if best is None else len(best)} of {len(pts)} dashes into a loop")
    return best


def _walk_loop(pts: np.ndarray, start: int = 0) -> np.ndarray:
    """Order dash centers into a loop, walking forward like a car would.

    From each dash, the next one is the closest dash that lies roughly ahead
    (not more than 60 degrees off the current direction), so the walk cannot jump
    back to a dash it skipped, nor across to another part of the road.
    """
    n = len(pts)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    spacing = float(np.median(d.min(axis=1)))
    order = [start]
    used = {start}
    heading = pts[int(np.argmin(d[start]))] - pts[start]
    while len(order) < n:
        cur = order[-1]
        best, best_cost = None, np.inf
        for j in range(n):
            if j in used or d[cur, j] > 3.0 * spacing:
                continue
            step = pts[j] - pts[cur]
            cos = step @ heading / (np.linalg.norm(step) * np.linalg.norm(heading) + 1e-9)
            if cos < 0.5:
                continue
            cost = d[cur, j] / spacing + 2.0 * (1 - cos)
            if cost < best_cost:
                best, best_cost = j, cost
        if best is None:
            break
        heading = pts[best] - pts[cur]
        order.append(best)
        used.add(best)
    return pts[order]


def _smooth_loop(pts: np.ndarray, spacing: float, wobble: float = 2.0) -> np.ndarray:
    """A smooth closed curve through the dash centers (a periodic spline that may miss each
    dash by about `wobble` pixels, for hand-drawn dashes), resampled evenly."""
    from scipy.interpolate import splev, splprep
    closed = np.vstack([pts, pts[:1]])
    tck, _ = splprep([closed[:, 0], closed[:, 1]], s=len(pts) * wobble ** 2, per=True)
    dense = np.column_stack(splev(np.linspace(0, 1, 20 * len(pts), endpoint=False), tck))
    closed = np.vstack([dense, dense[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1], spacing)
    return np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])


def track_from_board(img: np.ndarray, road_width: float = 2.9, name: str = "board",
                     mm_per_px: float | None = None) -> tuple[Track, np.ndarray]:
    """Track and board image (PPU pixels per camera height) from a clean top-down photo.

    mm_per_px: the photo's true scale, if known (board_from_photo gives 1.0). Without it the
    scale is set so that the road is `road_width` camera heights wide (D31).
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = (g < min(100, cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])).astype(np.uint8)
    m[:3], m[-3:], m[:, :3], m[:, -3:] = 0, 0, 0, 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    areas = st[1:, cv2.CC_STAT_AREA]
    typical = np.median(areas)
    dash = [i for i in range(1, n) if 0.4 * typical <= st[i, 4] <= 4 * typical
            and max(st[i, 2], st[i, 3]) <= 6 * np.sqrt(typical)]
    long = [i for i in range(1, n) if st[i, 4] > 15 * typical]
    if len(dash) < 10:
        raise RuntimeError(f"Found only {len(dash)} dashes")
    pts = _order_loop(cen[dash])
    center_px = _smooth_loop(pts, spacing=2.0)

    # road width: twice the distance from the center line to the nearest edge-line pixels
    edge_px = np.column_stack(np.nonzero(np.isin(lab, long)))[:, ::-1].astype(float)
    edge_px = edge_px[:: max(1, len(edge_px) // 4000)]
    sub = center_px[::5]
    d = np.min(np.linalg.norm(sub[:, None, :] - edge_px[None, :, :], axis=2), axis=1)
    road_px = 2 * float(np.median(d))
    if mm_per_px is not None:
        k = mm_per_px / (10 * CAMERA_HEIGHT_CM)   # camera heights per photo pixel, exact
        road_width = road_px * k
    else:
        k = road_width / road_px                  # camera heights per photo pixel, assumed

    # the real lane edges on each side of the center line, at every point
    seg = np.roll(center_px, -1, axis=0) - np.roll(center_px, 1, axis=0)
    tang = seg / (np.linalg.norm(seg, axis=1, keepdims=True) + 1e-12)
    norm = np.column_stack([-tang[:, 1], tang[:, 0]])
    all_edge = np.column_stack(np.nonzero(np.isin(lab, long)))[:, ::-1].astype(float)
    half_l, half_r = _lane_edges(center_px, all_edge, norm, tang, road_px / 2)
    line_px_w = float(np.median([st[i, 4] for i in dash]) / max(float(np.median([max(st[i, 2], st[i, 3]) for i in dash])), 1))
    half_l, half_r = half_l + line_px_w / 2, half_r + line_px_w / 2   # to the OUTER edge of each line

    # dash and line sizes, for reference
    dash_len_px = float(np.median([max(st[i, 2], st[i, 3]) for i in dash]))
    gap_px = float(np.median(np.linalg.norm(np.diff(pts, axis=0), axis=1))) - dash_len_px
    line_px = float(np.median([st[i, 4] for i in dash]) / max(dash_len_px, 1))

    # board image at PPU, with floor around it
    scale = PPU * k
    board = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    pad = int(FLOOR * PPU)
    floor_color = (150, 175, 195)
    board = cv2.copyMakeBorder(board, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=floor_color)
    center = center_px * k + FLOOR
    tr = Track(center=center, road_width=road_width, line_width=line_px * k, dash_len=dash_len_px * k,
               gap_len=max(gap_px, 1) * k, style="light", seed=0, origin=np.array([FLOOR, FLOOR]),
               canvas_size=(board.shape[1] / PPU, board.shape[0] / PPU), name=name,
               half_left=half_l * k, half_right=half_r * k)
    tr.image = board
    return tr, board


def save_track(track: Track, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{track.name}.png"), track.image)
    data = {"name": track.name, "image": f"{track.name}.png", "road_width": float(track.road_width),
            "line_width": float(track.line_width), "dash_len": float(track.dash_len),
            "gap_len": float(track.gap_len), "style": track.style, "px_per_unit": PPU,
            "center": [[round(float(x), 3), round(float(y), 3)] for x, y in track.center[::2]],
            "half_left": [round(float(v), 3) for v in track.half_left[::2]],
            "half_right": [round(float(v), 3) for v in track.half_right[::2]]}
    path = folder / f"{track.name}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# A real board for the simulator, made by tools/make_real_track.py\n")
        yaml.safe_dump(data, f, sort_keys=False)
    return path


def load_track(path: str | Path) -> Track:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    img = cv2.imread(str(path.parent / d["image"]))
    raw = np.array(d["center"], float)
    from .track import _resample
    center = _resample(raw, 0.05)
    halves = {}
    for key in ("half_left", "half_right"):
        if key in d:   # carry the per-point widths over to the resampled points
            vals = np.array(d[key], float)
            nearest = np.argmin(np.linalg.norm(center[:, None, :] - raw[None, :, :], axis=2), axis=1)
            halves[key] = vals[nearest]
    tr = Track(center=center, road_width=d["road_width"], line_width=d["line_width"],
               dash_len=d["dash_len"], gap_len=d["gap_len"], style=d.get("style", "light"),
               origin=np.array([FLOOR, FLOOR]), canvas_size=(img.shape[1] / PPU, img.shape[0] / PPU),
               name=d["name"], **halves)
    tr.image = img
    return tr
