"""The road as a corridor between its two edge lines (D67).

The edge lines are long, unbroken and the same on every board; the dashes are short, far ones
are a few pixels, and a wrong far dash bent the line on test day. So the road is the strip between
the edge line on the car's left and the one on its right; the car keeps away from both ("fears"
them), and the dashed line only helps where it agrees with them.

1. Dark thin lines: a black-hat filter on the lightness of the bird's-eye view finds strokes darker
   than what is around them, whatever the light and whatever the board's color - and not the floor
   beyond the board, which is a wide dark area, not a stroke.
2. Each long thin stroke becomes an ordered curve, from its end nearest the car.
3. The curve on the left of the car and the one on its right are the corridor's walls. They are
   kept from frame to frame (moved with the car), so a wall that leaves the picture in a turn is
   still feared for a while.
4. The corridor's middle: each wall moved inward by half the road's width, averaged where both are
   seen. The road's width is measured where both walls are seen.
Distances in camera heights, X right, Y forward.
"""
from __future__ import annotations

import cv2
import numpy as np

from .edge_extend import _order, _resample, _smooth, _thin, _trace
from .memory import move_points


def _snap(curve: np.ndarray, pts: np.ndarray, reach: float) -> np.ndarray:
    """21 Dec. 2026 (loop, cycle 8): a traced curve moved onto the stroke it follows: each point (every 0.15 along
    it) to the middle of the stroke's points within `reach` of the stroke's point nearest to it."""
    c = _resample(np.asarray(curve, float), 0.15)
    P = np.asarray(pts, float)
    near = P[np.argmin(np.linalg.norm(c[:, None, :] - P[None, :, :], axis=2), axis=1)]
    w = (np.linalg.norm(near[:, None, :] - P[None, :, :], axis=2) < reach).astype(float)
    out = (w @ P) / w.sum(axis=1, keepdims=True)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(out, axis=0), axis=1) > 0.03])
    return out[keep]


def detect_lines(bev_bgr: np.ndarray, valid: np.ndarray, bev, threshold: float = 10.0,
                 kernel: float = 0.43, min_length: float = 1.8, max_thickness: float = 0.3,
                 max_y: float = 9.0, near_y: float = 4.5, exclude: np.ndarray | None = None,
                 max_gaps: float | None = 0.08, board: np.ndarray | None = None,
                 min_board: float = 0.5, line_mask: np.ndarray | None = None, order_step: float = 0.6,
                 join_far: float = 1.0, trace: bool = False, snap: float = 0.0,
                 whole: bool = False) -> list:
    """Long dark thin strokes in the bird's-eye view, each as an ordered curve (near to far).
    line_mask: the marker's pixels already found (a known board, D68); else a black-hat filter."""
    ppu = bev.px_per_unit
    if line_mask is not None:
        bh = line_mask.astype(np.uint8) * 255
        threshold = 10.0
    else:
        L = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
        k = max(5, int(round(kernel * ppu)) | 1)
        bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ok = valid > 0
    if exclude is not None:
        ok &= exclude == 0
    # rows beyond max_y: too far to trust (and the wall behind the board is there)
    _, r_far = bev.to_px(0.0, max_y)
    ok[: max(int(r_far), 0)] = False
    m = ((bh > threshold) & ok).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    curves = []
    far_pieces = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 25:
            continue
        x0, y0, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
        if max(w, h) < min_length * ppu * 0.6:
            continue
        ys, xs = np.nonzero(labels[y0:y0 + h, x0:x0 + w] == i)
        ys, xs = ys + y0, xs + x0
        thick = max(2.0 * float(np.percentile(dist[ys, xs], 90)), 1.0) / ppu
        length = area / ppu ** 2 / thick
        if thick > max_thickness or length < min_length:
            continue
        X, Y = bev.to_floor(xs + 0.5, ys + 0.5)
        pts = _thin(np.column_stack([X, Y]), 0.15)
        if len(pts) < 8:
            continue
        if pts[:, 1].min() > near_y:
            # a far piece: kept aside, joined below to a line it goes on from (a line's far part
            # is often cut off from its near part by a lighter patch - on the real pink board the
            # inner line's bend into a corner, the one thing that shows the road turns, 18 Dec.)
            far_pieces.append(pts)
            continue
        if trace:
            # the sliding window walks the stroke's middle (see _trace); the near end: the point
            # nearest the car of the stroke's points
            curve = _trace(pts, int(np.argmin(np.hypot(pts[:, 0], pts[:, 1]))))
            if whole and len(curve) >= 2:
                # 21 Dec. 2026 (loop, cycle 8; default off): a line running across the road ahead has its nearest
                # point in its middle, and the walk from there took only one half of it - now the left one, now the
                # right one (out of a U-turn the outer line ahead jumped so between "left wall" and "right wall").
                # Walked again from the far end found: if the stroke goes on past the start, that is the line, from
                # its end nearer the car
                back = _trace(pts, int(np.argmin(np.linalg.norm(pts - curve[-1], axis=1))))
                arc = lambda c: float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()) if len(c) > 1 else 0.0
                if arc(back) > arc(curve) + 0.6:
                    curve = back[::-1] if np.hypot(*back[-1]) < np.hypot(*back[0]) else back
            if snap > 0 and len(curve) >= 6:
                # 21 Dec. 2026 (loop, cycle 8; default off): the traced middle put back onto the stroke. The window
                # (0.45) and the smoothing below (over 1.5 camera heights) cut the corners of a tight bend - the
                # inner line round a U-turn's tip - and the gap test below then found no marker under the curve in
                # 28-56% of it, called the line dashed and dropped it: the inner line, whole and clear in the
                # picture, was missed for the whole U-turn (real_pink, 17-20 s of bench seed 3)
                curve = _snap(curve, pts, snap)
        else:
            pts = _thin(pts, 0.25)                      # one point across the stroke
            curve = _order(pts, int(np.argmin(pts[:, 1])), max_step=order_step)
        # from its near end on, as far as it goes on without a gap (a long stroke may fork far off)
        if len(curve) < 6 or np.linalg.norm(np.diff(curve, axis=0), axis=1).sum() < min_length:
            continue
        curve = _smooth(curve, 1 if (trace and snap > 0) else 2)
        # a solid line, not the dashed one: along a dashed line the darkness drops in every gap
        # (on the real boards 1 cm in every 5); a few dashes blurred together still show it
        if max_gaps is not None:
            along = _resample(curve, 0.05)
            along = along[along[:, 1] < 5.0]          # farther the picture is too blurred to see gaps
            c, r = bev.to_px(along[:, 0], along[:, 1])
            c = np.clip(np.round(c).astype(int), 0, bh.shape[1] - 1)
            r = np.clip(np.round(r).astype(int), 0, bh.shape[0] - 1)
            # the darkest pixel across the line at each step (the curve may sit a pixel off it)
            dark = np.maximum.reduce([bh[np.clip(r + dr, 0, bh.shape[0] - 1), np.clip(c + dc, 0, bh.shape[1] - 1)]
                                      for dr in (-2, 0, 2) for dc in (-2, 0, 2)])
            if len(along) >= 20 and float(np.mean(dark < 0.5 * threshold)) > max_gaps:
                continue
        # a line drawn on the board has the board on both sides of it (not a stripe of the floor)
        if board is not None:
            t = np.gradient(curve, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
            nrm = np.column_stack([t[:, 1], -t[:, 0]])
            ok_sides = []
            for side in (-1.0, 1.0):
                q = curve + side * 0.3 * nrm
                c, r = bev.to_px(q[:, 0], q[:, 1])
                c = np.clip(np.round(c).astype(int), 0, board.shape[1] - 1)
                r = np.clip(np.round(r).astype(int), 0, board.shape[0] - 1)
                inside = valid[r, c] > 0
                ok_sides.append(float(board[r, c][inside].mean()) if inside.sum() >= 3 else 1.0)
            if min(ok_sides) < min_board:
                continue
        curves.append(curve)
    if join_far > 0:
        for pts in far_pieces:
            for j, c in enumerate(curves):
                d = np.linalg.norm(pts - c[-1], axis=1)
                k = int(np.argmin(d))
                if d[k] > join_far:
                    continue
                # it must go on the way the line was going, not double back along it
                head = c[-1] - c[max(len(c) - 4, 0)]
                piece = _order(_thin(pts, 0.25), k if len(pts) == len(_thin(pts, 0.25)) else
                               int(np.argmin(np.linalg.norm(_thin(pts, 0.25) - c[-1], axis=1))), max_step=order_step)
                if len(piece) < 4 or np.dot(piece[min(3, len(piece) - 1)] - c[-1], head) <= 0:
                    continue
                curves[j] = _smooth(np.vstack([c, piece]), 2)
                break
    return curves


# Board colors (D70): a board is known by its own colors only - the color of the board and the dark
# marker drawn on it - never by the floor it lies on. Everything that is neither is "not board",
# whatever floor that is. Lab, OpenCV 8-bit (a, b around 128). `ref`: a typical board color, used
# until the board's own color is learned in front of the car; `ab_tol`: how far the board's own
# color (hue/chroma) wanders with light and camera; `l_drop`: how much darker a shaded patch of
# the board may be; `accept`: what a learned color must look like to count as this board's color.
COLOR_CLASSES = {
    "pink":  {"ref": (160.0, 160.0, 124.0), "ab_tol": 14.0, "l_drop": 50.0,
              "accept": lambda L, a, b: ((a - 128) >= 12) & ((a - 128) >= np.abs(b - 128))},
    "white": {"ref": (180.0, 128.0, 126.0), "ab_tol": 9.0, "l_drop": 35.0,
              "accept": lambda L, a, b: (np.hypot(a - 128, b - 128) <= 10) & (L >= 120)},
    "green": {"ref": (150.0, 100.0, 145.0), "ab_tol": 14.0, "l_drop": 50.0,
              "accept": lambda L, a, b: (128 - a) >= 10},
}


def color_class(spec: dict) -> dict:
    """The color class of a board spec (kind "color"), with the spec's own overrides."""
    base = COLOR_CLASSES[spec.get("color", "white")]
    return {**base, **{k: spec[k] for k in ("ab_tol", "l_drop") if k in spec}}


def board_pixels(lab: np.ndarray, spec: dict, ref=None, l_now: float | None = None) -> np.ndarray:
    """Pixels in the board's own color (kind "color", D70). Once the board's color is learned (ref):
    hue and chroma near it, and not much darker than the board is in this frame (l_now: the camera's
    exposure wanders) - shade is allowed, glare too. Before: anything of the board's kind of color."""
    cls = color_class(spec)
    lab = lab.astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    if ref is None:
        r = cls["ref"]
        return cls["accept"](L, a, b) & (L > r[0] - cls["l_drop"] - 20)
    r = np.asarray(ref, np.float32)
    dab = np.hypot(a - r[1], b - r[2])
    near = (dab < cls["ab_tol"]) & (L > (r[0] if l_now is None else l_now) - cls["l_drop"])
    if spec.get("accept_class"):
        # ...or anything of the board's kind of color: on the real pink board, the far side under
        # the lamp's glare is a paler pink (a* 158 against 179 in front of the car), farther from
        # the learned color than any tolerance that keeps the floor out - and the board ended there,
        # with a "border" in the middle of it (18 December 2026). A pink is a pink.
        near |= cls["accept"](L, a, b) & (L > (r[0] if l_now is None else l_now) - cls["l_drop"])
    return near


def off_board(region: np.ndarray, valid: np.ndarray, bev, big_area: float = 2.0) -> np.ndarray:
    """What is seen but is not the board (the board with its lines filled in): one large area, not a
    speck. Used as "floor" by the floor guard (D54) - whatever the floor really is (D70)."""
    m = ((valid > 0) & (region == 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= big_area * bev.px_per_unit ** 2
    return keep[labels]


def board_masks(bev_bgr: np.ndarray, valid: np.ndarray, bev, spec: dict):
    """A known board (D68): which pixels are the board, which are the marker drawn on it, and
    where the board ends (its border with the floor).

    spec: kind "pink" (board: a >= a_min, L >= l_min) or "white" (board: L >= white_l, a and b
    within chroma of gray); line_dark: the marker is this much darker than the board.
    Returns (board region with its lines, marker mask, border points in floor coordinates)."""
    lab = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.int16)
    a = lab[:, :, 1].astype(np.int16)
    b = lab[:, :, 2].astype(np.int16)
    ok = valid > 0
    kind = spec.get("kind", "pink")
    if kind == "color":
        ref = spec.get("_ref")
        board = board_pixels(lab, spec, ref)
        if ref is not None:
            # this frame's brightness of the board, right in front of the car (exposure wanders)
            c0, r0 = bev.to_px(np.array([-0.7, 0.7]), np.array([bev.y_near + 2.2, bev.y_near + 0.8]))   # above the LED glow (D70)
            y0, y1 = int(np.clip(min(r0), 0, L.shape[0] - 1)), int(np.clip(max(r0), 0, L.shape[0] - 1))
            x0, x1 = int(np.clip(min(c0), 0, L.shape[1] - 1)), int(np.clip(max(c0), 0, L.shape[1] - 1))
            near = board[y0:y1 + 1, x0:x1 + 1] & (valid[y0:y1 + 1, x0:x1 + 1] > 0)
            if near.sum() >= 50:
                l_now = float(np.median(L[y0:y1 + 1, x0:x1 + 1][near]))
                board = board_pixels(lab, spec, ref, l_now=float(np.clip(l_now, ref[0] - 40, ref[0] + 40)))
    elif kind == "pink":
        board = (a >= spec.get("a_min", 140)) & (L >= spec.get("l_min", 60))
    elif kind == "learn":
        # the board's color learned from what is right in front of the car (perception keeps it)
        ref = spec.get("_ref")
        if ref is None:
            return np.zeros_like(valid, np.uint8), np.zeros_like(valid, np.uint8), np.zeros((0, 2))
        w = np.array([spec.get("l_weight", 0.5), 1.0, 1.0], np.float32)    # light changes more than hue
        d = np.linalg.norm((lab.astype(np.float32) - np.asarray(ref, np.float32)) * w, axis=2)
        board = d < spec.get("tol", 22)
    else:
        c = spec.get("chroma", 14)
        board = (L >= spec.get("white_l", 150)) & (np.abs(a - 128) <= c) & (np.abs(b - 128) <= c)
    board &= ok
    if spec.get("board_specks", 0) > 0:
        # 20 Dec. 2026 (loop, cycle 6; default off): board-colored specks smaller than this (pixels of the bird's-eye
        # view) are not the board. On a dark wood floor (simulator: L 80, a 138-141, b 141-143 against the board's
        # 122 / 164 / 125) ~2% of the grain's pixels pass as pink, in specks of 2-5 pixels; the closing below
        # bridged them into the board's region, the grain inside it was taken for marker lines along the border,
        # and the road's middle was put on the floor (bench real_pink_r+68 seed 3 at 28.3 s: the car steered off
        # the board into it). Only pieces smaller than this go: the board itself, and a thin strip of it beyond an
        # edge line, are long pieces. (Measured, tools/sim_perception.py: wrong roads fewer with the car on the
        # middle, but more with it weaving over the edge lines - real_pink seed 2, the outer line beside a dark
        # wood floor: 0.075 of frames against 0.008. An opening 3 x 3 instead did the same)
        b8 = board.astype(np.uint8)
        n_s, lab_s, st_s, _ = cv2.connectedComponentsWithStats(b8, connectivity=8)
        keep_s = st_s[:, cv2.CC_STAT_AREA] >= int(spec["board_specks"])
        keep_s[0] = False
        board = keep_s[lab_s]
    ppu = bev.px_per_unit
    k = max(3, int(round(spec.get("fill", 0.45) * ppu)) | 1)
    region = cv2.morphologyEx(board.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # the board is the piece under the car (the nearest rows in the middle)
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=8)
    if n <= 1:
        return np.zeros_like(region), np.zeros_like(region), np.zeros((0, 2))
    c0, r0 = bev.to_px(0.0, bev.y_near + 0.6)
    H, W = region.shape
    r0, c0 = int(np.clip(r0, 0, H - 1)), int(np.clip(c0, 0, W - 1))
    win = lab_cc[max(r0 - 15, 0):r0 + 1, max(c0 - 30, 0):c0 + 30]
    ids = np.bincount(win[win > 0].ravel(), minlength=n) if (win > 0).any() else None
    keep = int(np.argmax(ids)) if ids is not None and ids.max() > 0 else 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = (lab_cc == keep).astype(np.uint8)
    ref = float(np.median(L[(region > 0) & board])) if ((region > 0) & board).any() else 128.0
    marker = (region > 0) & ~board & (L < ref - spec.get("line_dark", 40))
    if spec.get("glare_dl", 0) > 0:
        # glare (19 Dec.: under a lamp the black lines shine white in patches and vanish there): pixels
        # much brighter than the board and nearly colourless are not board and not floor - unknown. A
        # line that runs into such a patch is closed across it, so it is not cut in two
        chroma = np.hypot(a - 128, b - 128)
        glare = ok & (L > ref + spec["glare_dl"]) & (chroma < spec.get("glare_chroma", 18))
        if glare.any():
            kg = max(3, 2 * int(round(spec.get("glare_bridge", 0.6) * ppu / 2)) + 1)
            closed = cv2.morphologyEx(marker.astype(np.uint8), cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg, kg))) > 0
            near_g = cv2.dilate(glare.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            marker |= closed & near_g & (region > 0)
    if spec.get("edge_reach", 0) > 0:
        # a line along the board's own edge, with only a thin strip of board beyond it: the closing
        # above has nothing on its far side to close against, so the line is not "on the board" -
        # 19 Dec. 20:23: the outer line along the bottom of the real board was missed for seconds,
        # the road's left edge was guessed, wrong, and the car turned hard left). Dark pixels just
        # off the board's region count too
        kr = max(3, 2 * int(round(spec["edge_reach"] * ppu)) + 1)
        near_b = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kr, kr))) > 0
        marker |= near_b & ok & ~board & (L < ref - spec.get("line_dark", 40))
    if spec.get("line_local"):
        # ...or darker than the board right around it: far off, and under glare, a line is
        # blurred lighter than the board's darkness test allows - the inner line's bend into a
        # corner on the real pink board was missed, and the turn seen only when close (18 Dec.)
        kk = max(5, int(round(0.45 * ppu)) | 1)
        bh = cv2.morphologyEx(L.astype(np.uint8), cv2.MORPH_BLACKHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        marker |= (region > 0) & (bh > spec["line_local"])
    if spec.get("marker_mix_tol", 0) > 0 and marker.any():
        # 20 Dec. 2026 (loop, cycle 6; default off): the marker is black ink on the board, so its color lies
        # between black (a, b = 128) and the board's own color - blurred, a line is a mix of the two. A dark
        # floor is not: in the simulator a dark wood floor (L 80 against the board's 122, a 138-141, b 141-143)
        # passed the darkness test, the closing above took patches of it into the board's region, and its
        # grain came out as lines along the board's border - the road's middle was put on the floor and the
        # car steered off the board into it (bench real_pink_r+68 seed 3 at 28.3 s, 14 s out). Real lines on
        # the pink board (tracks/photos/pink.jpg) lie within 4.5 of that mix (99%); the dark wood 15 off it
        sel = (region > 0) & board
        if sel.sum() >= 50:
            ra, rb = float(np.median(a[sel])), float(np.median(b[sel]))
            u = np.array([ra - 128.0, rb - 128.0])
            n_u = float(np.hypot(*u))
            if n_u > 4.0:                           # a colorless board (white): every dark is a mix of it
                u /= n_u
                qa, qb = a.astype(np.float32) - 128.0, b.astype(np.float32) - 128.0
                t = np.clip(qa * u[0] + qb * u[1], 0.0, n_u)
                perp = np.hypot(qa - t * u[0], qb - t * u[1])
                marker &= perp <= float(spec["marker_mix_tol"])
    # the border: board pixels next to seen pixels that are not board
    # (only well inside the picture: at the edge of the seen area the board's mask is cut, not ended)
    inner = cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    outside = (inner & (region == 0)).astype(np.uint8)
    # the floor is a wide patch, not a stroke: a not-board patch no wider than a line is a line the
    # closing did not fill (far off, a line is blurred to several times its width) - on the real
    # pink board the border was found all along the edge lines, and the free road looked closed
    # where it was open (18 December 2026)
    min_w = spec.get("floor_min_width", 0.5) * ppu
    if min_w > 0 and outside.any():
        n_o, lab_o, _, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
        dt = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
        widest = np.zeros(n_o, np.float32)
        np.maximum.at(widest, lab_o.ravel(), dt.ravel())
        wide = widest * 2.0 >= min_w
        wide[0] = False
        outside = wide[lab_o].astype(np.uint8)
    edge = (region > 0) & inner & (cv2.dilate(outside, np.ones((3, 3), np.uint8)) > 0)
    ys, xs = np.nonzero(edge)
    if len(xs):
        X, Y = bev.to_floor(xs + 0.5, ys + 0.5)
        border = _thin(np.column_stack([X, Y]), 0.2)
    else:
        border = np.zeros((0, 2))
    return region, marker.astype(np.uint8), border


def learn_board(bev_bgr: np.ndarray, valid: np.ndarray, bev, ref=None, rate: float = 0.05, accept=None):
    """The board's color (Lab) from the patch right in front of the car - the car is put down on
    the board - leaving out the marker (dark) pixels. ref: the color so far (updated slowly).
    accept(L, a, b): a known board's color class (D70) - a patch of another color is not learned."""
    c0, r0 = bev.to_px(np.array([-0.7, 0.7]), np.array([bev.y_near + 2.2, bev.y_near + 0.8]))   # above the LED glow (D70)
    H, W = valid.shape
    x0, x1 = int(np.clip(min(c0), 0, W - 1)), int(np.clip(max(c0), 0, W - 1))
    y0, y1 = int(np.clip(min(r0), 0, H - 1)), int(np.clip(max(r0), 0, H - 1))
    patch = cv2.cvtColor(bev_bgr[y0:y1 + 1, x0:x1 + 1], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    ok = valid[y0:y1 + 1, x0:x1 + 1].reshape(-1) > 0
    patch = patch[ok]
    if len(patch) < 50:
        return ref
    light = patch[patch[:, 0] >= np.median(patch[:, 0]) - 25]
    m = np.median(light, axis=0)
    if accept is not None and not accept(*map(float, m)):
        return ref
    if ref is None:
        return m
    ref = np.asarray(ref, np.float32)
    if np.linalg.norm(m - ref) > 30:        # something else in front of the car (the floor): keep
        return ref
    return (1 - rate) * ref + rate * m


def _x_near(curve: np.ndarray) -> float:
    """Sideways position of a curve where it is nearest the car."""
    return float(curve[0, 0])


def _match(curve: np.ndarray, prev: np.ndarray | None) -> float:
    """How far a curve lies from where the wall was (median of nearest distances); inf if unknown."""
    if prev is None or len(prev) < 2:
        return np.inf
    d = np.min(np.linalg.norm(curve[:, None, :] - prev[None, :, :], axis=2), axis=1)
    return float(np.median(d))


def _inward(curve: np.ndarray, shift: float, to_right: bool) -> np.ndarray:
    """The curve moved sideways by `shift`, to the right of its direction of travel (or left)."""
    t = np.gradient(curve, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    right = np.column_stack([t[:, 1], -t[:, 0]])
    return curve + (right if to_right else -right) * shift


def _runs_against(new, prev) -> bool:
    """20 Dec. 2026 (loop, cycle 6b): True when a curve runs the opposite way to the wall it matches: the mean of
    the dot products of their directions at the nearest point pairs is clearly negative."""
    a, b = np.asarray(new, float)[:, :2], np.asarray(prev, float)[:, :2]
    ta, tb = np.gradient(a, axis=0), np.gradient(b, axis=0)
    ta /= np.linalg.norm(ta, axis=1, keepdims=True) + 1e-9
    tb /= np.linalg.norm(tb, axis=1, keepdims=True) + 1e-9
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    j = np.argmin(d, axis=1)
    near = d[np.arange(len(a)), j] < 0.6
    if near.sum() < 3:
        return False
    return float(np.mean(np.sum(ta[near] * tb[j[near]], axis=1))) < -0.5


def _from_near(c):
    """A line that goes out and comes back (both ends near, its middle well beyond them) is turned to
    start at its end nearest the car; any other line is left as it is."""
    if c is None or len(c) < 3:
        return c
    c = np.asarray(c, float)
    far = float(np.max(c[:, 1]))
    if far - max(c[0, 1], c[-1, 1]) < 1.0:
        return c
    return c[::-1].copy() if np.hypot(*c[-1, :2]) < np.hypot(*c[0, :2]) - 0.2 else c


class Corridor:
    """The two walls of the road, kept from frame to frame."""

    def __init__(self, default_width: float = 3.5, keep_frames: int = 12, rear_axle: float = 1.125,
                 car_half: float = 0.47, wall_angle: float = 180.0):
        self.default_width = default_width
        self.wall_angle = wall_angle      # a new side wall starts within this angle of the car's way
        self.order_by_wall = False        # the middle in the walls' own order (see center)
        self.check_pair = False           # the two walls must be one road (see _check_pair)
        self.keep_tracked = False         # the wall followed so far wins over a farther labelled line
        self.infer_after = -1             # the missing edge from the dashes (-1 off; see _infer)
        self.orient_walls = False         # each wall from its end nearest the car
        self.mid_extend_only = False      # the second wall's middle only beyond the first one's ends
        self.width_interior = False       # the road's width only where the other wall goes on past (see update)
        # 20 Dec. (loop, cycle 3): which percentile of the wall-to-wall distances is the road's width (50 = the
        # median, as before). The nearest distance between two parallel edges is never less than the road's
        # width, only more (a wall's end, a far point with the camera's pitch error): against the simulator's
        # truth the width came out 0.27 too big (median; p90 +0.78), and a lone wall moved inward by half of
        # it put the road's middle to the inside of the bend
        self.width_pct = 50.0
        self.infer_min_len = 0.0          # a guessed edge at least this long, going away from the car
        # 20 Dec. (loop, cycle 6b): > 0: a wall with no dash label is turned round when the car lies beyond its road
        # side by more than this (camera heights) - the car is on the road unless a crossing was seen (track_cross)
        # or the dashes say so (flip_outside). Simulator, coming out of a right U-turn on the pink board: the outer
        # line ran across ahead, from the car's left near to its right far; a frame cut it and its "nearest end"
        # became its middle (3.31 away against 3.41), so the left wall ran from the middle back to the left -
        # its road side, its right, beyond the line. The middle went into the strip beyond the line and the car
        # followed it off the road (3 runs out of 6). 0 = off (as before). Tried at 0.2: worse on the perception
        # bench (real_pink wrong_road 0.238 -> 0.342 and 0.052 -> 0.122) - near a wall's end the car is off its end,
        # not beside it, and the side test turned good walls round. See wall_keep_dir
        self.wall_car_side = 0.0
        # 20 Dec. (loop, cycle 6b): True = a wall that is the same line as before (matched) keeps its direction - a new
        # piece running the other way along it is turned round. The case above: the frame's piece of the line began
        # at its cut middle, and the wall, followed left to right until then, ran right to left from that frame on.
        # False = off (as before)
        self.wall_keep_dir = False
        # 21 Dec. 2026 (loop, cycle 8): a line is no wall of this road when another edge line, seen now, lies between it and
        # the car (the straight way from the car to its nearest point crosses that line) - it belongs to another
        # stretch of road. Unless the dashes say the road is beyond the nearer line (the car is outside the road).
        # Simulator, real_pink_r+68 seed 4 at 46.4 s, a left bend: the outer line ran across 2.3 ahead, a followed
        # wall; behind it, 5.5 ahead, the next stretch's line got the "right edge" label from that stretch's own
        # dashes and took the wall's place (keep_tracked compares sideways distances only: 0.5 against 1.2); the
        # road's middle was lost, the wheel let go of its left lock, "no line", and the car went over the outer line
        self.wall_in_sight = False
        self.flip_outside = False         # a lone edge the dashes call the other one: the car is outside the road
        self.track_cross = False          # an edge line crossed keeps its role: the car is outside the road
        # 21 Dec. 2026 (loop, cycle 8; default off): the dashes can say a line was not crossed. A line taken for the
        # right edge, now on the car's left, "was crossed" - and stayed so for up to 3 x keep_frames - even where
        # the dashes, on its other side, called it the left edge: a line across ahead cut at another place slid from
        # x +0.5 to -0.2 (col:pink:rand:1_cw seed 2 at 25.6 s, the road's middle beyond the line for 4.7 s)
        self.cross_dashes = False
        self.cross_angle = 0.0            # 21 Dec. (loop, cycle 8): > 0: only a line within this angle of the car's way
        # 21 Dec. 2026 (loop, cycle 8; default off): a line that lies where one of the walls was is that wall, on
        # whichever side of the car its near end is, and keeps the wall's direction; the other wall may not take
        # it. Only the dashes overrule it. Out of a right U-turn the outer line runs across ahead: its near end slid
        # from the car's left to its right, the LEFT wall became the RIGHT one, the middle went beyond the line
        self.wall_identity = False
        self.identity_frames = 5          # ...after this many frames in a row of saying so
        self._against = {-1: 0, 1: 0}
        self.flip_reach = 0.0             # 20 Dec. 2026 (loop, cycle 6): a lone line ahead labelled by the dashes this far along it (0 off)
        self.cross_match = 0.5            # ...the same line: this close to where it was (camera heights)
        self.cross_near = 2.6             # ...crossed only where it comes into view (its near end this close)
        self.outside, self.outside_t = 0, 0   # -1: out over the left edge, +1: over the right edge
        self._x_left = self._x_right = None
        self.infer_reach = 7.0            # ...from the dashes along this much of the seen edge's near part
        self.local_sides = 0.0            # which edge a line is: by the dashes beside its first metres
        self.keep_frames = keep_frames
        self.rear_axle = rear_axle
        self.car_half = car_half
        self.reset()

    def reset(self):
        self.left = self.right = None
        self.left_age = self.right_age = 0
        self.left_inferred = self.right_inferred = False
        self.width = None
        self.fake = False
        self._against = {-1: 0, 1: 0}

    def edge_sides(self, curves, dashes) -> list:
        """Which edge of the road each solid line is, by where the dashed middle line lies from
        it (18 December 2026): dashes on a line's right make it the road's LEFT edge (-1), on its
        left the RIGHT edge (+1); 0 where no dash is near. The road is always solid | dashes |
        solid, so this holds wherever the car is - also when it has crossed an edge line, and the
        line it crossed is now on its other side (it drove along the pink board's outer edge,
        outside the line, taking it for the right edge)."""
        out = []
        D = np.array([[b.cx, b.cy] for b in dashes], float) if dashes else np.zeros((0, 2))
        lane = self.width or self.default_width
        for c in curves:
            c = np.asarray(c, float)
            if len(D) == 0 or len(c) < 3:
                out.append(0)
                continue
            d = np.linalg.norm(D[:, None, :] - c[None, :, :], axis=2)
            j = np.argmin(d, axis=1)
            near = (d[np.arange(len(D)), j] < 0.8 * lane) & (d[np.arange(len(D)), j] > 0.15 * lane)
            if self.local_sides:
                # only the dashes beside the line's near part (18 Dec.: the inner line round a
                # U-turn's tip has dashes on its left on one leg and on its right on the other -
                # what counts is the leg the car is on)
                arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
                near &= arc[j] < self.local_sides
            if near.sum() < 2:
                out.append(0)
                continue
            jj = np.clip(j[near], 1, len(c) - 1)
            t = c[jj] - c[jj - 1]
            r = D[near] - c[jj]
            cross = t[:, 0] * r[:, 1] - t[:, 1] * r[:, 0]
            right = (cross < 0).sum()
            left = (cross > 0).sum()
            out.append(-1 if right >= 2 * max(left, 1) else (1 if left >= 2 * max(right, 1) else 0))
        return out

    def _far_side(self, c, dashes) -> int:
        """20 Dec. 2026 (loop, cycle 6): which edge a line is by the dashes beside its first flip_reach camera
        heights (see update): -1 left edge (all of them on its right), +1 right edge, 0 unsure or mixed."""
        D = np.array([[b.cx, b.cy] for b in dashes], float)
        c = np.asarray(c, float)[:, :2]
        if len(D) < 2 or len(c) < 3:
            return 0
        lane = self.width or self.default_width
        d = np.linalg.norm(D[:, None, :] - c[None, :, :], axis=2)
        j = np.argmin(d, axis=1)
        dj = d[np.arange(len(D)), j]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        near = (dj < 0.8 * lane) & (dj > 0.15 * lane) & (arc[j] < self.flip_reach) & (j > 0) & (j < len(c) - 1)
        if near.sum() < 2:
            return 0
        jj = j[near]
        t = c[jj + 1] - c[jj - 1]
        r = D[near] - c[jj]
        cross = t[:, 0] * r[:, 1] - t[:, 1] * r[:, 0]
        if (cross < 0).all():
            return -1
        if (cross > 0).all():
            return 1
        return 0

    def _pick(self, curves, side: int, prev, sides=None):
        """The wall on one side (-1 left, +1 right): the nearest curve on that side, or the one
        closest to where that wall was. A line the dashes show to be the other edge is never
        taken; one they show to be this edge is taken even on the car's other side (the car is
        then outside the road)."""
        sides = sides or [0] * len(curves)
        ident = getattr(self, "_ident", {})
        if ident:       # 21 Dec. 2026 (loop, cycle 8): see wall_identity
            mine = [c for c in curves if ident.get(id(c), 0) == side]
            pairs = [(c, k) for c, k in zip(curves, sides) if ident.get(id(c), side) == side]
            curves, sides = [c for c, _ in pairs], [k for _, k in pairs]
            if mine:
                c0 = min(mine, key=lambda c: _match(c, prev))
                near = [c for c, k in zip(curves, sides) if k == side and side * _x_near(c) > 0]
                if not near or min(abs(_x_near(c)) for c in near) > abs(_x_near(c0)) - 0.3:
                    return c0
        def beside(c):
            # a side edge runs along the car near it - not a line seen across the road ahead (at a
            # corner the outer line ahead got the right edge's label, on the car's left, and the
            # car "went back to the road" to the left, off the board: 18 Dec.)
            c = np.asarray(c, float)
            if c[0, 1] > 1.5 or len(c) < 3:
                return False
            k = min(len(c) - 1, max(2, int(np.searchsorted(np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1)), 1.0))))
            d = c[k] - c[0]
            return abs(np.degrees(np.arctan2(d[0], d[1]))) < 40.0
        known = [c for c, k in zip(curves, sides) if k == side and (side * _x_near(c) > 0 or beside(c))]
        if self.keep_tracked and prev is not None and not getattr(self, ("left" if side < 0 else "right") + "_inferred", False):
            # the line followed so far, still on its side of the car, wins over a farther line the
            # dashes call this edge (18 Dec. 17:29: out of the U-turn the car's own dashes were out
            # of view and the next leg's dashes, beyond the near line, made the far outer line "the
            # right edge"; the car aimed between it and nothing, and crossed the near line)
            lab = {id(c): k for c, k in zip(curves, sides)}
            cont = [c for c in curves if _match(c, prev) < 0.6 and side * _x_near(c) > 0
                    and lab.get(id(c), 0) != -side]           # not one the dashes call the other edge
            if cont:
                c0 = min(cont, key=lambda c: _match(c, prev))
                if not known or min(abs(_x_near(c)) for c in known) > abs(_x_near(c0)) + 0.3:
                    return c0
        if known:
            return min(known, key=lambda c: abs(_x_near(c)))
        def along(c):
            # a side wall runs roughly the car's way where it starts (a line seen across the road
            # ahead is not one: at the U-turn's exit the line across was taken for the right wall,
            # the middle ran off to the left and the car turned left over it - 18 Dec.)
            c = np.asarray(c, float)
            if len(c) < 3:
                return False
            k = min(len(c) - 1, 4)
            d = c[k] - c[0]
            return abs(np.degrees(np.arctan2(d[0], d[1]))) < self.wall_angle
        cands = [c for c, k in zip(curves, sides) if k == 0 and side * _x_near(c) > self.car_half * 0.5
                 and (self.wall_angle >= 180 or along(c) or (prev is not None and _match(c, prev) < 0.6))]
        if not cands:
            return None
        if prev is not None:
            scored = [(_match(c, prev), c) for c in cands]
            d, best = min(scored, key=lambda s: s[0])
            if d < 0.6:
                return best
            # the wall seen before is not among them: the nearest one on that side, if it is not
            # farther than a road away
        best = min(cands, key=lambda c: abs(_x_near(c)))
        return best if abs(_x_near(best)) < 1.3 * (self.width or self.default_width) else None

    def update(self, curves: list, motion=None, dashes=None):
        """curves: this frame's dark thin strokes; motion: (distance, turn) since the last frame;
        dashes: this frame's dash blobs (which side of each line the middle is)."""
        if motion is not None:
            d, dth = motion
            if self.left is not None:
                self.left = move_points(self.left, d, dth, self.rear_axle)
            if self.right is not None:
                self.right = move_points(self.right, d, dth, self.rear_axle)
        if self.orient_walls:
            # a line that turns back (round a U-turn's tip) runs from its end nearest the car (19 Dec.
            # 20:23: the inner line round the tip came starting on the far leg - the corridor's right wall
            # ran from the far side round to the near side, the road's middle came out backwards)
            curves = [_from_near(c) for c in curves]
        sides = self.edge_sides(curves, dashes) if dashes else None
        self.sides = sides
        self._ident = self._identity(curves, sides) if self.wall_identity else {}
        pc, ps = curves, sides
        if self.wall_in_sight and not self.outside:
            ok_ = self._in_sight(curves, sides or [0] * len(curves))
            pc = [c for c, k in zip(curves, ok_) if k]
            ps = [c for c, k in zip(sides, ok_) if k] if sides is not None else None
        left = self._pick(pc, -1, self.left, ps)
        right = self._pick(pc, +1, self.right, ps)
        if left is not None and right is not None and left is right:
            right = None
        if self.wall_car_side > 0 and not self.outside:
            lab = {id(c): k for c, k in zip(curves, sides)} if sides is not None else {}
            if left is not None and lab.get(id(left), 0) == 0:
                left = self._car_side(left, +1)
            if right is not None and lab.get(id(right), 0) == 0:
                right = self._car_side(right, -1)
        if self.track_cross:
            # a solid edge line crossed (19 Dec. 23:33): the line the car followed as its left edge is now
            # on its right - the car went over it, out of the road. It stays the road's LEFT edge (the road
            # lies beyond it), whatever is on this side now: the strip between two roads looks just like
            # a road (two solid lines), and the car drove up it as if it were one
            pl, pr = self.left, self.right                    # where the edges were, moved with the car
            # the same line (any line seen, picked as an edge or not) on the other side of the car now
            crossed = None
            if not self.outside:
                for c in curves:
                    # a line is crossed beside the car, where it comes into view - not one running across
                    # the road ahead, whose near end slides from side to side as the car turns into it
                    if c is None or len(c) < 3 or c[0, 1] > self.cross_near:
                        continue
                    if self.cross_angle > 0:
                        # 21 Dec. 2026 (loop, cycle 8): cross_near alone let them in - the camera sees nothing nearer
                        # than ~2, so in a U-turn the outer line ahead always "came into view" there
                        q_ = c[min(len(c) - 1, max(2, int(np.searchsorted(np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1)), 1.0))))] - c[0]
                        if abs(np.degrees(np.arctan2(q_[0], q_[1]))) > self.cross_angle:
                            continue
                    if pl is not None and self.left_age <= 2 and _match(c, pl) < self.cross_match \
                            and _x_near(c) > 0.1 and self._x_left is not None and self._x_left < 0:
                        crossed = (-1, c)
                    elif pr is not None and self.right_age <= 2 and _match(c, pr) < self.cross_match \
                            and _x_near(c) < -0.1 and self._x_right is not None and self._x_right > 0:
                        crossed = (1, c)
            if self.cross_dashes and sides is not None:
                # 21 Dec. 2026 (loop, cycle 8): the line called the crossed RIGHT edge has its dashes on its right (or
                # the left one on its left): it is the other edge - nothing was crossed (see __init__)
                lab_ = {id(c): k for c, k in zip(curves, sides)}
                if crossed is not None and lab_.get(id(crossed[1]), 0) == -crossed[0]:
                    crossed = None
                if self.outside:
                    was_ = pl if self.outside < 0 else pr
                    if was_ is not None and any(k == -self.outside and _match(c, was_) < self.cross_match
                                                for c, k in zip(curves, sides) if c is not None and len(c) >= 3):
                        self.outside, self.outside_t = 0, 0
                        self.left = self.right = pl = pr = None        # the wall held was the other edge
                        self.left_age = self.right_age = 0
                        left = self._pick(curves, -1, None, sides)
                        right = self._pick(curves, +1, None, sides)
            if crossed is not None:
                if crossed[0] < 0:
                    left, right = crossed[1], None
                else:
                    left, right = None, crossed[1]
                self.outside, self.outside_t = crossed[0], 0
            elif self.outside:
                # still out: only the edge crossed counts (whatever else is seen lies off the road), found
                # again among the lines seen by where it was; not seen, it is remembered
                keep_ = pl if self.outside < 0 else pr
                found = None
                if keep_ is not None:
                    for c in curves:
                        if c is not None and len(c) >= 3 and _match(c, keep_) < self.cross_match:
                            found = c
                            break
                if self.outside < 0:
                    left, right = found, None
                else:
                    left, right = None, found
                self.outside_t += 1
                # back inside: the crossed edge on its own side of the car again (or out of sight too long)
                ref = found if found is not None else keep_
                back = ref is not None and (_x_near(ref) < -0.1 if self.outside < 0 else _x_near(ref) > 0.1)
                if back or ref is None or self.outside_t > 3 * self.keep_frames:
                    self.outside, self.outside_t = 0, 0
        # where the edges were beside the car this frame (for telling a crossing next frame)
        self._x_left = _x_near(left) if left is not None else None
        self._x_right = _x_near(right) if right is not None else None
        if self.flip_outside and sides is not None and not self.outside:
            # the dashes say which edge a line is: a "right" edge with the dashes beyond it, on its right,
            # is the road's left edge, and the car is outside the road (19 Dec. 22:42: off the board's
            # edge, the outer line on the car's right, the road beyond it - the road's middle was put on
            # the car's side, on nothing)
            lab = {id(c): k for c, k in zip(curves, sides)}
            if right is not None and left is None and lab.get(id(right), 0) == -1:
                left, right = right, None
            elif left is not None and right is None and lab.get(id(left), 0) == 1:
                left, right = None, left
            if self.flip_reach > 0 and dashes and (left is None) != (right is None):
                # 20 Dec. 2026 (loop, cycle 6; default off): a lone line that starts ahead of the car (not
                # beside it) with no dashes beside its first local_sides metres - the outer line of a bend
                # seen across the car's way. Bench col:pink:rand:1_cw seed 1 at 52.4 s: the car in a right
                # bend, heading out; the left (outer) edge line ahead ran from 1.0 right of the car to the
                # right, the dashes on its right/near side, 1.8 and 3.6 along it - one within 3, so no label;
                # the line stayed the RIGHT wall, the middle was put half a road to its left, beyond it, and
                # the car drove out there and stayed out for 247 s. Here the dashes along flip_reach of the
                # line decide, only if every one of them (2 or more) is on the same side
                w = right if right is not None else left
                if lab.get(id(w), 0) == 0 and len(w) >= 3 and w[0, 1] > 1.5:
                    k = self._far_side(w, dashes)
                    if right is not None and k == -1:
                        left, right = right, None
                    elif left is not None and k == 1:
                        left, right = None, left
        for side, new in (("left", left), ("right", right)):
            prev = getattr(self, side)
            if (self.wall_keep_dir or self.wall_identity) and new is not None and prev is not None and len(prev) >= 3 and len(new) >= 3 \
                    and _match(new, prev) < 0.6 and _runs_against(new, prev):
                new = np.asarray(new, float)[::-1].copy()          # 20 Dec. (loop, cycle 6b): see __init__
            if new is not None and prev is not None and len(prev) >= 3 and _match(new, prev) < 0.6:
                # the same wall: what is seen now, then what was known beyond its far end (in a
                # turn the wall's far part leaves the picture first)
                k = int(np.argmin(np.linalg.norm(prev - new[-1], axis=1)))
                rest = prev[k + 1:]
                if len(rest):
                    far = np.min(np.linalg.norm(rest[:, None, :] - new[None, :, :], axis=2), axis=1) > 0.3
                    rest = rest[far]
                    if len(rest) and np.linalg.norm(rest[0] - new[-1]) < 1.0:
                        new = np.vstack([new, rest])
            if new is not None:
                setattr(self, side, new)
                setattr(self, side + "_age", 0)
                setattr(self, side + "_inferred", False)      # seen: what is certain wins
            else:
                age = getattr(self, side + "_age") + 1
                setattr(self, side + "_age", age)
                if age > self.keep_frames:
                    setattr(self, side, None)
        self.fake = False
        if self.infer_after >= 0 and dashes and not self.outside:
            self._infer(dashes)
        if self.check_pair and dashes:
            # a wall (seen or remembered) that runs through two dashes is the dashed middle line
            D = np.array([[b.cx, b.cy] for b in dashes], float)
            for side in ("left", "right"):
                w = getattr(self, side)
                if w is not None and len(w):
                    d = np.min(np.linalg.norm(D[:, None, :] - np.asarray(w, float)[None, :, :2], axis=2), axis=1)
                    if int((d < 0.9).sum()) >= 2:
                        setattr(self, side, None)
        if self.check_pair and self.left is not None and self.right is not None and not self.outside:
            self._check_pair(dashes, sides, curves)
        # the road's width, where both walls are seen now
        if left is not None and right is not None:
            near = left[left[:, 1] < 5.0]
            if len(near) >= 4:
                dist = np.linalg.norm(near[:, None, :] - right[None, :, :], axis=2)
                dmin = np.min(dist, axis=1)
                if self.width_interior:
                    # 20 Dec. (loop, simulator against the truth): only left points whose nearest right point
                    # lies inside the right wall, not at one of its ends - where the right wall ends sooner
                    # (in a bend, out of the picture) the nearest point is its end, farther than the road is
                    # wide, and the width came out 0.3-1.3 too big (4.1-4.9 for 3.1-3.5); a lone wall moved
                    # inward by half that put the road's middle near the car to the inside of the bend
                    j = np.argmin(dist, axis=1)
                    inner = (j > 0) & (j < len(right) - 1)
                    dmin = dmin[inner] if inner.sum() >= 4 else np.zeros(0)
                w = float(np.percentile(dmin, self.width_pct)) if len(dmin) else 0.0
                if 2.0 < w < 6.0:
                    self.width = w if self.width is None else 0.9 * self.width + 0.1 * w
        return self.left, self.right

    def _identity(self, curves, sides) -> dict:
        """21 Dec. 2026 (loop, cycle 8): {id(curve): -1 / +1} for the curves that lie where the left / right wall was
        (moved with the car; not a guessed one), unless the dashes call them the other edge."""
        out = {}
        against = {-1: False, 1: False}
        for i, c in enumerate(curves):
            if c is None or len(c) < 3:
                continue
            # ...or the wall on the line: a longer piece of it (out of the U-turn the outer line comes into view with
            # all of the next bend) lies mostly beyond what was known of it
            m = [(min(_match(c, w), _match(np.asarray(w, float), np.asarray(c, float))), side) for side, w, inf in ((-1, self.left, self.left_inferred),
                                                           (1, self.right, self.right_inferred))
                 if w is not None and len(w) >= 3 and not inf]
            if not m:
                continue
            d, side = min(m)
            if d >= self.cross_match:
                continue
            k = sides[i] if sides is not None else 0
            if k == -side:
                # the dashes call it the other edge: believed only when they go on saying so (two "dashes" may be
                # letters written on the board beyond the line, or the floor's pattern)
                against[side] = True
                if self._against[side] + 1 >= self.identity_frames:
                    continue
                sides[i] = 0
            out[id(c)] = side
        for side in (-1, 1):
            self._against[side] = self._against[side] + 1 if against[side] else 0
        if self.outside:
            return {}
        return out

    @staticmethod
    def _in_sight(curves, sides) -> list:
        """21 Dec. 2026 (loop, cycle 8): for each line, whether the straight way from the car (the camera) to its
        nearest point crosses no other line (see wall_in_sight)."""
        C = [np.asarray(c, float)[:, :2] for c in curves]
        out = []
        for i, c in enumerate(C):
            q = c[int(np.argmin(np.hypot(c[:, 0], c[:, 1])))]
            seen = True
            for j, w in enumerate(C):
                if j == i or len(w) < 3 or np.min(np.hypot(*(w - q).T)) < 0.3:
                    continue
                x0 = float(w[int(np.argmin(np.hypot(w[:, 0], w[:, 1]))), 0])
                if sides[j] * x0 < 0:            # a left edge on the right, a right edge on the left: the road is beyond it
                    continue
                a, b = w[:-1], w[1:]
                # which side of the way (0,0) -> q each end lies on, and the car and q of each piece of the line
                s1, s2 = q[0] * a[:, 1] - q[1] * a[:, 0], q[0] * b[:, 1] - q[1] * b[:, 0]
                d = b - a
                t1 = d[:, 0] * (0.0 - a[:, 1]) - d[:, 1] * (0.0 - a[:, 0])
                t2 = d[:, 0] * (q[1] - a[:, 1]) - d[:, 1] * (q[0] - a[:, 0])
                if np.any((s1 * s2 <= 0) & (t1 * t2 < 0)):
                    seen = False
                    break
            out.append(seen)
        return out

    def _car_side(self, wall, road: int):
        """20 Dec. (loop, cycle 6b): the wall in the order that puts the car on its road side (road +1: the road on
        the wall's right, a left wall; -1: on its left), judged at the wall's point nearest the car (the camera)."""
        c = np.asarray(wall, float)
        if len(c) < 3:
            return wall
        i = int(np.argmin(np.hypot(c[:, 0], c[:, 1])))
        a, b = c[max(i - 1, 0), :2], c[min(i + 1, len(c) - 1), :2]
        t = b - a
        n = np.linalg.norm(t)
        if n < 1e-6:
            return wall
        t = t / n
        side = road * (t[1] * (0.0 - c[i, 0]) - t[0] * (0.0 - c[i, 1]))   # > 0: the car on the road side
        return c[::-1].copy() if side < -self.wall_car_side else wall

    def _infer(self, dashes):
        """The edge line not seen, from the one seen and the dashes (18 December 2026): the road is
        edge | dashes | edge, so the missing edge is the seen one mirrored over the dashed line, as
        far beyond the dashes as the seen edge is before them. Only a guess: it fills in where
        nothing better is known (no line on that side, or one remembered longer than infer_after
        frames), and the moment a line is seen on that side it replaces the guess."""
        D = np.array([[b.cx, b.cy] for b in dashes], float)
        if len(D) < 3:
            return
        lane = self.width or self.default_width
        for side, other in (("left", "right"), ("right", "left")):
            W = getattr(self, other)
            if W is None or getattr(self, other + "_age") != 0 or getattr(self, other + "_inferred"):
                continue                                  # mirror only an edge seen in this frame
            mine = getattr(self, side)
            if mine is not None and not getattr(self, side + "_inferred") \
                    and getattr(self, side + "_age") <= self.infer_after:
                continue                                  # a line seen lately: it stays
            W = np.asarray(W, float)[:, :2]
            if len(W) < 3:
                continue
            d = np.linalg.norm(D[:, None, :] - W[None, :, :], axis=2)
            j = np.argmin(d, axis=1)
            dist = d[np.arange(len(D)), j]
            jj = np.clip(j, 1, len(W) - 1)
            t = W[jj] - W[jj - 1]
            t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
            r = D - W[j]
            cross = t[:, 0] * r[:, 1] - t[:, 1] * r[:, 0]
            # only the part of the edge beside the car, taken the way the car goes (18 Dec.: the
            # inner line round a U-turn's tip is one curve for both legs - its far leg's dashes
            # gave a guess on the far leg's outside)
            k0 = int(np.argmin(np.linalg.norm(W - np.array([0.0, 0.5]), axis=1)))
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))])
            fwd = W[min(k0 + 1, len(W) - 1)] - W[max(k0 - 1, 0)]
            if fwd[1] < 0:
                cross = -cross                            # the edge runs towards the car there
            # the dashes on the road's side of the seen edge (right of a left edge), half a road off
            inner = (cross < 0) if other == "left" else (cross > 0)
            ok = inner & (dist > 0.3 * lane) & (dist < 0.75 * lane) & (np.abs(arc[j] - arc[k0]) < self.infer_reach)
            if ok.sum() < 3:
                continue
            half = float(np.median(dist[ok]))
            # one dashed line, the same distance from the edge all along (not the dashes of
            # another stretch of road that happen to lie near)
            ok &= np.abs(dist - half) < 0.2 * half
            if ok.sum() < 3:
                continue
            half = float(np.median(dist[ok]))
            P, F = D[ok], W[j[ok]]
            away = (P - F) / (np.linalg.norm(P - F, axis=1, keepdims=True) + 1e-9)
            guess = P + away * half
            guess = guess[np.argsort(j[ok], kind="stable")]       # in the seen edge's near-to-far order
            if len(guess) >= 3:
                guess = _smooth(guess, 1)
            # a guess fills in the road the car is on; it never says the car is off it - a left
            # edge guessed on the car's right is the edge of another stretch of road (18 Dec. 17:29:
            # out of the U-turn, the far outer line was mirrored over the next leg's dashes, the
            # guess fell on the near line, and the car turned "back to the road" over it)
            sgn = -1.0 if side == "left" else 1.0
            if sgn * _x_near(guess) < self.car_half:
                continue
            # a guess is a piece of road ahead: at least a camera height long, going away from the car
            # (19 Dec.: in a tight corner a short guess running back towards the car moved the road's
            # middle from side to side, frame after frame)
            if self.infer_min_len > 0:
                if np.linalg.norm(np.diff(guess, axis=0), axis=1).sum() < self.infer_min_len:
                    continue
                # ...and running the way the seen edge runs beside it (not back along it)
                jo = np.sort(j[ok])
                wd = W[min(jo[-1] + 1, len(W) - 1)] - W[max(jo[0] - 1, 0)]
                if np.dot(guess[-1] - guess[0], wd) <= 0:
                    continue
            setattr(self, side, guess)
            setattr(self, side + "_age", 0)
            setattr(self, side + "_inferred", True)

    def _check_pair(self, dashes, sides, curves):
        """Are the two walls one road (18 December 2026)? Not when they cross or run closer than
        half a road - a remembered wall moved wrong with the car - and not when no dash lies
        between them while dashes are seen beyond one of them: the gap between two edge lines
        of two stretches of road (a "fake lane", the empty strip between the U-turn's legs looks
        just like a road). A remembered wall is dropped then; two walls seen now are kept, but the
        pair is marked fake (self.fake)."""
        lane = self.width or self.default_width
        L, R = np.asarray(self.left, float), np.asarray(self.right, float)
        y0, y1 = max(L[:, 1].min(), R[:, 1].min()), min(L[:, 1].max(), R[:, 1].max())
        def drop_older():
            if self.left_age > self.right_age:
                self.left = None
            elif self.right_age > self.left_age:
                self.right = None
            elif _x_near(L) > -_x_near(R):
                self.left = None                 # both seen now: the one less on its own side
            else:
                self.right = None
        if y1 - y0 < 0.3:
            return
        ys = np.linspace(y0, y1, 8)
        def x_at(w, y):
            k = int(np.argmin(np.abs(w[:, 1] - y)))
            return w[k, 0] if abs(w[k, 1] - y) < 0.4 else np.nan
        xl = np.array([x_at(L, y) for y in ys])
        xr = np.array([x_at(R, y) for y in ys])
        ok = ~np.isnan(xl) & ~np.isnan(xr)
        if ok.sum() >= 2:
            gap = xr[ok] - xl[ok]
            if np.any(gap < 0.45 * lane):
                drop_older()
                return
        # nothing solid inside a road: a line seen between the two walls is the nearer edge
        # (18 Dec.: at a U-turn the far outer line was taken for the right edge, past the inner line)
        for c in curves or []:
            c = np.asarray(c, float)
            if len(c) < 3 or c is self.left or c is self.right:
                continue
            if len(L) and np.min(np.linalg.norm(c[:, None, :2] - L[None, :, :2], axis=2)) < 0.3:
                continue
            if len(R) and np.min(np.linalg.norm(c[:, None, :2] - R[None, :, :2], axis=2)) < 0.3:
                continue
            inb = 0
            for q in c[(c[:, 1] >= y0) & (c[:, 1] <= y1)]:
                a, b = x_at(L, q[1]), x_at(R, q[1])
                if not (np.isnan(a) or np.isnan(b)) and a + 0.3 < q[0] < b - 0.3:
                    inb += 1
            if inb >= 4:
                if _x_near(c) > 0:
                    self.right, self.right_age = c, 0
                else:
                    self.left, self.left_age = c, 0
                return
        if not dashes:
            return
        inside = outside = 0
        for b in dashes:
            if not (y0 <= b.cy <= y1):
                continue
            a, c = x_at(L, b.cy), x_at(R, b.cy)
            if np.isnan(a) or np.isnan(c):
                continue
            if a < b.cx < c:
                inside += 1
            elif b.cx < a and a - b.cx < 0.8 * lane or b.cx > c and b.cx - c < 0.8 * lane:
                outside += 1
        if inside == 0 and outside >= 2:
            self.fake = True
            drop_older()

    def center(self) -> np.ndarray | None:
        """The corridor's middle, near to far: each wall moved inward by half the width, averaged
        where both are known. Points of a moved wall that come closer than that to either wall
        (the inside of a turn tighter than half the road, a hook at a wall's end) are dropped."""
        half = (self.width or self.default_width) / 2
        walls = [(w, side) for w, side in ((self.left, True), (self.right, False)) if w is not None and len(w) >= 4]
        if not walls:
            return None
        mids = []
        for w, to_right in walls:
            ws = _smooth(_resample(w, 0.2), 3)
            if len(ws) < 3:
                continue
            m = _inward(ws, half, to_right)
            ok = np.ones(len(m), bool)
            for other, _ in walls:
                d = np.min(np.linalg.norm(m[:, None, :] - other[None, :, :], axis=2), axis=1)
                ok &= d >= 0.8 * half
            if ok.sum() >= 3:
                mids.append(m[ok])
        if not mids:
            return None
        if len(mids) == 1:
            pts = mids[0]
        else:
            a, b = sorted(mids, key=len, reverse=True)
            d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
            j = np.argmin(d, axis=1)
            close = d[np.arange(len(a)), j] < 0.8
            a = a.copy()
            a[close] = 0.5 * (a[close] + b[j[close]])
            used = np.zeros(len(b), bool)
            used[j[close]] = True
            dd_all = np.linalg.norm(b[:, None, :] - a[None, :, :], axis=2)
            dd = np.min(dd_all, axis=1)
            keep_b = (~used) & (dd > 0.4)
            if self.mid_extend_only:
                # the other wall's middle only where this one's says nothing - beyond its ends - never
                # interleaved with it where the two disagree (20 Dec., simulator against the truth: in a
                # bend the two guesses differ, both were kept and smoothed together, and the middle near
                # the car came out 0.3 camera heights to the inside)
                ja = np.argmin(dd_all, axis=1)
                keep_b &= (ja == 0) | (ja == len(a) - 1)
            pts = np.vstack([a, b[keep_b]])
        pts = pts[pts[:, 1] > -0.5]
        if len(pts) < 3:
            return None
        pts = _thin(pts, 0.15)
        if self.order_by_wall:
            # in the order of the walls themselves (near to far, the way the road goes): walking
            # from the nearest point can set off backwards along the road - at a right-hand corner
            # the middle ran off to the left, and the car followed it (18 Dec.)
            ref = max((w for w, _ in walls), key=lambda w: float(np.sum(np.linalg.norm(np.diff(w, axis=0), axis=1))))
            rs = _resample(ref, 0.1)
            s_ref = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(rs, axis=0), axis=1))])
            j = np.argmin(np.linalg.norm(pts[:, None, :] - rs[None, :, :], axis=2), axis=1)
            c = pts[np.argsort(s_ref[j], kind="stable")]
            # from the point nearest the car on, never back past it
            k0 = int(np.argmin(np.hypot(c[:, 0], c[:, 1])))
            c = c[k0:]
            steps = np.linalg.norm(np.diff(c, axis=0), axis=1)
            cut = np.nonzero(steps > 0.9)[0]
            if len(cut):
                c = c[:cut[0] + 1]
        else:
            c = _order(pts, int(np.argmin(np.hypot(pts[:, 0], pts[:, 1]))), max_step=0.7)
        if len(c) < 3:
            return None
        return _resample(_smooth(c, 2), 0.1)

    def flip_off_board(self, mid, is_floor, valid, bev, share: float):
        """21 Dec. 2026 (loop, cycle 8): a road lies on the board. When one edge line only is seen now and the middle it
        gives runs over the floor beyond the board (more than `share` of its points in view), that line is the
        road's other edge: it changes sides and the middle is taken again. The outer line of a turn, close ahead or
        just crossed, starts on the car's inner side and was taken for the inner edge, with the road's middle on
        the floor (simulator, real_pink_r+68 seeds 1 and 3, 2nd lap: the car followed it off the board). Kept as it was
        when the other side is no better. Returns the middle to use."""
        def off(m):
            if m is None:
                return None
            c, r = bev.to_px(m[:, 0], m[:, 1])
            c, r = np.round(c).astype(int), np.round(r).astype(int)
            ok = (c >= 0) & (r >= 0) & (r < valid.shape[0]) & (c < valid.shape[1])
            c, r = c[ok], r[ok]
            seen = valid[r, c] > 0
            return float(np.mean(is_floor[r[seen], c[seen]])) if seen.sum() >= 5 else None
        o0 = off(mid)
        if o0 is None or o0 <= share:
            return mid
        lf = self.left is not None and self.left_age == 0 and not self.left_inferred
        rf = self.right is not None and self.right_age == 0 and not self.right_inferred
        if lf == rf:
            return mid
        keep = (self.left, self.right, self.left_age, self.right_age, self._x_left, self._x_right, self.left_inferred, self.right_inferred)
        if rf:
            self.left, self.right, self.left_age, self.right_age = self.right, None, 0, self.keep_frames + 1
            self._x_left, self._x_right, self.left_inferred = _x_near(self.left), None, False
        else:
            self.left, self.right, self.left_age, self.right_age = None, self.left, self.keep_frames + 1, 0
            self._x_left, self._x_right, self.right_inferred = None, _x_near(self.right), False
        m2 = self.center()
        o2 = off(m2)
        if m2 is None or (o2 is not None and o2 >= o0):
            (self.left, self.right, self.left_age, self.right_age, self._x_left, self._x_right, self.left_inferred, self.right_inferred) = keep
            return mid
        return m2

    def walls(self) -> list:
        return [w for w in (self.left, self.right) if w is not None and len(w) >= 2]


def marker_dashes(marker: np.ndarray, bev, bev_bgr: np.ndarray | None = None, max_y: float = 9.0,
                  dash_min: float = 0.45, dash_max: float = 2.1, max_thick: float = 0.45,
                  neck: float = 0.55, light: float = 14.0, period_dash: tuple = (0.7, 1.9),
                  max_gap: float = 0.7, solid_gap: float = 0.7) -> tuple[list, list]:
    """The dashes of the middle line, one point each, from a known board's marker pixels
    (18 December 2026). A dash is a short thin stroke of marker. Where the camera's motion blur
    smears dashes together the stroke is longer - but it narrows, or turns lighter, in every gap
    between two dashes (on the real boards 1 cm in every 5): it is cut there, and when the pieces
    are all about a dash long with short gaps between them, each is a dash. A long stroke with no
    such regular gaps is a solid line; a short piece that a solid line goes on from (the line
    broken by glare, or cut by the picture's edge) is not a dash either.
    Returns (dashes as Blobs, smeared dashed strokes as ordered curves)."""
    from .markings import Blob
    ppu = bev.px_per_unit
    m = marker.astype(np.uint8).copy()
    _, r_far = bev.to_px(0.0, max_y)
    m[: max(int(r_far), 0)] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    dist = cv2.dilate(dist, np.ones((3, 3), np.uint8))           # the stroke's half width near a point
    L = None
    if bev_bgr is not None and light > 0:
        L = cv2.erode(cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2LAB)[:, :, 0], np.ones((3, 3), np.uint8))
    cands, smeared = [], []
    solid = np.zeros(n, bool)

    def blob(piece, thick, comp):
        seg = np.linalg.norm(np.diff(piece, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        length = float(s[-1])
        k = min(max(int(np.searchsorted(s, length / 2)), 0), len(piece) - 1)
        d = piece[-1] - piece[0]
        b = Blob(cx=float(piece[k, 0]), cy=float(piece[k, 1]), area=length * thick, length=length,
                 thickness=thick, angle=float(np.arctan2(d[0], d[1])), label=comp, kind="dash")
        return b, piece[0], piece[-1]

    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 15:
            continue
        x0, y0, w, h = stats[i, :4]
        if max(w, h) < dash_min * ppu * 0.5:
            continue
        ys, xs = np.nonzero(labels[y0:y0 + h, x0:x0 + w] == i)
        ys, xs = ys + y0, xs + x0
        thick = max(2.0 * float(np.percentile(dist[ys, xs], 90)), 1.0) / ppu
        X, Y = bev.to_floor(xs + 0.5, ys + 0.5)
        cell = float(np.clip(thick, 0.12, 0.3))
        pts = _thin(np.column_stack([X, Y]), cell)
        if len(pts) < 2:
            continue
        curve = _order(pts, int(np.argmin(pts[:, 1])), max_step=2.5 * cell)
        if len(curve) < 0.7 * len(pts):
            # the near end was in the middle of the stroke: walk from its far end instead
            far = int(np.argmax(np.linalg.norm(pts - curve[-1], axis=1)))
            curve = _order(pts, far, max_step=2.5 * cell)
        curve = _smooth(curve, 1)
        length = float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()) + cell
        if thick > max_thick:
            continue
        if length < dash_min:
            continue
        if length <= dash_max:
            cands.append(blob(curve, thick, i))
            continue
        solid[i] = True
        # a long stroke: a solid line, or dashes smeared together - look for the gaps
        c = _resample(curve, 0.05)
        if len(c) < 10:
            continue
        cx, cy = bev.to_px(c[:, 0], c[:, 1])
        cx = np.clip(np.round(cx).astype(int), 0, m.shape[1] - 1)
        cy = np.clip(np.round(cy).astype(int), 0, m.shape[0] - 1)
        wid = dist[cy, cx]
        gap = wid < neck * np.median(wid)
        if L is not None:
            lv = L[cy, cx].astype(float)
            gap |= lv > np.median(lv) + light
        if not gap.any():
            continue                                    # no gap anywhere: a solid line
        runs, start = [], 0
        for j in range(1, len(gap) + 1):
            if j == len(gap) or gap[j] != gap[start]:
                runs.append((bool(gap[start]), start, j))
                start = j
        pieces = [c[a:b] for g, a, b in runs if not g and b - a >= 2]
        gaps = [0.05 * (b - a) for g, a, b in runs[1:-1] if g]
        lens = np.array([0.05 * (len(p) - 1) for p in pieces])
        inner = lens[1:-1] if len(lens) > 2 else lens
        # dashes smeared together: three or more pieces, the inner ones all about a dash long,
        # every gap short - the regular pattern of the dashed line, not a solid line's light patch
        if len(pieces) >= 3 and len(gaps) and max(gaps) <= max_gap \
                and np.all((inner >= period_dash[0]) & (inner <= period_dash[1])) \
                and lens.max() <= period_dash[1]:
            solid[i] = False
            cands.extend(blob(p, thick, i) for p in pieces if 0.05 * (len(p) - 1) >= dash_min)
            smeared.append(c)
    # the middle line is half a road from either edge line: a "dash" right beside a solid line is
    # a piece of that line (broken by blur or glare), or a mark on the board - not a dash
    far_from = None
    if solid.any():
        sm = solid[labels].astype(np.uint8)
        far_from = cv2.distanceTransform(1 - sm, cv2.DIST_L2, 3) / ppu
    # a dash-long piece that a solid line goes on from, end to end, is part of that line
    out = []
    for b, e0, e1 in cands:
        if far_from is not None:
            c, r = bev.to_px(b.cx, b.cy)
            r = min(max(int(round(float(r))), 0), m.shape[0] - 1)
            c = min(max(int(round(float(c))), 0), m.shape[1] - 1)
            if far_from[r, c] < solid_gap:
                continue
        d = e1 - e0
        d = d / (np.linalg.norm(d) + 1e-9)
        part = False
        for end, way in ((e0, -d), (e1, d)):
            for t in (0.15, 0.3, 0.45):
                q = end + way * t
                c, r = bev.to_px(q[0], q[1])
                c, r = int(round(float(c))), int(round(float(r)))
                if 0 <= r < m.shape[0] and 0 <= c < m.shape[1] and labels[r, c] > 0 and solid[labels[r, c]] \
                        and labels[r, c] != b.label:
                    part = True
        if not part:
            out.append(b)
    return out, smeared
