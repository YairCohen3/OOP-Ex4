"""Steps 5-6 of perception: build the center curve from dashes, with edge lines as backup."""
from __future__ import annotations

import numpy as np

from .markings import Blob


def _rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _angle_between(a, b):
    return float(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))


def chain_dashes(dashes: list[Blob], prior: np.ndarray | None = None,
                 max_turn_deg: float = 30.0, max_start_dist: float = 4.0,
                 period_hint: float | None = None, tries: int = 4) -> list[Blob]:
    """Link dashes into one chain, from a dash near the car forward.

    Several start dashes are tried and the longest chain wins: noise and other
    markings rarely line up as well as the real dashes do.
    prior: the previous frame's center curve (N x 2), used to prefer the right start.
    """
    if not dashes:
        return []
    pts = np.array([[d.cx, d.cy] for d in dashes])
    near = np.hypot(pts[:, 0], pts[:, 1]) <= max_start_dist
    if prior is not None and len(prior) >= 2:
        dist_to_prior = np.min(np.linalg.norm(pts[:, None, :] - prior[None, :, :], axis=2), axis=1)
        cost = dist_to_prior * 2.0 + pts[:, 1] * 0.15
    else:
        cost = pts[:, 1] + 1.5 * np.abs(pts[:, 0])
    cost[~near] = np.inf
    order = [i for i in np.argsort(cost) if np.isfinite(cost[i])][:tries]

    best_chain, best_score = [], -np.inf
    for k, start in enumerate(order):
        chain = _grow(pts, dashes, start, prior, period_hint, np.radians(max_turn_deg))
        score = len(chain) - 0.3 * k  # prefer the preferred start when equally long
        if score > best_score:
            best_chain, best_score = chain, score
    return [dashes[i] for i in best_chain]


def _grow(pts, dashes, start, prior, period, max_turn):
    chain = [start]
    used = {start}
    first = dashes[start]
    heading = np.array([np.sin(first.angle), np.cos(first.angle)])
    if prior is not None and len(prior) >= 2:
        h = prior[min(3, len(prior) - 1)] - prior[0]
        heading = h / (np.linalg.norm(h) + 1e-9)
    turn = 0.0
    while True:
        cur = pts[chain[-1]]
        pred = _rot(heading, turn)  # keep bending the way the chain bends
        best, best_cost = None, np.inf
        lo, hi = (0.4 * period, 2.6 * period) if period else (0.15, 3.0)
        for j in range(len(pts)):
            if j in used:
                continue
            step = pts[j] - cur
            dist = np.linalg.norm(step)
            if not lo <= dist <= hi:
                continue
            # dashes and gaps are of similar length on any track: the next dash
            # cannot be many dash-lengths away (scale-free, decision D19)
            dash_len = max(dashes[j].length, dashes[chain[-1]].length)
            if dist > 4.0 * dash_len:
                continue
            dev = abs(_angle_between(pred, step))
            if dev > max_turn:
                continue
            c = dev / max_turn + (abs(dist - period) / period if period else dist * 0.2)
            c += 0.5 * abs(np.log(max(dashes[j].area, 1e-6) / max(dashes[chain[-1]].area, 1e-6)))
            if c < best_cost:
                best, best_cost = j, c
        if best is None:
            return chain
        step = pts[best] - cur
        new_heading = step / np.linalg.norm(step)
        if len(chain) >= 2:
            turn = float(np.clip(_angle_between(heading, new_heading), -max_turn / 2, max_turn / 2))
        heading = new_heading
        d = float(np.linalg.norm(step))
        period = d if period is None else 0.7 * period + 0.3 * d
        chain.append(best)
        used.add(best)


def validate_chain(chain: list[Blob], size_ratio: float = 3.0, gap_ratio: float = 2.0) -> list[Blob]:
    """Keep the chain only while it looks like real dashes: similar sizes, regular spacing.

    Cut at the first dash that breaks the pattern (checked from near to far).
    Pieces of a broken edge line, shadows and other markings rarely keep the pattern.
    """
    if len(chain) < 3:
        return chain
    areas = np.array([d.area for d in chain])
    pts = np.array([[d.cx, d.cy] for d in chain])
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    ref_area = float(np.median(areas[: max(3, len(areas) // 2)]))
    ref_step = float(np.median(steps[: max(2, len(steps) // 2)]))
    keep = 1
    for i in range(1, len(chain)):
        a = areas[i] / ref_area
        g = steps[i - 1] / ref_step
        if not (1 / size_ratio <= a <= size_ratio and 1 / gap_ratio <= g <= gap_ratio):
            break
        keep = i + 1
    return chain[:keep]


def smooth_curve(points: np.ndarray, spacing: float = 0.1) -> np.ndarray:
    """Smooth curve through ordered points, resampled evenly. Works for any shape (hairpins too).

    A gentle fit (at most a parabola in each coordinate, along the curve) with one
    pass that drops points far from it, so one bad dash cannot bend the whole line.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return points
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total < 1e-6:
        return points[:1]
    deg = 1 if len(points) < 4 else 2
    cx = np.polyfit(s, points[:, 0], deg)
    cy = np.polyfit(s, points[:, 1], deg)
    if len(points) >= 5:
        resid = np.hypot(np.polyval(cx, s) - points[:, 0], np.polyval(cy, s) - points[:, 1])
        ok = resid <= max(0.15, 2.5 * np.median(resid))
        if ok.sum() >= 4 and not ok.all():
            cx = np.polyfit(s[ok], points[ok, 0], deg)
            cy = np.polyfit(s[ok], points[ok, 1], deg)
    ss = np.arange(0.0, total + 1e-9, spacing)
    return np.column_stack([np.polyval(cx, ss), np.polyval(cy, ss)])


def edge_points(blob: Blob, labels: np.ndarray, bev) -> np.ndarray:
    rows, cols = np.nonzero(labels == blob.label)  # only used for edge lines (few per frame)
    step = max(1, len(rows) // 300)
    X, Y = bev.to_floor(cols[::step], rows[::step])
    return np.column_stack([X, Y])


def center_from_edges(edges: list[np.ndarray], road_width: float | None) -> tuple[np.ndarray | None, float | None]:
    """Backup center curve from edge lines.

    Two edges: the middle between them. One edge: shifted by half the road width.
    Returns (curve, measured road width or None).
    """
    if not edges:
        return None, None
    fits = []
    for pts in edges:
        if len(pts) < 5 or np.ptp(pts[:, 1]) < 0.5:
            continue
        coef = np.polyfit(pts[:, 1], pts[:, 0], 2 if np.ptp(pts[:, 1]) > 2 else 1)
        fits.append((coef, pts[:, 1].min(), pts[:, 1].max(), float(np.polyval(coef, pts[:, 1].min()))))
    if not fits:
        return None, None
    fits.sort(key=lambda f: f[3])  # left to right at their nearest point
    if len(fits) >= 2:
        left, right = fits[0], fits[-1]
        y0, y1 = max(left[1], right[1]), min(left[2], right[2])
        if y1 - y0 > 0.5:
            ys = np.arange(y0, y1, 0.1)
            xl, xr = np.polyval(left[0], ys), np.polyval(right[0], ys)
            width = float(np.median(xr - xl))
            if width > 0.5:
                return np.column_stack([(xl + xr) / 2, ys]), width
    if road_width is None:
        return None, None
    coef, y0, y1, x_near = min(fits, key=lambda f: abs(f[3]))
    ys = np.arange(y0, y1, 0.1)
    xs = np.polyval(coef, ys)
    shift = road_width / 2 if x_near < 0 else -road_width / 2
    return np.column_stack([xs + shift, ys]), None


def road_width_from(curve: np.ndarray, edges: list[np.ndarray]) -> float | None:
    """Road width: distance from the center curve to the nearest edge line on each side.

    Only the nearest edge on each side counts: other parts of the track that
    happen to be in view are farther away.
    """
    if curve is None or len(curve) < 2 or not edges:
        return None
    sub = curve[::3] if len(curve) > 6 else curve
    tangents = np.gradient(sub, axis=0)
    best = {"left": None, "right": None}
    for pts in edges:
        d_all = np.linalg.norm(pts[:, None, :] - sub[None, :, :], axis=2)
        idx = np.argmin(d_all, axis=1)
        d = d_all[np.arange(len(pts)), idx]
        rel = pts - sub[idx]
        cross = tangents[idx, 0] * rel[:, 1] - tangents[idx, 1] * rel[:, 0]
        side = "left" if np.median(cross) > 0 else "right"
        dist = float(np.median(d))
        if dist > 0.25 and (best[side] is None or dist < best[side]):
            best[side] = dist
    if best["left"] is not None and best["right"] is not None:
        return best["left"] + best["right"]
    one = best["left"] if best["left"] is not None else best["right"]
    return 2 * one if one is not None else None
