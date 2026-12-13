"""The center line beyond the last dash, from the edge lines (D64).

The camera sits 3 cm above the board, so dashes farther than about 5 camera heights are a few
pixels each and the dash chain often ends just where a turn begins: on test day the car saw the
turn half a second too late, and with the turn tighter than the car's own tightest turn that was
too late to swing wide. The edge lines are long, thick and unbroken, and stay visible farther.

So, when an edge line runs beside the dash chain at about half a road width, it is followed past
the chain's end and moved sideways by half a road width: that is the center line ahead, early
enough to slow down and to swing out before the turn.
"""
from __future__ import annotations

import numpy as np


def _thin(points: np.ndarray, cell: float) -> np.ndarray:
    """One point per grid cell (the mean of the cell): a thick painted line becomes a thin one."""
    keys = np.floor(points / cell).astype(np.int64)
    _, inv = np.unique(keys[:, 0] * 100003 + keys[:, 1], return_inverse=True)
    out = np.zeros((inv.max() + 1, 2))
    np.add.at(out, inv, points)
    return out / np.bincount(inv)[:, None]


def _order(points: np.ndarray, start: int, max_step: float) -> np.ndarray:
    """Walk from point `start` to the nearest unused point, again and again, until the next
    point is farther than max_step (a gap: the rest belongs to something else)."""
    left = np.ones(len(points), bool)
    path = [start]
    left[start] = False
    cur = points[start]
    while left.any():
        idx = np.flatnonzero(left)
        d = np.linalg.norm(points[idx] - cur, axis=1)
        j = int(np.argmin(d))
        if d[j] > max_step:
            break
        cur = points[idx[j]]
        left[idx[j]] = False
        path.append(idx[j])
    return points[path]


def _smooth(curve: np.ndarray, k: int = 2) -> np.ndarray:
    if len(curve) < 2 * k + 1:
        return curve
    pad = np.vstack([np.repeat(curve[:1], k, 0), curve, np.repeat(curve[-1:], k, 0)])
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    return np.column_stack([np.convolve(pad[:, 0], ker, "valid"), np.convolve(pad[:, 1], ker, "valid")])


def _resample(curve: np.ndarray, spacing: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < spacing:
        return curve
    t = np.arange(0.0, s[-1] + 1e-9, spacing)
    return np.column_stack([np.interp(t, s, curve[:, 0]), np.interp(t, s, curve[:, 1])])


def extend_with_edges(center: np.ndarray, edges: list, road_width: float, max_add: float = 6.0,
                      max_y: float = 11.0, cell: float = 0.15):
    """The center line (near to far, at least 2 points) made longer with an edge line that runs
    beside it. Returns (curve, added length); the curve is returned unchanged when no edge line
    fits (none beside the chain at about half a road width, or none going on past its end)."""
    if center is None or len(center) < 2 or not edges or not road_width:
        return center, 0.0
    half = road_width / 2
    line = _resample(np.asarray(center, float), 0.2)
    if len(line) < 3:
        return center, 0.0
    end = line[-1]
    end_dir = line[-1] - line[-3]
    end_dir = end_dir / (np.linalg.norm(end_dir) + 1e-9)
    tang = np.gradient(line, axis=0)
    best, best_len = None, 0.0
    for pts in edges:
        if pts is None or len(pts) < 8:
            continue
        pts = pts[pts[:, 1] <= max_y]
        if len(pts) < 8:
            continue
        thin = _thin(pts, cell)
        if len(thin) < 6:
            continue
        # beside the chain: distance and side, from points alongside it (not past its end)
        d_all = np.linalg.norm(thin[:, None, :] - line[None, :, :], axis=2)
        idx = np.argmin(d_all, axis=1)
        dist = d_all[np.arange(len(thin)), idx]
        along = (idx > 0) & (idx < len(line) - 1)
        if along.sum() < 4:
            continue
        rel = thin - line[idx]
        cross = tang[idx, 0] * rel[:, 1] - tang[idx, 1] * rel[:, 0]   # > 0: left of the line
        side_l = np.median(cross[along]) > 0
        gap = float(np.median(dist[along]))
        if not (0.6 * half <= gap <= 1.4 * half):
            continue
        # the edge as a thin ordered line, from its nearest point beside the chain (toward the car)
        beside = np.flatnonzero(along & ((cross > 0) == side_l) & (dist >= 0.6 * half) & (dist <= 1.4 * half))
        if len(beside) == 0:
            continue
        start = int(beside[np.argmin(thin[beside, 1])])
        curve = _order(thin, start, max_step=4 * cell)
        if len(curve) < 6:
            continue
        curve = _smooth(curve, 2)
        t = np.gradient(curve, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        right = np.column_stack([t[:, 1], -t[:, 0]])
        # toward the center line: an edge on the left moves right, and the other way round
        shifted = curve + (right if side_l else -right) * gap
        # from the point nearest the chain's end, onward
        k0 = int(np.argmin(np.linalg.norm(shifted - end, axis=1)))
        if np.linalg.norm(shifted[k0] - end) > 0.5 * half:
            continue
        ahead = shifted[k0:]
        if len(ahead) < 3 or float(np.dot(ahead[min(2, len(ahead) - 1)] - ahead[0], end_dir)) <= 0:
            continue
        seg = np.linalg.norm(np.diff(ahead, axis=0), axis=1)
        s = np.cumsum(seg)
        keep = np.concatenate([[True], s <= max_add])
        ahead = ahead[keep]
        length = float(min(s[-1], max_add))
        if length > best_len:
            best, best_len = ahead, length
    if best is None or best_len < 0.5:
        return center, 0.0
    # join without a step: the added part starts where the chain ends
    best = best - (best[0] - end) * np.linspace(1.0, 0.0, len(best))[:, None]
    out = np.vstack([np.asarray(center, float), best[1:]])
    return _resample(out, 0.1), best_len
