"""The outer edge line as a second reference in tight turns (decision D47).

In a tight turn the dashed center line leaves the side of the picture (the camera sees about
47 degrees to each side), but the edge line on the OUTSIDE of the turn stays close and in view
through the whole turn. While the dashes are out of view, the center line is taken from that
edge, half a lane inward:

- the turn's direction is known from the line seen just before (it bent right, or it heads far to
  the right: the outer edge is the left one);
- the outer edge is the edge line on the car's outer side, the nearest one; the center line is
  built from it: its points in order along it, smoothed, moved half a lane toward the inside.
  (It replaces the remembered line, which drifts without dashes: the odometry has no reference.)

Used only then: in a known turn, only the edge on its outside, only while no dashes are seen.
On the overlay the yellow line stays on the dashes; a line from the edge is drawn in cyan.
"""
from __future__ import annotations

import numpy as np

from .centerline import smooth_curve


def _ordered(points: np.ndarray, cell: float = 0.2, step: float = 0.7) -> np.ndarray | None:
    """Edge points in order along the edge, from the end nearest the car: thinned to one point
    per small square, then walked from the nearest point to the next nearest ahead (an edge line
    in a turn is curved, so no single direction sorts it)."""
    if len(points) < 15:
        return None
    keys = np.round(points / cell).astype(int)
    _, first = np.unique(keys, axis=0, return_index=True)
    pts = points[np.sort(first)]
    if len(pts) < 4:
        return None
    used = np.zeros(len(pts), bool)
    i = int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))
    path, used[i] = [pts[i]], True
    heading = None
    while True:
        d = np.hypot(*(pts - path[-1]).T)
        d[used] = np.inf
        if heading is not None:                     # keep going the same way along the edge
            ahead = (pts - path[-1]) @ heading
            d[ahead < 0] = np.inf
        j = int(np.argmin(d))
        if not np.isfinite(d[j]) or d[j] > step:
            break
        used[j] = True
        if len(path) >= 2:
            v = pts[j] - path[-2]
            heading = v / max(np.hypot(*v), 1e-9)
        path.append(pts[j])
    path = np.array(path)
    # one point per 0.25 camera heights along the edge
    keep = [path[0]]
    for q in path[1:]:
        if np.hypot(*(q - keep[-1])) >= 0.25:
            keep.append(q)
    path = np.array(keep)
    if len(path) < 4 or np.linalg.norm(np.diff(path, axis=0), axis=1).sum() < 1.5:
        return None
    return path


def _right_normals(line: np.ndarray) -> np.ndarray:
    d = np.gradient(line, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.column_stack([d[:, 1], -d[:, 0]])


def signed_offsets(line: np.ndarray, points: np.ndarray) -> np.ndarray:
    """For each point: its distance from the line, + to the right of the line's direction."""
    d = np.linalg.norm(points[:, None, :] - line[None, :, :], axis=2)
    j = np.argmin(d, axis=1)
    n = _right_normals(line)[j]
    return np.einsum("ij,ij->i", points - line[j], n)


def center_from_outer_edge(edges: list[np.ndarray], turn: int, half_lane: float,
                           remembered: np.ndarray | None = None):
    """The center line from the outer edge of a turn (turn: +1 right, -1 left).

    The outer edge of a turn is the edge line on the car's outer side (left in a right turn):
    of the edge lines on that side near the car, the nearest one. Its points are put in order
    along it, smoothed, and moved half a lane toward the inside of the turn.
    (`remembered` is not used to pick the edge: without dashes the remembered line drifts, and
    measured against it, the inner edge can look like the outer one.)
    Returns (line, "edge") or (None, None)."""
    if turn == 0 or not edges:
        return None, None
    outer = -turn                                    # right turn: the outer edge is on the left (-)
    best = None
    for pts in edges:
        if len(pts) < 15:
            continue
        near = pts[pts[:, 1] < 5.0]
        if len(near) < 8:
            continue
        x_near = float(np.median(near[:, 0]))
        if np.sign(x_near) != outer or abs(x_near) > 3.0 * half_lane:
            continue
        ordered = _ordered(pts)
        if ordered is None:
            continue
        if best is None or abs(x_near) < best[1]:
            best = (ordered, abs(x_near))
    if best is None:
        return None, None
    edge = smooth_curve(best[0])
    normals = _right_normals(edge)
    center = edge + normals * (-outer * half_lane)   # half a lane toward the inside of the turn
    # the inside must really be toward the car's side of the edge (the edge's direction could be
    # either way): the center's start must be nearer the car than the edge's
    if np.hypot(*center[0]) > np.hypot(*edge[0]) + 0.5 * half_lane:
        center = edge - normals * (-outer * half_lane)
    if np.hypot(*center[0]) > 5.0:                   # it must start near the car
        return None, None
    return center, "edge"


def turn_of(line: np.ndarray | None, max_radius: float = 8.0, min_turn_deg: float = 10.0) -> int:
    """+1 / -1 if the line bends right / left, on average tighter than max_radius (camera
    heights) and by at least min_turn_deg, else 0. (In a tight turn only a short, bending piece
    of the line is in view, so the bend, not the total turn, tells.)"""
    if line is None or len(line) < 3:
        return 0
    d = np.diff(line, axis=0)
    length = float(np.linalg.norm(d, axis=1).sum())
    ang = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))     # heading from forward, + = right
    total = float(ang[-1] - ang[0])
    # in the middle of a turn the piece in view is short and nearly straight, but it heads far
    # to the side: that is the turn too
    if abs(np.degrees(np.mean(ang))) > 35.0:
        return 1 if np.mean(ang) > 0 else -1
    if abs(np.degrees(total)) < min_turn_deg or abs(total) / max(length, 1e-6) < 1.0 / max_radius:
        return 0
    return 1 if total > 0 else -1


def edge_ahead(edges: list[np.ndarray], half_width: float = 0.6, far: float = 6.0,
               turn: int = 0, agree: bool = False) -> tuple[float | None, int]:
    """The nearest edge line straight ahead of the car, and the way to turn to stay off it (D47).

    Straight ahead = within `half_width` of the car's line of travel, up to `far`. The way to
    turn is the way the edge line runs there: turning to run along it is the shortest way not to
    cross it, whichever edge it is (the outer edge of a turn runs the way the road turns, and so
    does an inner edge that the car points at). An edge across the car's way (it runs sideways)
    gives no way by itself: then the turn the car is in decides, and with none, no answer.
    With `agree`, only an edge whose way is the way of the turn the car is in counts.
    Returns (distance, +1 right / -1 left) or (None, 0)."""
    best = (None, 0)
    for pts in edges:
        if len(pts) < 15:
            continue
        ahead = pts[(np.abs(pts[:, 0]) < half_width) & (pts[:, 1] > 0.3) & (pts[:, 1] < far)]
        if len(ahead) < 3:
            continue
        dist = float(np.min(ahead[:, 1]))
        if best[0] is not None and dist >= best[0]:
            continue
        hit = ahead[np.argmin(ahead[:, 1])]
        near = pts[np.hypot(*(pts - hit).T) < 1.5]
        if len(near) < 5:
            continue
        c = near - near.mean(axis=0)
        d = np.linalg.svd(c, full_matrices=False)[2][0]   # the edge's direction there
        if d[1] < 0:
            d = -d
        if d[1] < 0.2:                                    # across the way: the turn decides
            way = turn
        else:
            way = 1 if d[0] > 0 else -1
        if agree and way != turn:                         # only to turn harder the way the road turns
            continue
        if way != 0:
            best = (dist, way)
    return best
