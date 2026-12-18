"""Lane planner (decision D38): where in the lane to drive.

The car cannot always follow the dashed center line: some turns on the real boards are
tighter than its tightest turn (D36). So the path may use the lane, minus the car's half
width and a safety margin, where the line bends more than the car can:

1. Lay points along the center line ahead, each free to slide sideways within the allowed band.
2. Choose all the sideways shifts together (least squares with bounds): stay in the middle,
   unless that would ask the car for a sharper turn than it can make.
3. So it is the center line wherever the car can follow it, and the wide line through turns
   that are too tight (in from the outside, touch the inside, out to the outside) - the same
   rule in both driving directions, so the algorithm is symmetric.

The path starts at the car, heading where the car heads now. At the far end of what is visible
it must head along the line again and is gently pulled toward the middle: what comes after is
unknown, and without this a turn that runs out of view would look like a gentle one.
Distances are in camera heights.
"""
from __future__ import annotations

import numpy as np


def _resample(curve: np.ndarray, spacing: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < spacing:
        return curve
    t = np.arange(0.0, s[-1] + 1e-9, spacing)
    return np.column_stack([np.interp(t, s, curve[:, 0]), np.interp(t, s, curve[:, 1])])


def plan_path(center: np.ndarray, half_band: float, k_left: float = 0.25, k_right: float = 0.25,
              spacing: float = 0.5, center_weight: float = 0.5, bend_weight: float = 0.5,
              end_pull: float = 0.3, end_heading: float = 3.0, horizon: float = 8.0) -> np.ndarray:
    """A path through the lane: in the middle, unless the line bends more than the car can.

    center:    the center line ahead (N x 2, X right, Y forward), from near to far.
    half_band: how far the path may move sideways from the center line, each way.
    k_left, k_right: the sharpest curvature (1 / radius) the car should be asked for, each way.
    Returns the path (M x 2), starting at the car (0, 0).

    Each path point is the center point moved sideways by o_i, with |o_i| <= half_band.
    All o_i are chosen together (bounded nonlinear least squares) to minimise:
    - curvature beyond what the car can do (heavily: this is what makes it leave the middle);
    - distance from the middle (the safest place: steering errors go either way);
    - a little curvature in general (smooth paths; slightly wide through turns).
    True curvature (change of direction per distance), so a wider line really counts as gentler.
    """
    from scipy.optimize import least_squares

    c = _resample(np.asarray(center, float), spacing)
    # plan only `horizon` ahead along the line: farther is re-planned in the next frames anyway
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    c = c[along <= horizon]
    if len(c) < 4 or half_band <= 0.02:
        return np.vstack([[0.0, 0.0], c])
    d = np.gradient(c, axis=0)
    t = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    n = np.column_stack([t[:, 1], -t[:, 0]])          # to the right of travel
    # the car, and a point behind it: the path starts in the direction the car heads
    car = np.array([[0.0, -spacing], [0.0, 0.0]])
    end_dir = np.arctan2(*(c[-1] - c[-2]))

    def residuals(o):
        p = np.vstack([car, c + n * o[:, None]])
        seg = np.diff(p, axis=0)
        length = np.linalg.norm(seg, axis=1) + 1e-9
        heading = np.unwrap(np.arctan2(seg[:, 0], seg[:, 1]))
        turn = np.diff(heading)
        ds = 0.5 * (length[1:] + length[:-1])
        k = turn / ds                                  # curvature at each point (+ = right)
        limit = np.where(k >= 0, k_right, k_left)
        too_sharp = np.maximum(np.abs(k) - limit, 0.0) * np.sqrt(ds) * 10.0
        bend = bend_weight * k * np.sqrt(ds)
        # at the far end: head along the line, and a gentle pull toward the middle
        end_err = (heading[-1] - end_dir + np.pi) % (2 * np.pi) - np.pi
        return np.concatenate([too_sharp, bend, center_weight * o * np.sqrt(spacing),
                               [end_heading * end_err, end_pull * o[-1]]])

    N = len(c)
    rows = np.arange(N)

    def jacobian(o):
        """Derivatives by central differences, in 3 pairs of evaluations: each bend depends only on
        a point and its two neighbours, so points 3 apart can be nudged at the same time.
        (Central, not one-sided: the result is then exactly the same for left and right turns.)"""
        J = np.zeros((3 * N + 2, N))
        h = 1e-4
        for g in range(3):
            cols = rows[rows % 3 == g]
            step = np.zeros(N)
            step[cols] = h
            dr = (residuals(o + step) - residuals(o - step)) / (2 * h)
            # bend j sits at path point j+1 = line point j-1 (two car points first), and depends
            # on line points j-2, j-1, j: exactly one of them is in this group
            for j in range(N):
                for col in (j - 2, j - 1, j):
                    if 0 <= col < N and col % 3 == g:
                        J[j, col] = dr[j]              # too sharp
                        J[N + j, col] = dr[N + j]      # bend
            for col in cols:
                J[2 * N + col, col] = dr[2 * N + col]  # distance from the middle
            # the end rows depend on the last two points (N-2 and N-1: different groups)
            e = 3 * N
            for row, col in ((e, N - 2), (e, N - 1), (e + 1, N - 1)):
                if col % 3 == g:
                    J[row, col] = dr[row]
        return J

    o0 = np.zeros(N)
    res = least_squares(residuals, o0, jac=jacobian, bounds=(-half_band, half_band), method="trf",
                        xtol=1e-4, ftol=1e-5, max_nfev=60)
    return np.vstack([car[1:], c + n * res.x[:, None]])


def curvature(path: np.ndarray, window: int = 2) -> np.ndarray:
    """Signed curvature along a path (1 / radius; + = turning right), per point."""
    if len(path) < 2 * window + 1:
        return np.zeros(len(path))
    seg = np.diff(path, axis=0)
    heading = np.unwrap(np.arctan2(seg[:, 0], seg[:, 1]))
    length = np.linalg.norm(seg, axis=1)
    k = np.zeros(len(path))
    for i in range(window, len(seg) - window):
        dh = heading[i + window] - heading[i - window]
        ds = length[i - window:i + window + 1].sum()
        k[i + 1] = dh / max(ds, 1e-6)
    return k


def _bspline2(s: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Quadratic B-spline basis (uniform knots) at positions s: len(s) x (len(knots) + 1).
    Each column is >= 0 and the columns add up to 1, so weights within +-b keep the curve within +-b."""
    h = knots[1] - knots[0]
    u = (s - knots[0]) / h                     # in knot spans
    n = len(knots) + 1
    B = np.zeros((len(s), n))
    for j in range(n):
        t = u - (j - 1.5)                      # basis j is centered at knot j - 0.5 (spans 3 knots)
        a = np.abs(t)
        B[:, j] = np.where(a < 0.5, 0.75 - a * a, np.where(a < 1.5, 0.5 * (1.5 - a) ** 2, 0.0))
    return B / B.sum(axis=1, keepdims=True)


def plan_wide(center: np.ndarray, half_band: float, k_left: float, k_right: float,
              spacing: float = 0.25, knot: float = 1.25, center_weight: float = 0.15,
              bend_weight: float = 0.3, end_heading: float = 2.0, horizon: float = 10.0,
              inside: float | None = None) -> np.ndarray:
    """The widest-turn path through the lane (D64): the center line, moved sideways where it bends
    more than the car can turn - out wide before the turn, close in at its middle, out wide after.

    Like plan_path, but the sideways shifts are a smooth curve (a quadratic spline with a knot
    every `knot` camera heights), not one free shift per point: moving single points only makes
    kinks, so that search stayed on the center line through turns tighter than the car's
    tightest turn (found on test day). half_band: how far to each side the path may go;
    `inside` (if given) is the limit toward the inside of the turns (default: the same).
    Returns the path (M x 2) from the car (0, 0)."""
    from scipy.optimize import least_squares

    c = _resample(np.asarray(center, float), spacing)
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    keep = along <= horizon
    c, along = c[keep], along[keep]
    if len(c) < 6 or half_band <= 0.02:
        return np.vstack([[0.0, 0.0], c])
    d = np.gradient(c, axis=0)
    t = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    n = np.column_stack([t[:, 1], -t[:, 0]])          # to the right of travel
    L = along[-1]
    knots = np.arange(0.0, L + knot, knot)
    B = _bspline2(along, knots)
    car = np.array([[0.0, -0.5], [0.0, 0.0]])
    gap0 = float(np.hypot(*c[0]))
    end_dir = np.arctan2(*(c[-1] - c[-3]))

    def path_of(w):
        return np.vstack([car, c + n * (B @ w)[:, None]])

    def residuals(w):
        p = path_of(w)
        seg = np.diff(p, axis=0)
        length = np.linalg.norm(seg, axis=1) + 1e-9
        heading = np.unwrap(np.arctan2(seg[:, 0], seg[:, 1]))
        # curvature over +-2 segments (robust to the small steps of a resampled line)
        hk = heading[4:] - heading[:-4]
        sk = np.convolve(length, np.ones(4), "valid")[1:]
        k = hk / sk                                     # + = right
        limit = np.where(k >= 0, k_right, k_left)
        too_sharp = np.maximum(np.abs(k) - limit, 0.0) * 12.0
        bend = bend_weight * k
        o = B @ w
        end_err = (heading[-1] - end_dir + np.pi) % (2 * np.pi) - np.pi
        return np.concatenate([too_sharp, bend, center_weight * o, [end_heading * end_err]])

    lo = np.full(len(knots) + 1, -half_band)
    hi = np.full(len(knots) + 1, half_band)
    # the first weight is where the car is now: it must start where it is
    # several starting guesses (on the line, all the way left, all the way right): the search only
    # finds the nearest dip, and the wide line through a turn is far from the center line
    best = None
    for start in (0.0, -0.8, 0.8):
        x0 = np.full(len(knots) + 1, start * half_band)
        res = least_squares(residuals, x0, bounds=(lo, hi), method="trf", xtol=1e-3, ftol=1e-4, max_nfev=60)
        if best is None or res.cost < best.cost:
            best = res
    return path_of(best.x)[1:]


def _dist_to(points: np.ndarray, wall) -> np.ndarray:
    """Distance from each point to the nearest point of a wall (inf if no wall)."""
    if wall is None or len(wall) < 2:
        return np.full(len(points), np.inf)
    w = _resample(np.asarray(wall, float), 0.1)
    return np.min(np.hypot(points[:, None, 0] - w[None, :, 0], points[:, None, 1] - w[None, :, 1]), axis=1)


def _sides(c, t, nrm, walls, half, cloud=None):
    """How far the lane reaches to each side of each point of its middle (D71): the nearest edge-line
    point straight beside it (within a short way along the road), on that side - whichever wall
    it belongs to, so a mislabeled or a neighbouring road's line still bounds the lane. Where
    nothing is seen beside a point: half the lane width."""
    dl = np.full(len(c), np.inf)
    dr = np.full(len(c), np.inf)
    pts = [np.asarray(w, float) for w in walls if w is not None and len(w)]
    if pts or (cloud is not None and len(cloud)):
        W = _resample_many(pts, 0.1) if pts else np.zeros((0, 2))
        if cloud is not None and len(cloud):
            W = np.vstack([W, np.asarray(cloud, float)])
        rel = W[None, :, :] - c[:, None, :]
        along = np.einsum("ijk,ik->ij", rel, t)
        lat = np.einsum("ijk,ik->ij", rel, nrm)                      # + right
        near = np.abs(along) < 0.35
        far = half * 1.6
        r = np.where(near & (lat > 0.15) & (lat < far), lat, np.inf)
        l_ = np.where(near & (lat < -0.15) & (lat > -far), -lat, np.inf)
        dr, dl = r.min(axis=1), l_.min(axis=1)
    return dl, dr


def _resample_many(walls, spacing):
    out = []
    for w in walls:
        out.append(_resample(w, spacing) if len(w) >= 2 else w)
    return np.vstack(out)


def plan_race(center: np.ndarray, left_wall, right_wall, road_width: float, car_half: float,
              margin: float, k_left: float, k_right: float, horizon: float = 8.0, spacing: float = 0.25,
              knot: float = 1.0, aim: float = 0.6, bend: float = 0.05, end_center: float = 0.3,
              warm=None, max_nfev: int = 60, extend: float = 4.0, middle: float = 0.05, walls=None, unseen: float = 0.75, from_walls: bool = True,
              outside: float = 0.0, outside_k: float = 0.25, cloud=None, worst: bool = False,
              outside_k1: float | None = None, feasible: float = 0.0, feas_margin: float = 0.3,
              feas_lead: float = 2.5):
    """The corner-hugging line (D71): the path through the lane that turns as gently as it can - wide
    into a turn, close to the inside edge line at its middle, wide out of it - keeping `margin`
    camera heights (plus half the car) from both edge lines. As a driver takes a corner: the turn's
    radius grows, so a car whose tightest turn is wider than the road's turns still gets round.

    center: the lane's middle ahead (N x 2, X right, Y forward), near to far; left_wall/right_wall:
    the edge lines where seen (the corridor), else road_width says where they are.
    The path is the middle moved sideways by a smooth spline (a knot every `knot`), starting at the
    car. Cost: every point that needs more than `aim` of the car's tightest turn that way (car1
    turns tighter to the right) - squared, so the sharpest bend is what is cut down; a little for any
    bend; leaving the lane (margin kept) costs a lot; the far end is pulled toward the middle
    (end_center: beyond it the road is unknown). warm: the last plan's weights, to start from.
    Returns (path from the car (M x 2), weights, (distance along it, share of the car's tightest turn
    needed there) for each point)."""
    from scipy.optimize import least_squares

    def ahead(line):
        line = np.asarray(line, float)
        if len(line) < 2:
            return line
        # from the point beside the car onward (a remembered line also runs behind the car)
        line = line[int(np.argmin(np.hypot(line[:, 0], line[:, 1] - 0.3))):]
        return line[(np.hypot(line[:, 0], line[:, 1]) >= 0.3) & (line[:, 1] > 0.0)]

    def length(line):
        return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()) if len(line) >= 2 else 0.0

    c = ahead(center)
    if from_walls:
        # the middle as far round as an edge line is seen (D71): in a turn the outside edge line is
        # seen much further round than the middle the corridor makes of both
        from racer.perception.corridor import _inward
        for wall, to_right in ((left_wall, True), (right_wall, False)):
            if wall is None or len(wall) < 4:
                continue
            m = ahead(_inward(_resample(np.asarray(wall, float), 0.2), road_width / 2, to_right))
            if length(m) > length(c) + 1.0:
                c = m
    if len(c) < 2:
        return np.vstack([[0.0, 0.0], center]), None, np.zeros((0, 2))
    c = _resample(c, spacing)
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    keep = along <= horizon
    c, along = c[keep], along[keep]
    if len(c) < 8:
        return np.vstack([[0.0, 0.0], c]), None, np.zeros((0, 2))
    if extend > 0 and along[-1] < horizon:
        # beyond what is seen, the road is taken to keep turning as its seen end turns (D71): a turn
        # that runs out of the picture may be a U-turn, and the way into a U-turn starts wide
        seg = np.diff(c, axis=0)
        hd = np.unwrap(np.arctan2(seg[:, 0], seg[:, 1]))
        n_end = max(int(1.5 / spacing), 3)
        k_end = (hd[-1] - hd[-n_end]) / max(spacing * (n_end - 1), 1e-6) if len(hd) > n_end else 0.0
        total = float(hd[-1] - hd[0])
        if worst and abs(total) > np.radians(30):
            # the worst case (D71): a turn seen to run out of the picture goes on at its sharpest
            # bend seen, round to a U-turn - the way into a U-turn must start wide and slow
            win = max(int(1.0 / spacing), 2)
            kk = (hd[win:] - hd[:-win]) / (spacing * win)
            k_w = float(np.max(np.abs(kk))) if len(kk) else abs(k_end)
            k_end = np.sign(total) * max(k_w, abs(k_end))
        h0 = float(np.arctan2(*(c[1] - c[0])))
        h = float(hd[-1])
        pts = [c[-1]]
        for _ in range(int(min(extend, horizon - along[-1]) / spacing)):
            if abs(h - h0) < np.pi:              # no further round than a U-turn
                h += k_end * spacing
            pts.append(pts[-1] + spacing * np.array([np.sin(h), np.cos(h)]))
        if len(pts) > 1:
            c = np.vstack([c, np.array(pts[1:])])
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    d = np.gradient(c, axis=0)
    t = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    nrm = np.column_stack([t[:, 1], -t[:, 0]])        # to the right of travel
    half = road_width / 2
    dl, dr = _sides(c, t, nrm, walls if walls is not None else [w for w in (left_wall, right_wall) if w is not None],
                    half, cloud=cloud)
    # where no edge line is seen beside the middle, it may be nearer than half a lane (the middle
    # itself is a guess there): the plan keeps closer to the middle on that side
    dl = np.where(np.isfinite(dl), dl, half * unseen)
    dr = np.where(np.isfinite(dr), dr, half * unseen)
    lo = -(dl - car_half - margin)
    hi = dr - car_half - margin
    bad = lo > hi
    mid = (lo + hi) / 2
    lo, hi = np.where(bad, mid, lo), np.where(bad, mid, hi)
    knots = np.arange(0.0, along[-1] + knot, knot)
    B = _bspline2(along, knots)
    m = len(knots) + 1
    car = np.array([[0.0, -0.5], [0.0, 0.0]])
    # the outside of the turns (D71): where the middle bends hard, the plan is pulled to its outside -
    # a turn that runs out of the picture may be a U-turn, whose widest line is along its outside
    hd_m = np.unwrap(np.arctan2(t[:, 0], t[:, 1]))
    k_mid = np.gradient(hd_m) / spacing                        # + = right
    k_mid = np.convolve(np.pad(k_mid, 4, mode="edge"), np.ones(9) / 9, "valid")
    o_out = np.where(k_mid > 0, lo, hi)
    if feasible > 0:
        # how far out a bend needs the car, worked out from the car itself (18 Dec.): the car's
        # tightest circle each way (1/k_right, 1/k_left) against the bend's radius at the middle.
        # A bend wider than the car's circle (plus a margin) needs nothing - the car keeps to the
        # middle; a tighter one needs the car out by the difference (going round the same centre
        # on a bigger circle), from feas_lead before it, as far as the road allows. Where even the
        # outside edge is not enough, the plan goes to the edge (and the U-turn mode may cross it).
        r_car = np.where(k_mid > 0, 1.0 / max(k_right, 1e-6), 1.0 / max(k_left, 1e-6))
        r_mid = 1.0 / np.maximum(np.abs(k_mid), 1e-6)
        need = np.maximum(r_car + feas_margin - r_mid, 0.0)
        n_lead = max(1, int(round(feas_lead / spacing)))
        lead = np.array([need[i:i + n_lead + 1].max() for i in range(len(need))])
        # the side of the bend each point belongs to: the nearest bend that needs room ahead
        side = np.sign(k_mid)
        for i in range(len(side) - 2, -1, -1):
            if need[i] == 0 and lead[i] > 0:
                side[i] = side[i + 1]
        reach = np.where(side > 0, -lo, hi)                    # how far out the road lets it go
        o_out = -side * np.minimum(lead, np.maximum(reach, 0.0))
        w_out = feasible * (lead > 0)
    elif outside_k1 is not None and outside_k1 > outside_k:
        # a turn weight (18 Dec.): no pull below outside_k, growing to the full pull at outside_k1
        # (a U-turn) - a gentle bend keeps the car in the middle, a 90-degree corner pulls it
        # part of the way out, a U-turn all the way
        w_out = outside * np.clip((np.abs(k_mid) - outside_k) / (outside_k1 - outside_k), 0.0, 1.0)
    else:
        w_out = outside * (np.abs(k_mid) > outside_k)

    def path_of(w):
        return np.vstack([car, c + nrm * (B @ w)[:, None]])

    def shares(p):
        seg = np.diff(p, axis=0)
        ln = np.linalg.norm(seg, axis=1) + 1e-9
        hd = np.unwrap(np.arctan2(seg[:, 0], seg[:, 1]))
        k = (hd[4:] - hd[:-4]) / np.convolve(ln, np.ones(4), "valid")[1:]      # + = right
        return np.abs(k) / np.where(k >= 0, k_right, k_left)

    def residuals(w):
        p = path_of(w)
        sh = shares(p)
        o = B @ w
        return np.concatenate([np.maximum(sh - aim, 0.0) * 4.0, bend * sh,
                               (np.maximum(lo - o, 0.0) + np.maximum(o - hi, 0.0)) * 20.0,
                               middle * o, w_out * (o - o_out), [end_center * o[-1]]])

    lim = float(max(np.max(np.abs(lo)), np.max(np.abs(hi)), 0.05))
    starts = [np.zeros(m)]
    if warm is not None:
        wv = np.interp(np.arange(m), np.arange(len(warm)), warm)
        starts.insert(0, np.clip(wv, -lim, lim))
    best = None
    for x0 in starts:
        r = least_squares(residuals, x0, bounds=(-lim - 1e-6, lim + 1e-6), method="trf", diff_step=1e-3,
                          xtol=1e-3, ftol=1e-3, max_nfev=max_nfev)
        if best is None or r.cost < best.cost:
            best = r
    p = path_of(best.x)
    sh = shares(p)
    # where along the path each share is (the middle of its 4-segment window), for the speed
    sp = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]) - 0.5
    at = sp[2:-2] if len(sp) >= 5 else np.zeros(len(sh))
    race_shares = np.column_stack([at[:len(sh)], sh]) if len(sh) else np.zeros((0, 2))
    return p[1:], best.x, race_shares


def plan_outer(center: np.ndarray, left_wall, right_wall, road_width: float, car_half: float,
               margin: float, side_prev: int = 0, turn_min: float = 0.25, look: float = 4.0):
    """Along the outside of the turn (D71): the edge line on the outside of the turn ahead, moved in
    by half the car and `margin`. The turn's widest radius is along its outside, and in a turn the
    camera sees the outside edge line - the inside one leaves the picture first. Right turns: the
    left edge line; left turns: the right one; on a straight the side of the last turn is kept
    (the way into the next turn starts wide). Returns (path from the car, side: -1 left wall,
    +1 right wall, 0 middle)."""
    from racer.perception.corridor import _inward

    c = np.asarray(center, float)
    side = side_prev
    if len(c) >= 4:
        near = c[np.hypot(c[:, 0], c[:, 1]) <= look]
        if len(near) >= 4:
            seg = np.diff(near, axis=0)
            hd = np.unwrap(np.arctan2(seg[:, 0], seg[:, 1]))
            turn = float(hd[-1] - hd[0])                       # + = right
            if abs(turn) >= turn_min:
                side = -1 if turn > 0 else 1                   # right turn: follow the left wall
    wall = left_wall if side < 0 else right_wall if side > 0 else None
    if wall is None or len(wall) < 4:
        return np.vstack([[0.0, 0.0], c]), side
    w = np.asarray(wall, float)
    w = w[int(np.argmin(np.hypot(w[:, 0], w[:, 1] - 0.5))):]
    w = w[w[:, 1] > -0.3]
    if len(w) < 4:
        return np.vstack([[0.0, 0.0], c]), side
    w = _resample(w, 0.2)
    shift = min(car_half + margin, 0.5 * road_width)
    path = _inward(w, shift, to_right=(side < 0))
    return np.vstack([[0.0, 0.0], path]), side
