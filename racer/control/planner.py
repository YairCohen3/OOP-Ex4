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
