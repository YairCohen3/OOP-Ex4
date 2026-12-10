"""Visual odometry: how far the car moved and turned since the last frame, from the dashes.

The dashes are painted on the floor, so between two frames they move in the camera's
bird's-eye view exactly opposite to the car's own motion. We try many candidate motions
(forward distance d, turn dθ), move last frame's dashes accordingly, and keep the motion
under which they land best on this frame's dashes.

Dashes repeat along the line, so a motion of one full dash period looks almost as good as
no motion ("aliasing"). The car cannot change speed much in 1/25 s, so the search stays
close to the last measured motion; that keeps it locked on the right answer.

Everything is in camera heights (D19, D25), so no calibration is needed.
"""
from __future__ import annotations

import numpy as np


class DashOdometry:
    def __init__(self, rear_axle: float = 0.5, max_step: float = 0.9, max_turn_deg: float = 20.0,
                 window: float = 0.15, match_radius: float = 0.3):
        self.rear_axle = rear_axle        # the car turns about its rear axle, behind the camera
        self.max_step = max_step          # most it can move per frame (camera heights)
        self.max_turn = np.radians(max_turn_deg)
        self.window = window              # how far from the last motion to search, per frame
        self.match_radius = match_radius
        self.reset()

    def reset(self):
        self.prev = None                  # last frame's dash centers
        self.d = 0.0                      # last measured step (kept through short losses)
        self.dth = 0.0
        self.locked = False
        self.lost = 0                     # frames since the last measurement

    def _score(self, prev, cur, d, dth):
        """How well last frame's dashes, moved by (d, dth), land on this frame's dashes."""
        # move into the new camera frame: forward by d along an arc about the rear axle
        c, s = np.cos(dth), np.sin(dth)
        pivot = np.array([0.0, -self.rear_axle])
        # the car turns by dth about the pivot and moves forward by d
        rel = prev[None, None, :, :] - pivot                     # (1,1,N,2)
        x = rel[..., 0]
        y = rel[..., 1] - d[..., None]
        xr = c[..., None] * x - s[..., None] * y                 # rotate by -dth (world turns the other way)
        yr = s[..., None] * x + c[..., None] * y
        moved = np.stack([xr, yr], axis=-1) + pivot              # (D,T,N,2)
        dist = np.linalg.norm(moved[..., None, :] - cur[None, None, None, :, :], axis=-1)
        nearest = dist.min(axis=-1)                              # (D,T,N)
        r = self.match_radius
        return np.minimum(nearest, r).__pow__(2).mean(axis=-1), (nearest < r).sum(axis=-1)

    def update(self, dashes: np.ndarray | None):
        """dashes: this frame's dash centers (N x 2, X right, Y forward), or None.
        Returns (moved, turned) since the last frame, or (None, None) if it cannot tell."""
        if dashes is None or len(dashes) < 2:
            self.prev = None
            self.locked = False
            self.lost += 1
            return None, None
        cur = np.asarray(dashes, float)
        prev, self.prev = self.prev, cur
        if prev is None:
            return None, None
        if self.locked:
            ds = np.linspace(max(0.0, self.d - self.window), min(self.max_step, self.d + self.window), 31)
            ts = np.linspace(self.dth - 0.12, self.dth + 0.12, 25)
        else:  # not locked: the car starts still, so prefer small motions
            ds = np.linspace(0.0, self.max_step, 91)
            ts = np.linspace(-self.max_turn, self.max_turn, 41)
        D, T = np.meshgrid(ds, ts, indexing="ij")
        cost, matches = self._score(prev, cur, D, T)
        if not self.locked:
            # re-locking: prefer a step close to the last one measured (speed changes slowly);
            # the longer we were lost, the weaker this preference
            weight = 0.05 / (1 + 0.2 * self.lost)
            cost = cost + weight * (D - self.d) ** 2 / max(self.d, 0.05) + 0.005 * D
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        good = matches[i, j] >= max(2, 0.6 * min(len(prev), len(cur)))
        if not good:
            self.locked = False
            self.lost += 1
            return None, None
        self.d, self.dth, self.locked, self.lost = float(D[i, j]), float(T[i, j]), True, 0
        return self.d, self.dth
