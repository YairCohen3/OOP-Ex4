"""Visual odometry: how far the car moved and turned since the last frame, from the dashes.

The dashes are painted on the floor, so between two frames they move in the camera's
bird's-eye view exactly opposite to the car's own motion. We try many candidate motions
(forward distance d, turn dθ), move last frame's dashes accordingly, and keep the motion
under which they land best on this frame's dashes.

Dashes repeat along the line, so a motion of one full dash period looks almost as good as
no motion ("aliasing"). The car cannot change speed much in one frame, so the search stays
close to the last measured motion; that keeps it locked on the right answer. Frames do not
come evenly (WiFi: some are lost, some late), so the expected motion is scaled by the time
since the last frame (D41).

Everything is in camera heights (D19, D25), so no calibration is needed.
"""
from __future__ import annotations

import numpy as np


class DashOdometry:
    def __init__(self, rear_axle: float = 0.5, max_speed: float = 30.0, max_turn_deg: float = 20.0,
                 window: float = 0.15, match_radius: float = 0.3, frame_time: float = 0.05):
        self.rear_axle = rear_axle        # the car turns about its rear axle, behind the camera
        self.max_speed = max_speed        # most it can move per second (camera heights; 0.83 m/s = 26)
        self.frame_time = frame_time      # the usual time between frames (20 fps)
        self.max_turn = np.radians(max_turn_deg)
        self.window = window              # how far from the last motion to search, per frame
        self.match_radius = match_radius
        self.reset()

    def reset(self):
        self.prev = None                  # last frame's dash centers
        self.d = 0.0                      # last measured step (kept through short losses)
        self.dth = 0.0
        self.dt = None                    # the time that step took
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

    def update(self, dashes: np.ndarray | None, dt: float | None = None):
        """dashes: this frame's dash centers (N x 2, X right, Y forward), or None.
        dt: seconds since the last frame (default: the usual frame time).
        Returns (moved, turned) since the last frame, or (None, None) if it cannot tell."""
        dt = dt if dt and dt > 0 else self.frame_time
        ratio = dt / self.dt if self.dt else 1.0
        max_step = self.max_speed * dt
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
            d0, t0, w = self.d * ratio, self.dth * ratio, self.window * max(ratio, 1.0)
            ds = np.linspace(max(0.0, d0 - w), min(max_step, d0 + w), 31)
            ts = np.linspace(t0 - 0.12 * max(ratio, 1.0), t0 + 0.12 * max(ratio, 1.0), 25)
        else:  # not locked: the car starts still, so prefer small motions
            ds = np.linspace(0.0, max_step, 91)
            ts = np.linspace(-self.max_turn, self.max_turn, 41) * max(dt / self.frame_time, 1.0)
        D, T = np.meshgrid(ds, ts, indexing="ij")
        cost, matches = self._score(prev, cur, D, T)
        if not self.locked:
            # re-locking: prefer a step close to the last one measured (speed changes slowly);
            # the longer we were lost, the weaker this preference
            weight = 0.05 / (1 + 0.2 * self.lost)
            d_exp = self.d * ratio
            cost = cost + weight * (D - d_exp) ** 2 / max(d_exp, 0.05) + 0.005 * D
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        good = matches[i, j] >= max(2, 0.6 * min(len(prev), len(cur)))
        if not good:
            self.locked = False
            self.lost += 1
            return None, None
        self.d, self.dth, self.locked, self.lost = float(D[i, j]), float(T[i, j]), True, 0
        self.dt = dt
        return self.d, self.dth
