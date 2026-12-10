"""Line memory (decision D39): the center line seen in earlier frames, carried along with the car.

The camera is low and looks forward, so in a tight turn the line soon leaves the side of the
picture - yet a moment earlier, from farther back, the whole turn was in view. The car's
tightest turn is about as wide as the boards' turns (D36), so it must start a turn early and
take it wide; for that it needs to know the turn before it is under its nose.

So every frame:
1. The remembered line is moved by the car's own motion since the last frame (from the
   dash odometry; if that is not available, by the last motion it measured).
2. If a line is seen in this frame, it is the line: the remembered one only extends it
   beyond its far end, and only if the two meet there (they come from the same dashes,
   seen earlier from farther back).
3. If no line is seen, the remembered line is used for a short while (it gets less certain
   with every frame, as small odometry errors add up).

Everything is in the camera's floor coordinates (camera heights, X right, Y forward).
"""
from __future__ import annotations

import numpy as np


def move_points(pts: np.ndarray, d: float, dth: float, rear_axle: float) -> np.ndarray:
    """Where floor points appear after the car moved forward by d and turned by dth
    (radians, + = right) about its rear axle. The same motion model as the odometry."""
    pivot = np.array([0.0, -rear_axle])
    rel = pts - pivot
    x, y = rel[:, 0], rel[:, 1] - d
    c, s = np.cos(dth), np.sin(dth)
    return np.column_stack([c * x - s * y, s * x + c * y]) + pivot


def _along(pts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


class LineMemory:
    def __init__(self, rear_axle: float = 1.125, max_frames: int = 20, join_dist: float = 0.5,
                 max_length: float = 10.0):
        self.rear_axle = rear_axle
        self.max_frames = max_frames      # how long a line not seen again is still used
        self.join_dist = join_dist        # seen and remembered lines must meet this closely
        self.max_length = max_length      # camera heights of line kept, from the car on
        self.reset()

    def reset(self):
        self.curve: np.ndarray | None = None
        self.unseen = 0                   # frames since a line was last seen

    def update(self, seen: np.ndarray | None, motion: tuple[float, float] | None):
        """seen: this frame's line (or None). motion: (moved, turned) since the last frame.
        Returns (line, number of points of it that were seen in this frame)."""
        if self.curve is not None:
            if motion is None:
                self.curve = None        # no idea how the car moved: forget
            else:
                self.curve = self._ahead(move_points(self.curve, motion[0], motion[1], self.rear_axle))

        if seen is not None and len(seen) >= 2:
            line, n_seen = np.asarray(seen, float), len(seen)
            tail = self._continuation(line)
            if tail is not None:
                line = np.vstack([line, tail])
            self.curve, self.unseen = self._cut(line), 0
            return self.curve, n_seen

        self.unseen += 1
        if self.curve is None or self.unseen > self.max_frames or len(self.curve) < 2:
            self.curve = None
            return None, 0
        return self.curve, 0

    def certainty(self) -> float:
        """1 when just seen, falling to 0 at max_frames without seeing the line."""
        return max(0.0, 1.0 - self.unseen / max(self.max_frames, 1))

    def _continuation(self, line: np.ndarray) -> np.ndarray | None:
        """The part of the remembered line beyond the far end of the seen one, if they meet."""
        mem = self.curve
        if mem is None or len(mem) < 2:
            return None
        end = line[-1]
        dist = np.linalg.norm(mem - end, axis=1)
        j = int(np.argmin(dist))
        if dist[j] > self.join_dist or j >= len(mem) - 1:
            return None
        tail = mem[j + 1:]
        # it must go on forward from the seen end, not double back
        direction = line[-1] - line[-2]
        if np.dot(tail[0] - end, direction) <= 0:
            tail = tail[1:]
        if len(tail) == 0:
            return None
        # shift it so that it starts where the seen line ends (removes the small mismatch)
        return tail + (end - mem[j]) * 0.5

    def _ahead(self, pts: np.ndarray) -> np.ndarray | None:
        """Drop what the car has passed (behind the camera)."""
        keep = np.where(pts[:, 1] > 0.3)[0]
        if len(keep) < 2:
            return None
        return pts[keep[0]:]

    def _cut(self, pts: np.ndarray) -> np.ndarray:
        s = _along(pts) + np.hypot(*pts[0])
        return pts[s <= self.max_length + 1e-9] if (s <= self.max_length).sum() >= 2 else pts[:2]
