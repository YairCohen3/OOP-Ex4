"""Render what the car's camera sees, from a top-down image of the board (simulator_design.md, part 2).

Board coordinates: a pixel (col, row) of the board image is the floor point
(col / px_per_unit, row / px_per_unit), in camera heights. Rows grow downwards.
A car pose is (x, y, heading): heading 0 faces right (+col), pi/2 faces down (+row).
"""
from __future__ import annotations

import cv2
import numpy as np

from ..camera import CameraModel


class FpvRenderer:
    def __init__(self, cam: CameraModel, background=(200, 200, 200)):
        self.cam = cam
        cols, rows = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
        X, Y, ok = cam.image_to_ground(cols, rows)
        far = ok & (Y < 200)
        self.X = np.where(far, X, 0).astype(np.float32)
        self.Y = np.where(far, Y, 0).astype(np.float32)
        self.XY = np.dstack([self.X, self.Y])     # floor point seen by each pixel
        self.sees_floor = far
        self.background = background

    def render(self, board: np.ndarray, px_per_unit: float, pose) -> np.ndarray:
        x, y, heading = pose
        c, s = np.cos(heading), np.sin(heading)
        # board pixel = ppu * (car position + X * right + Y * forward); right = (-s, c), forward = (c, s)
        M = px_per_unit * np.array([[-s, c, x], [c, s, y]], dtype=np.float32)
        maps = cv2.transform(self.XY, M)
        maps[~self.sees_floor] = -1
        out = cv2.remap(board, maps, None, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=self.background)
        out[~self.sees_floor] = self.background
        return out
