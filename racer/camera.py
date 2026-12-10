"""Camera model: maps between image pixels and points on the floor.

Coordinates on the floor ("ground"):
    X  to the right of the car, Y  forward from the camera.
Unit: the camera's height above the floor. This is fixed for a given car, so it
works on any track without knowing real sizes (decision D19). Once the camera
height is measured in cm, multiply by it to get centimeters.

The same model is used by perception (image -> floor, bird's-eye view) and by
the simulator (floor -> image).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import yaml


@dataclass
class BevSpec:
    """The bird's-eye view (BEV) window on the floor, in camera heights."""
    x_half: float = 6.0      # sideways: from -x_half to +x_half
    y_near: float = 1.0      # forward: from y_near ...
    y_far: float = 20.0      # ... to y_far
    px_per_unit: float = 12.0

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the BEV image in pixels."""
        w = int(round(2 * self.x_half * self.px_per_unit))
        h = int(round((self.y_far - self.y_near) * self.px_per_unit))
        return w, h

    def to_px(self, x, y):
        """Floor coordinates -> BEV pixel coordinates (column, row)."""
        col = (np.asarray(x) + self.x_half) * self.px_per_unit
        row = (self.y_far - np.asarray(y)) * self.px_per_unit
        return col, row

    def to_floor(self, col, row):
        """BEV pixel coordinates -> floor coordinates."""
        x = np.asarray(col) / self.px_per_unit - self.x_half
        y = self.y_far - np.asarray(row) / self.px_per_unit
        return x, y


@dataclass
class CameraModel:
    width: int
    height: int
    fx: float                 # focal length in pixels
    cx: float
    cy: float
    k1: float = 0.0           # lens distortion (radial)
    k2: float = 0.0
    pitch_deg: float = 5.0    # camera tilted down, degrees
    roll_deg: float = 0.0
    name: str = "camera"
    bev: BevSpec = field(default_factory=BevSpec)

    # ---------- geometry ----------
    def _axes(self):
        p = np.radians(self.pitch_deg)
        r = np.radians(self.roll_deg)
        fwd = np.array([0.0, np.cos(p), -np.sin(p)])
        down = np.array([0.0, -np.sin(p), -np.cos(p)])
        right = np.array([1.0, 0.0, 0.0])
        right_r = right * np.cos(r) + down * np.sin(r)
        down_r = down * np.cos(r) - right * np.sin(r)
        return right_r, down_r, fwd

    def _distort(self, xn, yn):
        r2 = xn * xn + yn * yn
        f = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return xn * f, yn * f

    def _undistort(self, xd, yd, iterations: int = 12):
        """Inverse of _distort, by Newton's method on the radius (robust for strong barrel lenses).
        Pixels beyond the lens's valid range come back as NaN."""
        rd = np.sqrt(xd * xd + yd * yd)
        ru = rd.copy()
        for _ in range(iterations):
            r2 = ru * ru
            g = ru * (1 + self.k1 * r2 + self.k2 * r2 * r2) - rd
            dg = 1 + 3 * self.k1 * r2 + 5 * self.k2 * r2 * r2
            ru = ru - g / np.where(np.abs(dg) < 1e-6, 1e-6, dg)
        r2 = ru * ru
        ok = (np.abs(ru * (1 + self.k1 * r2 + self.k2 * r2 * r2) - rd) < 1e-4) & \
             (1 + 3 * self.k1 * r2 + 5 * self.k2 * r2 * r2 > 0) & (ru >= 0)
        scale = np.where(rd > 1e-12, ru / np.maximum(rd, 1e-12), 1.0)
        xn, yn = xd * scale, yd * scale
        return np.where(ok, xn, np.nan), np.where(ok, yn, np.nan)

    def ground_to_image(self, X, Y):
        """Floor points -> pixel (u, v) in the original (distorted) image.

        Returns u, v and a mask of points that are in front of the camera.
        """
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        right, down, fwd = self._axes()
        # vector from camera (at height 1) to the floor point
        vx, vy, vz = X, Y, -np.ones_like(X)
        xc = vx * right[0] + vy * right[1] + vz * right[2]
        yc = vx * down[0] + vy * down[1] + vz * down[2]
        zc = vx * fwd[0] + vy * fwd[1] + vz * fwd[2]
        ok = zc > 1e-6
        zc_safe = np.where(ok, zc, 1.0)
        xd, yd = self._distort(xc / zc_safe, yc / zc_safe)
        u = self.fx * xd + self.cx
        v = self.fx * yd + self.cy
        return u, v, ok

    def image_to_ground(self, u, v):
        """Pixels in the original image -> floor points. Mask marks pixels that see the floor."""
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        xn, yn = self._undistort((u - self.cx) / self.fx, (v - self.cy) / self.fx)
        right, down, fwd = self._axes()
        dx = xn * right[0] + yn * down[0] + fwd[0]
        dy = xn * right[1] + yn * down[1] + fwd[1]
        dz = xn * right[2] + yn * down[2] + fwd[2]
        ok = (dz < -1e-6) & np.isfinite(dz)
        dz = np.nan_to_num(dz, nan=-1.0)
        t = np.where(ok, -1.0 / np.where(ok, dz, -1.0), 0.0)
        return np.nan_to_num(t * dx), np.nan_to_num(t * dy), ok

    def horizon_row(self) -> float:
        """Image row of the horizon at the image center (where the floor ends)."""
        _, v, _ = self.ground_to_image(np.array([0.0]), np.array([1e4]))
        return float(v[0])

    def bev_maps(self):
        """Lookup maps for cv2.remap: original image -> bird's-eye view, in one step."""
        w, h = self.bev.size
        cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        X, Y = self.bev.to_floor(cols, rows)
        u, v, ok = self.ground_to_image(X, Y)
        u = np.where(ok, u, -1).astype(np.float32)
        v = np.where(ok, v, -1).astype(np.float32)
        return u, v

    # ---------- profile files ----------
    def save(self, path: str | Path) -> None:
        def plain(v):
            if isinstance(v, dict):
                return {k: plain(x) for k, x in v.items()}
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            return v
        data = plain(asdict(self))
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "CameraModel":
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        bev = BevSpec(**data.pop("bev", {}))
        return cls(bev=bev, **data)

    @classmethod
    def default_for(cls, width: int, height: int, hfov_deg: float = 110.0) -> "CameraModel":
        fx = float((width / 2) / np.tan(np.radians(hfov_deg) / 2))
        return cls(width=width, height=height, fx=fx, cx=width / 2, cy=height / 2)
