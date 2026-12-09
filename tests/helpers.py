"""Synthetic boards for tests: a road with two edge lines and a dashed center line."""
from __future__ import annotations

import cv2
import numpy as np

from racer.camera import CameraModel, BevSpec

PPU = 40  # board pixels per camera height


def make_camera() -> CameraModel:
    cam = CameraModel.default_for(640, 360, hfov_deg=100)
    cam.pitch_deg = 4.0
    cam.bev = BevSpec(x_half=6, y_near=1, y_far=14, px_per_unit=30)
    return cam


def draw_road(points: np.ndarray, road_width: float, light_road: bool = True,
              size=(40.0, 40.0), dash=0.45, gap=0.45, line=0.12, chevrons: bool = False):
    """Board image with a road along `points` (N x 2, board units). Returns (image, ppu)."""
    w, h = int(size[0] * PPU), int(size[1] * PPU)
    road_c, line_c, floor_c = ((235, 235, 235), (20, 20, 20), (90, 110, 130)) if light_road else \
        ((60, 55, 55), (240, 240, 240), (60, 140, 60))
    img = np.full((h, w, 3), floor_c, np.uint8)
    pts = (points * PPU).astype(np.int32)
    cv2.polylines(img, [pts], False, road_c, int(road_width * PPU), cv2.LINE_AA)
    # edge lines: offset curves
    d = np.gradient(points, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.column_stack([-d[:, 1], d[:, 0]])
    for side in (-1, 1):
        edge = points + side * n * (road_width / 2 - line / 2)
        cv2.polylines(img, [(edge * PPU).astype(np.int32)], False, line_c, max(1, int(line * PPU)), cv2.LINE_AA)
    # dashed center line
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    period = dash + gap
    k = 0.0
    while k + dash < s[-1]:
        a = np.searchsorted(s, k)
        b = np.searchsorted(s, k + dash)
        piece = points[a:b + 1]
        if len(piece) >= 2:
            cv2.polylines(img, [(piece * PPU).astype(np.int32)], False, line_c,
                          max(1, int(line * PPU)), cv2.LINE_AA)
        k += period
    if chevrons:
        for i in range(10, len(points) - 10, 40):
            c, nn, dd = points[i], n[i], d[i]
            for off in (-road_width / 4, road_width / 4):
                tip = c + nn * off + dd * 0.3
                arm = 0.25
                p1 = tip - dd * arm + nn * arm
                p2 = tip - dd * arm - nn * arm
                gray = (150, 150, 150)
                cv2.polylines(img, [(np.array([p1, tip, p2]) * PPU).astype(np.int32)], False,
                              gray, max(1, int(0.08 * PPU)))
    return img, PPU


def straight_road(length=30.0, x=20.0):
    ys = np.linspace(38.0, 38.0 - length, 400)
    return np.column_stack([np.full_like(ys, x), ys])


def arc_road(radius=6.0, x0=20.0, y0=36.0, turn=+1, straight=3.0, sweep_deg=90.0):
    """Straight up the board, then a turn to the car's right (turn=+1) or left (turn=-1)."""
    ys = np.linspace(y0, y0 - straight, 60)
    first = np.column_stack([np.full_like(ys, x0), ys])
    sweep = np.radians(sweep_deg)
    if turn > 0:
        cx, a0, a1 = x0 + radius, np.pi, np.pi + sweep
    else:
        cx, a0, a1 = x0 - radius, 0.0, -sweep
    ang = np.linspace(a0, a1, 300)
    arc = np.column_stack([cx + radius * np.cos(ang), (y0 - straight) + radius * np.sin(ang)])
    return np.vstack([first, arc[1:]])
