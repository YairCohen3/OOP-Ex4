"""Fit a camera profile from points marked on one frame of a straight road.

What the user marks on the frame (decision D24, perception_design.md):
    * a few points along the LEFT edge line,
    * a few points along the RIGHT edge line,
    * the centers of 4 or more consecutive dashes of the center line.

What we know about a real straight road, whatever its size or colors:
    * the edge lines are straight and parallel on the floor,
    * the dashes lie on a straight line, evenly spaced.

The fit finds the tilt (pitch), roll and lens distortion that make the marked
points obey these rules on the floor. No real measurements are needed.

The field of view (focal length) cannot be pinned down reliably from one frame:
several combinations of focal length and distortion fit equally well. So it is
given (a typical value until the real camera is measured with a printed
checkerboard, see `intrinsics_from_checkerboard`).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .camera import CameraModel, BevSpec


def _line_fit(xy: np.ndarray):
    """Best straight line through points: returns (center, unit direction)."""
    c = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - c)
    return c, vt[0]


def _residuals(params, base: CameraModel, left, right, dashes, fit_k1: bool = True):
    if fit_k1:
        pitch, roll, k1 = params
    else:
        (pitch, roll), k1 = params, base.k1
    cam = CameraModel(base.width, base.height, base.fx, base.cx, base.cy,
                      k1=float(k1), k2=base.k2, pitch_deg=float(pitch), roll_deg=float(roll))
    res = []
    floor = {}
    for name, pts in (("left", left), ("right", right), ("dash", dashes)):
        X, Y, ok = cam.image_to_ground(pts[:, 0], pts[:, 1])
        if not ok.all():
            return np.full(len(left) + len(right) + 2 * len(dashes), 10.0)
        floor[name] = np.column_stack([X, Y])

    lc, ld = _line_fit(floor["left"])
    rc, rd = _line_fit(floor["right"])
    if ld[1] < 0:
        ld = -ld
    if rd[1] < 0:
        rd = -rd
    normal = np.array([-ld[1], ld[0]])
    width = abs(np.dot(rc - lc, normal)) + 1e-9

    # 1. each edge line is straight (distances relative to the road width)
    for pts, c, d in ((floor["left"], lc, ld), (floor["right"], rc, rd)):
        n = np.array([-d[1], d[0]])
        res.extend(((pts - c) @ n) / width)
    # 2. the two edge lines are parallel
    res.append(5.0 * (ld[0] * rd[1] - ld[1] * rd[0]))
    # 3. dashes lie on a line parallel to the edges and are evenly spaced
    road_dir = (ld + rd) / np.linalg.norm(ld + rd)
    along = floor["dash"] @ road_dir
    across = floor["dash"] @ np.array([-road_dir[1], road_dir[0]])
    res.extend((across - across.mean()) / width)
    order = np.sort(along)
    gaps = np.diff(order)
    res.extend((gaps - gaps.mean()) / (gaps.mean() + 1e-9))
    return np.asarray(res)


def fit_camera(width: int, height: int, left, right, dashes, name: str = "camera",
               hfov_deg: float = 100.0, intrinsics: dict | None = None,
               bev: BevSpec | None = None) -> tuple[CameraModel, float]:
    """Fit a camera model from marked points. Returns the model and the fit error (RMS).

    intrinsics: optional {"fx", "cx", "cy", "k1", "k2"} measured with a checkerboard.
    When given, only tilt and roll are fitted. Otherwise the field of view is
    hfov_deg and the lens distortion k1 is fitted as well.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    dashes = np.asarray(dashes, dtype=float)
    if len(left) < 2 or len(right) < 2 or len(dashes) < 4:
        raise ValueError("Need at least 2 points on each edge line and 4 dash centers.")
    base = CameraModel.default_for(width, height, hfov_deg)
    fit_k1 = intrinsics is None
    if intrinsics:
        for key, value in intrinsics.items():
            setattr(base, key, float(value))

    best = None
    for pitch0 in (0.0, 5.0, 15.0):
        x0 = [pitch0, 0.0] + ([0.0] if fit_k1 else [])
        lb = [-20.0, -20.0] + ([-0.6] if fit_k1 else [])
        ub = [45.0, 20.0] + ([0.3] if fit_k1 else [])
        r = least_squares(_residuals, x0, args=(base, left, right, dashes, fit_k1),
                          bounds=(lb, ub))
        if best is None or r.cost < best.cost:
            best = r
    pitch, roll = best.x[0], best.x[1]
    k1 = best.x[2] if fit_k1 else base.k1
    cam = CameraModel(width, height, base.fx, base.cx, base.cy, k1=float(k1), k2=base.k2,
                      pitch_deg=float(pitch), roll_deg=float(roll), name=name,
                      bev=bev or BevSpec())
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    return cam, rms


def intrinsics_from_checkerboard(images, pattern=(9, 6)) -> dict:
    """Measure focal length and lens distortion from photos of a printed checkerboard.

    images: list of BGR frames from the car's camera showing the board at different angles.
    pattern: inner corners per row and column.
    """
    import cv2

    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    obj_pts, img_pts, size = [], [], None
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, pattern)
        if found:
            corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            obj_pts.append(objp)
            img_pts.append(corners)
    if len(obj_pts) < 5:
        raise ValueError(f"Checkerboard found in only {len(obj_pts)} images; need at least 5.")
    flags = cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    _, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=flags)
    return {"fx": float(K[0, 0]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
            "k1": float(dist[0, 0]), "k2": float(dist[0, 1])}


def floor_scale(cam: CameraModel, left, right, dashes) -> dict:
    """Road width and dash spacing on the floor, in camera heights (for reporting)."""
    out = {}
    pts = {}
    for name, p in (("left", left), ("right", right), ("dash", dashes)):
        p = np.asarray(p, dtype=float)
        X, Y, _ = cam.image_to_ground(p[:, 0], p[:, 1])
        pts[name] = np.column_stack([X, Y])
    lc, ld = _line_fit(pts["left"])
    rc, _ = _line_fit(pts["right"])
    n = np.array([-ld[1], ld[0]])
    out["road_width"] = float(abs(np.dot(rc - lc, n)))
    along = np.sort(pts["dash"] @ (ld if ld[1] > 0 else -ld))
    out["dash_period"] = float(np.mean(np.diff(along)))
    out["nearest_dash"] = float(along[0])
    return out
