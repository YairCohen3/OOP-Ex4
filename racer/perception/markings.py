"""Steps 3-4 of perception: find markings without fixed colors, then sort them by shape.

Everything here works in the bird's-eye view (BEV), where distances are in
camera heights. Size checks are only broad sanity limits (a dash is not bigger
than a car, a line is thinner than the road); the real sorting compares blobs
with each other and with how they line up (decision D19).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Blob:
    cx: float           # center, floor units (X right, Y forward)
    cy: float
    area: float         # floor units squared
    length: float       # along the long axis, floor units
    thickness: float    # across, floor units
    angle: float        # direction of the long axis, radians (0 = forward, + = right)
    label: int          # id in the label image
    kind: str = "other"  # "dash", "edge" or "other"
    maybe_edge: bool = False
    box: tuple = (0, 0, 0, 0)  # bounding box in the bird's-eye image: left, top, width, height (pixels)


class RoadColor:
    """Remembers the road surface color, sampled just in front of the car."""

    def __init__(self, patch=(-0.8, 0.8, 1.2, 2.6), adapt: float = 0.05):
        self.patch = patch      # x_min, x_max, y_min, y_max in floor units
        self.adapt = adapt      # how fast the remembered color follows new samples
        self.lab = None
        self.anchor = None      # the board's own color, learned on the track (D54); None = not known
        self.anchor_max = 14.0  # a sample farther than this from it is not the board (the floor beyond)

    def update(self, bev_lab: np.ndarray, bev, valid: np.ndarray) -> np.ndarray:
        x0, x1, y0, y1 = self.patch
        c0, r1 = bev.to_px(x0, y0)
        c1, r0 = bev.to_px(x1, y1)
        r0, r1, c0, c1 = int(r0), int(r1), int(c0), int(c1)
        patch = bev_lab[r0:r1, c0:c1].reshape(-1, 3)
        ok = valid[r0:r1, c0:c1].reshape(-1)
        patch = patch[ok]
        if len(patch) < 20:
            return self.lab
        sample = np.median(patch, axis=0)
        if self.anchor is not None and color_distance(sample, self.anchor) > self.anchor_max:
            return self.lab     # the car looks at the floor beyond the board: not the road's color
        if self.lab is None:
            self.lab = sample
        else:
            # ignore samples that are very different (e.g. a dash under the patch)
            if np.linalg.norm(sample - self.lab) < 40:
                self.lab = (1 - self.adapt) * self.lab + self.adapt * sample
        return self.lab

    def reset(self):
        self.lab = None


def markings_mask(bev_bgr: np.ndarray, valid: np.ndarray, road: RoadColor, bev,
                  min_contrast: float = 22.0) -> tuple[np.ndarray, float]:
    """Pixels whose color differs enough from the road. Returns (mask, threshold)."""
    lab = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    road_lab = road.update(lab, bev, valid)
    if road_lab is None:
        return np.zeros(valid.shape, np.uint8), 0.0
    diff = np.linalg.norm(lab - road_lab, axis=2)
    vals = np.clip(diff[valid], 0, 255).astype(np.uint8)
    if vals.size == 0:
        return np.zeros(valid.shape, np.uint8), 0.0
    otsu, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(otsu), min_contrast)
    mask = ((diff > thr) & valid).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return mask, thr


def find_blobs(mask: np.ndarray, bev) -> tuple[list[Blob], np.ndarray]:
    """Connected blobs in the mask, measured in floor units.

    thickness: from the distance to the blob's border (works for curved lines too).
    length:    area / thickness, i.e. the length along the line, even if it bends.
    angle:     direction of the blob's long axis.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    ppu = bev.px_per_unit
    blobs = []
    for i in range(1, n):
        area_px = stats[i, cv2.CC_STAT_AREA]
        if area_px < 3:
            continue
        x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        ys, xs = np.nonzero(labels[y0:y0 + h, x0:x0 + w] == i)
        ys, xs = ys + y0, xs + x0
        thick = max(2.0 * float(np.percentile(dist[ys, xs], 90)), 1.0)
        length = max(area_px / thick, thick)
        pts = np.column_stack([xs, ys]).astype(np.float64)
        c = pts.mean(axis=0)
        if len(pts) >= 3:
            cov = np.cov((pts - c).T) + np.eye(2) * 1e-6
            _, evecs = np.linalg.eigh(cov)
            major = evecs[:, 1]
        else:
            major = np.array([0.0, -1.0])
        # BEV pixel direction -> floor direction (rows grow backwards)
        fx_dir, fy_dir = major[0], -major[1]
        if fy_dir < 0:
            fx_dir, fy_dir = -fx_dir, -fy_dir
        X, Y = bev.to_floor(c[0], c[1])
        blobs.append(Blob(cx=float(X), cy=float(Y), area=area_px / ppu ** 2,
                          length=length / ppu, thickness=thick / ppu,
                          angle=float(np.arctan2(fx_dir, fy_dir)), label=i, box=(int(x0), int(y0), int(w), int(h))))
    return blobs, labels


def road_around(blob: Blob, labels: np.ndarray, mask: np.ndarray, valid: np.ndarray, ring_px: int = 5) -> float:
    """Share of the ring around a blob (ring_px wide, inside the picture) that is road surface (D51).

    A dash is a mark painted on the road: road all round it. A piece of the board's border (the floor
    beyond it is not road color), a mark on the floor beyond the board, or a fragment of a big dark
    area has other markings or no road on some side. 1.0 when the ring is out of the picture."""
    x0, y0, w, h = blob.box
    H, W = labels.shape
    a, b = max(x0 - ring_px, 0), max(y0 - ring_px, 0)
    c, d = min(x0 + w + ring_px, W), min(y0 + h + ring_px, H)
    me = (labels[b:d, a:c] == blob.label).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    ring = (cv2.dilate(me, k) > 0) & (me == 0) & valid[b:d, a:c]
    n = int(ring.sum())
    if n < 10:
        return 1.0
    return float((mask[b:d, a:c][ring] == 0).sum()) / n


def classify(blobs: list[Blob], max_dash_area: float = 2.0, max_dash_length: float = 2.5,
             max_dash_thickness: float = 0.7, min_edge_length: float = 1.5,
             max_edge_thickness: float = 0.5, min_dash_area: float = 0.008,
             relative_min: float = 0.25, max_edge_start: float = 6.0) -> None:
    """First sorting by shape. Only broad limits here; the chain decides what is really a dash.

    A blob can be a dash candidate and an edge candidate at the same time
    (b.kind == "dash", b.maybe_edge == True): a long dash and a short piece of an edge
    line look alike on their own. Real dashes come in a row of similar, evenly spaced
    blobs, which the chain checks (decision D19: no fixed sizes for a particular track).
    Tiny specks are dropped relative to the typical dash size in this frame.
    """
    for b in blobs:
        elong = b.length / max(b.thickness, 1e-6)
        b.maybe_edge = (b.length >= min_edge_length and b.thickness <= max_edge_thickness and elong >= 4
                        and b.cy - b.length / 2 <= max_edge_start)
        if (min_dash_area <= b.area <= max_dash_area and b.length <= max_dash_length
                and b.thickness <= max_dash_thickness):
            b.kind = "dash"
        elif b.maybe_edge:
            b.kind = "edge"
        else:
            b.kind = "other"
    dash_areas = np.array([b.area for b in blobs if b.kind == "dash"])
    if len(dash_areas) >= 3:
        typical = float(np.percentile(dash_areas, 75))
        for b in blobs:
            if b.kind == "dash" and b.area < relative_min * typical:
                b.kind = "edge" if b.maybe_edge else "other"


L_WEIGHT = 0.3   # lightness counts less than color: the camera's exposure changes it (D57)


def color_distance(lab, ref) -> np.ndarray:
    """Distance between Lab colors, lightness weighted down (L_WEIGHT): on the real car the
    automatic exposure moves the board's lightness by 20 or more between frames, while its hue
    stays; the floor beyond the board differs in hue (pink board, gray carpet) or a lot in lightness."""
    d = np.asarray(lab, np.float32) - np.asarray(ref, np.float32)
    return np.sqrt((L_WEIGHT * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def floor_mask(bev_lab: np.ndarray, valid: np.ndarray, board_lab, bev, contrast: float = 10.0,
               dark: float = 50.0, big_area: float = 2.0) -> np.ndarray:
    """Pixels of the floor beyond the board (D54): a color clearly other than the board's own
    (learned on the track), not a dark marking, in a large area (markings are thin lines and small
    dashes; the floor beyond the border is one large area)."""
    d = color_distance(bev_lab, board_lab)
    m = ((d > contrast) & (bev_lab[..., 0] > board_lab[0] - dark) & valid).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_px = big_area * bev.px_per_unit ** 2
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[labels]


def floor_ahead(is_floor: np.ndarray, valid: np.ndarray, bev, ahead=(0.8, 2.5),
                side=(2.5, 3.5)) -> tuple[float, float, float]:
    """The share of floor (beyond the board) straight ahead of the car: in a strip +-ahead[0] wide,
    up to ahead[1] beyond the nearest visible floor; and the same to the left and to the right
    (within side[0] sideways, side[1] ahead), to know which way is away from it (D54).
    Returns (ahead, left, right), each 0..1."""
    H, W = is_floor.shape

    def share(x0, x1, y0, y1):
        c0, r1 = bev.to_px(x0, y0)
        c1, r0 = bev.to_px(x1, y1)
        r0, r1 = int(max(r0, 0)), int(min(r1, H))
        c0, c1 = int(max(c0, 0)), int(min(c1, W))
        if r1 <= r0 or c1 <= c0:
            return 0.0
        ok = valid[r0:r1, c0:c1]
        n = int(ok.sum())
        return float(is_floor[r0:r1, c0:c1][ok].sum()) / n if n > 20 else 0.0

    y0 = bev.y_near
    return (share(-ahead[0], ahead[0], y0, y0 + ahead[1]),
            share(-side[0], -ahead[0], y0, y0 + side[1]), share(ahead[0], side[0], y0, y0 + side[1]))


def floor_on_arc(is_floor: np.ndarray, valid: np.ndarray, bev, kappa: float, rear_axle: float = 1.125,
                 length: float = 2.5, half: float = 0.8) -> float:
    """The share of floor on the way the car is going (D64): like the strip straight ahead of
    floor_ahead, but bent along the turn the car is making (curvature kappa, + = right, of the
    rear axle's path). Straight ahead of a car in a turn near the board's border is the floor,
    while its way round the turn is not."""
    H, W = is_floor.shape
    y0 = bev.y_near
    # camera points along the arc, from the nearest visible row on, every 0.1
    s = np.arange(0.0, length + y0 + 1e-9, 0.1)
    if abs(kappa) < 1e-4:
        hx, hy, h = np.zeros_like(s), s, np.zeros_like(s)
    else:
        h = kappa * s
        hx, hy = (1 - np.cos(h)) / kappa, np.sin(h) / kappa
    cx, cy = hx + rear_axle * np.sin(h), hy - rear_axle + rear_axle * np.cos(h)
    keep = cy >= y0
    cx, cy, h = cx[keep], cy[keep], h[keep]
    if len(cx) < 3:
        return 0.0
    offs = np.linspace(-half, half, 9)
    X = (cx[:, None] + np.cos(h)[:, None] * offs[None, :]).ravel()
    Y = (cy[:, None] - np.sin(h)[:, None] * offs[None, :]).ravel()
    c, r = bev.to_px(X, Y)
    c, r = np.round(c).astype(int), np.round(r).astype(int)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    c, r = c[ok], r[ok]
    ok = valid[r, c] > 0
    if ok.sum() < 20:
        return 0.0
    return float((is_floor[r[ok], c[ok]] > 0).mean())
