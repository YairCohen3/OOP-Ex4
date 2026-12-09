"""Perception: camera frame -> description of the road ahead (perception_design.md)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..camera import CameraModel
from .centerline import center_from_edges, chain_dashes, edge_points, road_width_from, smooth_curve
from .markings import Blob, RoadColor, classify, find_blobs, markings_mask


@dataclass
class RoadView:
    """What perception reports for one frame. Distances are in camera heights."""
    center: np.ndarray | None = None      # N x 2 points (X right, Y forward), from near to far
    visible_length: float = 0.0           # how far ahead the center line is seen
    road_width: float | None = None
    confidence: float = 0.0               # 0..1
    source: str = "none"                  # "dashes", "edges" or "none"
    start_line: bool = False
    # for drawing and debugging
    dashes: list[Blob] = field(default_factory=list)
    edges: list[np.ndarray] = field(default_factory=list)
    bev: np.ndarray | None = None
    mask: np.ndarray | None = None


class Perception:
    def __init__(self, camera: CameraModel, params: dict | None = None):
        p = params or {}
        self.cam = camera
        self.bev = camera.bev
        self.map_x, self.map_y = camera.bev_maps()
        self.valid = (self.map_x >= 0) & (self.map_y >= 0) & \
                     (self.map_x < camera.width - 1) & (self.map_y < camera.height - 1)
        self.min_contrast = p.get("min_contrast", 22.0)
        self.min_dashes = p.get("min_dashes", 2)
        self.width_smoothing = p.get("width_smoothing", 0.1)
        # beyond this distance the bird's-eye view is too blurry to trust
        self.max_range = p.get("max_range", camera.bev.y_far - 2.0)
        self.road = RoadColor()
        self.prior: np.ndarray | None = None
        self.road_width: float | None = None
        self.period: float | None = None

    def reset(self):
        self.road.reset()
        self.prior = None
        self.road_width = None
        self.period = None

    def process(self, frame: np.ndarray) -> RoadView:
        if frame.shape[1] != self.cam.width or frame.shape[0] != self.cam.height:
            frame = cv2.resize(frame, (self.cam.width, self.cam.height))
        # steps 1-2: crop + undistort + bird's-eye view, in one lookup
        bev_img = cv2.remap(frame, self.map_x, self.map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
        # step 3: markings mask
        mask, _ = markings_mask(bev_img, self.valid, self.road, self.bev, self.min_contrast)
        # step 4: blobs, sorted by shape
        blobs, labels = find_blobs(mask, self.bev)
        classify(blobs)
        dashes = [b for b in blobs if b.kind == "dash" and b.cy <= self.max_range]
        edges = [edge_points(b, labels, self.bev) for b in blobs if b.kind == "edge"]

        view = RoadView(dashes=[], edges=edges, bev=bev_img, mask=mask)

        # step 5: center curve from dashes
        chain = chain_dashes(dashes, prior=self.prior, period_hint=self.period)
        if len(chain) >= self.min_dashes:
            pts = np.array([[d.cx, d.cy] for d in chain])
            view.center = smooth_curve(pts)
            view.dashes = chain
            view.source = "dashes"
            steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            self.period = float(np.median(steps))
            view.confidence = min(1.0, 0.4 + 0.15 * len(chain))
            w = road_width_from(view.center, edges)
            if w is not None:
                self._update_width(w)
        else:
            # step 6: backup from edge lines
            curve, w = center_from_edges(edges, self.road_width)
            if w is not None:
                self._update_width(w)
            if curve is not None and len(curve) >= 2:
                view.center = curve
                view.source = "edges"
                view.confidence = 0.4 if w is not None else 0.25
            self.period = None

        if view.center is not None and len(view.center) >= 2:
            first = view.center[0]
            seg = np.linalg.norm(np.diff(view.center, axis=0), axis=1).sum()
            view.visible_length = float(np.hypot(first[0], first[1]) + seg)
            self.prior = view.center
        else:
            self.prior = None
        view.road_width = self.road_width
        return view

    def _update_width(self, w: float):
        if self.road_width is None:
            self.road_width = w
        else:
            a = self.width_smoothing
            self.road_width = (1 - a) * self.road_width + a * w
