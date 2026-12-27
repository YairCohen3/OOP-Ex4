"""Perception: camera frame -> description of the road ahead (perception_design.md)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..camera import CameraModel
from .memory import move_points, LineMemory
from .outer_edge import center_from_outer_edge, edge_ahead, turn_of
from .edge_extend import extend_with_edges
from .corridor import Corridor, _resample, board_masks, marker_dashes, color_class, detect_lines, learn_board, off_board
from .centerline import (center_from_edges, chain_dashes, edge_points, road_width_from, smooth_curve,
                         validate_chain)
from .markings import Blob, RoadColor, classify, find_blobs, floor_ahead, floor_mask, floor_on_arc, markings_mask, road_around
from .odometry import DashOdometry


@dataclass
class RoadView:
    """What perception reports for one frame. Distances are in camera heights."""
    center: np.ndarray | None = None      # N x 2 points (X right, Y forward), from near to far
    visible_length: float = 0.0           # how far ahead the center line is seen
    road_width: float | None = None
    confidence: float = 0.0               # 0..1
    source: str = "none"                  # "dashes", "edges" or "none"
    start_line: bool = False
    moved: float | None = None            # distance the car moved since the last frame (odometry)
    turned: float | None = None           # how much it turned, radians, + = right
    n_seen: int = 0                       # center points seen in this frame; the rest is remembered
    still: bool | None = None             # the picture did not change since the last frame: not moving
    edge_ahead: float | None = None       # distance to an edge line straight ahead (D47)
    edge_way: int = 0                     # the way to turn to stay off it: +1 right, -1 left
    turn: int = 0                         # the turn the car is in, from the line seen last: +1 right (D50)
    floor: tuple = (0.0, 0.0, 0.0)        # share of floor beyond the board: ahead, left, right (D54)
    lane_switch: bool = False             # the line seen jumped about a lane sideways (D59)
    extended: float = 0.0                 # length added to the dash line from an edge line (D64)
    lines: list = field(default_factory=list)   # dark thin strokes found this frame (D67, for drawing)
    line_map: np.ndarray | None = None          # edge-line points seen lately, moved with the car (D71)
    walls: list = field(default_factory=list)   # the corridor's walls: the edge lines left and right (D67)
    left_wall: np.ndarray | None = None
    right_wall: np.ndarray | None = None
    corridor_width: float | None = None
    floor_near: float = 0.0                  # floor on the way the car turns, very near (D67)
    border: np.ndarray | None = None         # where a known board ends, near the car (D68)
    # for drawing and debugging
    dashes: list[Blob] = field(default_factory=list)
    dash_blobs: list[Blob] = field(default_factory=list)   # every dash found this frame (chained or not)
    smeared: list = field(default_factory=list)            # dashed strokes smeared together by blur
    inferred: list = field(default_factory=list)   # edges guessed from the other edge and the dashes
    wall_fresh: tuple = (False, False)    # each edge line seen in this very frame (not remembered, not guessed)
    fake_lane: bool = False               # the two edge lines are not one road: no dash between them
    edges: list[np.ndarray] = field(default_factory=list)
    bev: np.ndarray | None = None
    mask: np.ndarray | None = None


class Perception:
    def __init__(self, camera: CameraModel, params: dict | None = None):
        p = params or {}
        self.cam = camera
        self.bev = camera.bev
        self.map_x, self.map_y = camera.bev_maps()
        # the bottom of the image is skipped: the car's purple LED lights it in dark rooms (D36)
        bottom = camera.height * (1.0 - p.get("ignore_bottom", 0.1))
        self.valid = (self.map_x >= 0) & (self.map_y >= 0) & \
                     (self.map_x < camera.width - 1) & (self.map_y < min(camera.height - 1, bottom))
        self.min_contrast = p.get("min_contrast", 22.0)
        self.min_dashes = p.get("min_dashes", 2)
        self.max_turn_deg = p.get("max_turn_deg", 30.0)
        self.use_outer_edge = bool(p.get("use_outer_edge", False))    # D47
        self.use_floor = bool(p.get("use_floor", False))              # D54
        self.floor_contrast = float(p.get("floor_contrast", 10.0))
        self.board_lab = None                                         # the board's color, learned on the track
        self.floor_seen = 0.0             # how often "floor" is seen beside the road while on it (D55)
        self.floor_ok = True              # the floor test is trusted on this board
        self.floor_check = p.get("floor_check", "any")   # "any": floor on any side counts; "both": both sides
        self._floor_raw = (0.0, 0.0, 0.0)
        self.lane_switch = float(p.get("lane_switch", 0.0))          # D59: share of a lane; 0 = off
        self.dash_surround = float(p.get("dash_surround", 0.0))      # D51
        self.edge_extend = bool(p.get("edge_extend", False))         # D64
        self.use_corridor = bool(p.get("use_corridor", False))       # D67: the road between its edge lines
        self.corridor_only = bool(p.get("corridor_only", False))
        # 24 Dec.: the dashed middle line first. A chain of dashes that starts next to the car is the
        # road's middle - the walls swap lines and make fake lanes; a fake lane (the strip beyond the
        # outer line, the island between two roads) has no dashes. 87% of a manual drive's frames had
        # two dashes or more. Only where there is no such chain: the walls' middle
        self.dash_first = bool(p.get("dash_first", False))
        self.lanes = None
        if p.get("lane_rules"):
            from .lanes import Lanes
            self.lanes = Lanes(p, self.bev)
        self.edge_follow = bool(p.get("edge_follow", False))       # without dashes: one edge line, half a road off
        self.edge_half = float(p.get("edge_half", 1.8))               # half a road (camera heights)
        self.edge_side_memory = bool(p.get("edge_side_memory", False))  # the side also from the last dashes (guessed wrong)
        self.last_mid = None                                          # the middle last seen from the dashes
        self.mid_age = 0.0
        self.dash_memory = float(p.get("dash_memory", 0.0))          # s: the dashed line remembered when out of view
        self.dash_near_x = float(p.get("dash_near_x", 1.4))   # the chain's first dash: this far to the side at most...
        self.dash_floor_gap = float(p.get("dash_floor_gap", 0.0))  # a dash at least this far from the floor (camera heights)
        self.dash_near_y = float(p.get("dash_near_y", 3.5))   # ...and this far ahead at most (camera heights)
        self.marker_dashes = bool(p.get("marker_dashes", False))      # dashes from a known board's marker
        self.dash_sides = bool(p.get("dash_sides", False))           # which edge a line is, by the dashes     # no corridor: no road (no dash line)
        self.corridor_threshold = float(p.get("corridor_threshold", 10.0))
        self.corridor_board = float(p.get("corridor_board", 30.0))    # Lab distance from the board's color
        self.board_spec = p.get("board")                              # D68: a known board (boards/*.yaml)
        self.board_ref = None                                         # ...its color, when learned
        self._color_board = bool(self.board_spec) and self.board_spec.get("kind") == "color"   # D70
        # D71: every edge-line point seen in the last map_keep frames, moved with the car - in a
        # U-turn the inside edge line leaves the picture while the car is still going round it
        self.map_keep = int(p.get("line_map_keep", 0))
        self._map = np.zeros((0, 3))                                  # x, y, frame seen
        self._frame = 0
        self.corridor = Corridor(default_width=float(p.get("corridor_width", 3.5)),
                                 keep_frames=int(p.get("corridor_keep", 12)),
                                 rear_axle=p.get("rear_axle", 1.125),
                                 wall_angle=float(p.get("wall_angle", 180.0)))
        self.corridor.order_by_wall = bool(p.get("mid_by_wall", False))
        self.corridor.check_pair = bool(p.get("pair_check", False))
        self.corridor.keep_tracked = bool(p.get("keep_tracked", False))
        self.corridor.local_sides = float(p.get("local_sides", 0.0))
        self.corridor.infer_after = int(p.get("infer_edge", -1))
        self.corridor.infer_reach = float(p.get("infer_reach", 7.0))
        self.corridor.orient_walls = bool(p.get("orient_walls", False))
        self.corridor.infer_min_len = float(p.get("infer_min_len", 0.0))
        self.corridor.flip_outside = bool(p.get("flip_outside", False))
        self.corridor.track_cross = bool(p.get("track_cross", False))
        self.floor_arc = bool(p.get("floor_arc", False))             # D64
        self.floor_arc_len = float(p.get("floor_arc_len", 2.5))      # how far along each way (camera heights)
        self.floor_arc_half = float(p.get("floor_arc_half", 0.8))    # half the width looked at
        self.floor_near_len = float(p.get("floor_near_len", 1.0))    # D67: the near check
        self.floor_lock = tuple(p.get("floor_lock", (0.2, 0.3)))     # the car's tightest turns (1/radius), left and right
        self.edge_extend_max = float(p.get("edge_extend_max", 6.0))
        self.use_motion_hint = bool(p.get("use_motion_hint", False))  # D48
        self.use_edge_guard = bool(p.get("use_edge_guard", False))    # D47
        self.guard_width = float(p.get("guard_width", 0.6))
        self.guard_agree = bool(p.get("guard_agree", True))
        self.turn = 0                     # direction of the turn the car is in or entering (+1 right)
        self.turn_frames = 0
        self.still_level = p.get("still_level", 1.0)     # gray levels: mean change of a small copy
        self.still_window = p.get("still_window", 0.5)   # seconds: compared with the picture this long ago
        from collections import deque
        self._smalls = deque()
        self._clock = 0.0
        # the edge-line backup is off by default: on the sample videos it was mostly wrong
        self.use_edges = p.get("use_edges", False)
        self.width_smoothing = p.get("width_smoothing", 0.1)
        # beyond this distance the bird's-eye view is too blurry to trust
        self.max_range = p.get("max_range", camera.bev.y_far - 2.0)
        self.road = RoadColor()
        self.tracker = CurveTracker(p.get("smoothing", 0.0), p.get("jump_frames", 3))
        rear_axle = p.get("rear_axle", 1.125)       # camera heights from the camera back to the rear axle
        self.odometry = DashOdometry(rear_axle=rear_axle)
        self.use_memory = bool(p.get("use_memory", True))
        self.memory = LineMemory(rear_axle=rear_axle, max_frames=int(p.get("memory_frames", 20)))
        self.prior: np.ndarray | None = None
        self.road_width: float | None = None
        self.period: float | None = None
        # the dash size of THIS track, learned while driving (like the road color, D19)
        self.dash_area: float | None = None
        self.dash_len: float | None = None

    def reset(self):
        self.road.reset()
        self.tracker.reset()
        self.odometry.reset()
        self.memory.reset()
        self.corridor.reset()
        self.board_ref = None
        self.prior = None
        self.road_width = None
        self.period = None
        self.dash_area = None
        self.dash_len = None

    def _update_line_map(self, curves, motion):
        self._frame += 1
        m = self._map
        if len(m) and motion is not None:
            m = np.column_stack([move_points(m[:, :2], motion[0], motion[1], self.corridor.rear_axle), m[:, 2]])
        new = [c for c in curves if c is not None and len(c) >= 2]
        if new:
            pts = np.vstack([_resample(np.asarray(c, float), 0.15) for c in new])
            m = np.vstack([m, np.column_stack([pts, np.full(len(pts), self._frame)])]) if len(m) else \
                np.column_stack([pts, np.full(len(pts), self._frame)])
        if len(m):
            keep = (self._frame - m[:, 2] < self.map_keep) & (np.hypot(m[:, 0], m[:, 1]) < 9.0)
            m = m[keep]
            # one point per 0.1 x 0.1 cell, the newest
            order = np.argsort(-m[:, 2])
            m = m[order]
            _, first = np.unique(np.round(m[:, :2] / 0.1).astype(np.int64), axis=0, return_index=True)
            m = m[np.sort(first)]
        self._map = m
        return m[:, :2] if len(m) else None

    def process(self, frame: np.ndarray, dt: float | None = None, hint=None) -> RoadView:
        if frame.shape[1] != self.cam.width or frame.shape[0] != self.cam.height:
            frame = cv2.resize(frame, (self.cam.width, self.cam.height))
        # steps 1-2: crop + undistort + bird's-eye view, in one lookup
        bev_img = cv2.remap(frame, self.map_x, self.map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
        if self.marker_dashes and self.board_spec:
            # a known board: dashes and lines come from its marker (below); the markings by road
            # color are not needed - skipping them saves a fifth of the frame's time (18 Dec.: on
            # the laptop the new dash finder took the car from 9.5 to 7 frames a second)
            mask, dashes, edges = None, [], []
        else:
            # step 3: markings mask
            mask, _ = markings_mask(bev_img, self.valid, self.road, self.bev, self.min_contrast)
            # step 4: blobs, sorted by shape
            blobs, labels = find_blobs(mask, self.bev)
            classify(blobs)
            dashes = [b for b in blobs if b.kind == "dash" and b.cy <= self.max_range]
            if self.dash_area is not None:   # only blobs the size of this track's dashes
                dashes = [b for b in dashes if self.dash_area / 3 <= b.area <= self.dash_area * 3
                          and b.length <= 2.0 * self.dash_len]
            if self.dash_surround > 0:       # a dash has road all round it, not the board's border (D51)
                dashes = [b for b in dashes if road_around(b, labels, mask, self.valid) >= self.dash_surround]
            edges = [edge_points(b, labels, self.bev) for b in blobs if b.kind == "edge" or b.maybe_edge]

        view = RoadView(dashes=[], edges=edges, bev=bev_img, mask=mask)
        view.dash_blobs = dashes
        # a known board (D68): its color says what is board, what is marker and where it ends.
        # With a board color (kind "color", D70) that is also all the floor guard knows: what is
        # not the board is "floor", whatever floor it is
        known = None
        if self.board_spec:
            spec = self.board_spec
            board_img = bev_img
            if spec.get("vignette", 0) > 0:
                # the lens makes the picture's sides darker (measured on both boards: 70-75% of the middle).
                # On the white board the shaded sides were taken for floor (27 Dec.): brighten them back,
                # for telling board from floor only
                if getattr(self, "_vgain", None) is None:
                    w2 = self.cam.width / 2.0
                    r2 = ((self.map_x - w2) / w2) ** 2 + ((self.map_y - self.cam.height / 2.0) / w2) ** 2
                    g = (1.0 + float(spec["vignette"]) * r2).astype(np.float32)
                    self._vgain = cv2.merge([g, g, g])
                board_img = np.clip(bev_img.astype(np.float32) * self._vgain, 0, 255).astype(np.uint8)
            if spec.get("kind") in ("learn", "color"):
                accept = color_class(spec)["accept"] if spec.get("kind") == "color" else None
                self.board_ref = learn_board(board_img, self.valid, self.bev, self.board_ref, accept=accept)
                spec = {**spec, "_ref": self.board_ref}
            known = board_masks(board_img, self.valid, self.bev, spec)
            if self.marker_dashes and known is not None:
                # the dashes from the marker drawn on the board, one point each, also where blur
                # smeared them together (18 Dec.)
                dashes, view.smeared = marker_dashes(known[1], self.bev, bev_img, max_y=self.max_range)
                view.dash_blobs = dashes
                if view.mask is None:
                    view.mask = known[1] * 255
        is_floor = None
        if self.use_floor and known is not None and self.board_spec.get("kind") == "color":
            is_floor = off_board(known[0], self.valid, self.bev)
        elif self.use_floor and self.board_lab is not None:
            lab = cv2.cvtColor(bev_img, cv2.COLOR_BGR2LAB).astype(np.float32)
            is_floor = floor_mask(lab, self.valid, self.board_lab, self.bev, self.floor_contrast)
        if is_floor is not None:
            fl = floor_ahead(is_floor, self.valid, self.bev)
            if self.floor_arc:
                # not "is the floor straight ahead" but "can the car still keep off it" (D64): the
                # floor on the way it is turning now, and on its tightest turns either way. Near the
                # board's border every turn has the floor straight ahead; the car is stopped only
                # when none of these ways is clear
                k_now = hint[1] / hint[0] if (hint is not None and hint[0] > 1e-4) else 0.0
                ra = self.memory.rear_axle
                # the way it turns now, and its tightest turn the same way (or the way the line turns)
                way = np.sign(k_now) if abs(k_now) > 0.03 else float(self.turn)
                ks = [k_now] + ([self.floor_lock[1]] if way > 0 else [-self.floor_lock[0]] if way < 0 else [])
                ways = [floor_on_arc(is_floor, self.valid, self.bev, k, ra, self.floor_arc_len, self.floor_arc_half)
                        for k in ks]
                fl = (min(ways), fl[1], fl[2])
                # and very near: the last line of defence when the corridor's walls are trusted (D67)
                view.floor_near = min(floor_on_arc(is_floor, self.valid, self.bev, k, ra, self.floor_near_len,
                                                   self.floor_arc_half) for k in ks)
            self._floor_raw = fl
            view.floor = fl if self.floor_ok else (0.0, 0.0, 0.0)
        # is the car standing still? (the whole picture, not only the line: works without a line)
        # Compared with the picture of about half a second ago, not the last frame: a car rolling
        # slowly on a plain board changes the picture very little from one frame to the next (D45)
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
        self._smalls.append((self._clock, small))
        self._clock += dt if dt else 0.05
        while len(self._smalls) > 2 and self._clock - self._smalls[1][0] >= self.still_window:
            self._smalls.popleft()
        t_old, old = self._smalls[0]
        if self._clock - t_old >= self.still_window * 0.8:
            view.still = float(np.mean(cv2.absdiff(small, old))) < self.still_level

        # step 5: center curve from dashes
        chain = validate_chain(chain_dashes(dashes, prior=self.prior, period_hint=self.period,
                                                max_turn_deg=self.max_turn_deg))
        if len(chain) >= self.min_dashes:
            pts = np.array([[d.cx, d.cy] for d in chain])
            view.center = smooth_curve(pts)
            view.dashes = chain
            view.source = "dashes"
            steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            self.period = float(np.median(steps))
            view.confidence = min(1.0, 0.4 + 0.15 * len(chain))
            # the board's own color, learned while the line is seen well (the car is on the road):
            # the floor beyond the border is told from it, and the road color may not drift onto
            # the floor when the car looks at it (D54)
            if self.use_floor and len(chain) >= 4 and self.road.lab is not None:
                self.board_lab = np.array(self.road.lab, np.float32) if self.board_lab is None else \
                    0.98 * self.board_lab + 0.02 * np.asarray(self.road.lab, np.float32)
                self.road.anchor, self.road.anchor_max = self.board_lab, self.floor_contrast
                # self-check (D55): on the road, with the line seen well, real floor beside the car is
                # rare (only where the track runs near the board's border). If it is seen so most
                # of the time, the board around the road is simply another color than the road (some
                # boards are): the floor test means nothing here and is switched off, and back on if
                # that changes
                seen_now = 1.0 if (max(self._floor_raw) if self.floor_check == "any" else
                                   min(self._floor_raw[1], self._floor_raw[2])) > 0.3 else 0.0
                self.floor_seen += 0.03 * (seen_now - self.floor_seen)
                # (a board known by its colors needs no such check: it says what is board, D70)
                self.floor_ok = self.floor_seen < 0.5 or self._color_board
            if len(chain) >= 4:            # a long, regular chain: learn the dash size from it
                a = float(np.median([d.area for d in chain]))
                ln = float(np.median([d.length for d in chain]))
                if self.dash_area is None:
                    self.dash_area, self.dash_len = a, ln
                else:
                    self.dash_area = 0.9 * self.dash_area + 0.1 * a
                    self.dash_len = 0.9 * self.dash_len + 0.1 * ln
            w = road_width_from(view.center, edges)
            if w is not None:
                self._update_width(w)
            if self.edge_extend:
                # beyond the last dash, the center line from an edge line beside the chain (D64)
                view.center, view.extended = extend_with_edges(view.center, edges, self.road_width or 3.5,
                                                               self.edge_extend_max)
        elif self.use_edges:
            # step 6: backup from edge lines
            curve, w = center_from_edges(edges, self.road_width)
            if w is not None:
                self._update_width(w)
            # sanity: a backup line must start near the car and not curl back on itself
            if curve is not None and len(curve) >= 2:
                start_far = np.hypot(*curve[0]) > 4.0
                bends_back = np.ptp(np.unwrap(np.arctan2(*np.diff(curve, axis=0).T))) > np.radians(120)
                if start_far or bends_back:
                    curve = None
            if curve is not None and len(curve) >= 2:
                view.center = curve
                view.source = "edges"
                view.confidence = 0.4 if w is not None else 0.25
            self.period = None

        # how far the car moved since the last frame, from how the dashes moved
        # (only dashes fully in view: a dash cut by the bottom of the image shifts its center)
        # and only near ones: with a camera this low, a small tilt (bumps, wobble) moves far dashes a lot
        whole = [d for d in chain if d.cy - d.length / 2 > self.bev.y_near + 0.15 and d.cy < 5.0]
        pts_now = np.array([[d.cx, d.cy] for d in whole]) if len(whole) >= 2 else None
        view.moved, view.turned = self.odometry.update(pts_now, dt)

        # step 5b: steady over time (no sudden jumps to other markings)
        view.center, view.confidence = self.tracker.update(view.center, view.confidence,
                                                           self.road_width)
        if view.center is None:
            view.source = "none"
            view.dashes = []
        seen = view.center
        view.n_seen = len(seen) if seen is not None else 0

        # step 5c: line memory - extend the line with what was seen before, or bridge a short loss
        if self.use_memory:
            if view.moved is not None:
                motion = (view.moved, view.turned)
            elif self.use_motion_hint and hint is not None:      # the car's own model (D48)
                motion = hint
            elif self.odometry.lost <= self.memory.max_frames and (self.odometry.d > 0 or seen is None):
                motion = (self.odometry.d, self.odometry.dth)      # the last motion measured
            else:
                motion = None
            # lane switch (D59): the line seen now lies about a lane away, sideways, from where the
            # line known so far (moved with the car) should be - the car crossed an edge line and
            # now sees the next lane's center line, or a line of another part of the board
            if self.lane_switch > 0 and seen is not None and self.memory.curve is not None:
                old = self.memory.curve
                if motion is not None:
                    old = move_points(old, motion[0], motion[1], self.memory.rear_axle)
                x_new, x_old = _x_at(seen, 2.0), _x_at(old, 2.0)
                lane = self.road_width or 3.7
                if x_new is not None and x_old is not None and abs(x_new - x_old) > self.lane_switch * lane:
                    view.lane_switch = True
            line, n_seen = self.memory.update(seen, motion)
            if seen is None and line is not None:
                view.center, view.source = line, "memory"
                view.confidence = 0.2 + 0.4 * self.memory.certainty()
            elif line is not None:
                view.center = line
            view.n_seen = n_seen

        # step 5d: in a tight turn without dashes, the outer edge line (D47)
        if self.use_outer_edge or self.use_edge_guard:
            if seen is not None:
                t = turn_of(view.center)                 # the line known ahead (seen + remembered)
                if t != 0:
                    self.turn, self.turn_frames = t, 0
                else:
                    self.turn_frames += 1
                    if self.turn_frames > 10:            # straight for a while: no turn
                        self.turn = 0
            elif self.turn != 0 and self.use_outer_edge:
                half = (self.road_width or 3.0) / 2
                remembered = view.center if view.source == "memory" else None
                line2, how = center_from_outer_edge(edges, self.turn, half, remembered)
                if line2 is not None:
                    view.center, view.source = line2, "outer edge"
                    view.n_seen = 0
                    view.confidence = 0.6
                    if self.use_memory:                  # the memory follows the edge's evidence
                        self.memory.curve, self.memory.unseen = line2, max(self.memory.unseen - 1, 0)

        view.turn = self.turn
        if self.use_edge_guard:
            view.edge_ahead, view.edge_way = edge_ahead(edges, self.guard_width, turn=self.turn,
                                                         agree=self.guard_agree)

        # step 7: the corridor between the edge lines (D67): its middle replaces the dash line
        if self.use_corridor:
            if view.moved is not None:
                cmotion = (view.moved, view.turned)
            else:
                cmotion = hint
            exclude = None
            if is_floor is not None:
                exclude = cv2.dilate(is_floor.astype(np.uint8), np.ones((5, 5), np.uint8))
            board = None
            ref = self.board_lab if self.board_lab is not None else self.road.lab
            if ref is not None:
                lab = cv2.cvtColor(bev_img, cv2.COLOR_BGR2LAB).astype(np.float32)
                board = (np.linalg.norm(lab - np.asarray(ref, np.float32), axis=2) < self.corridor_board).astype(np.uint8)
            if known is not None:
                region, marker, border = known
                curves = detect_lines(bev_img, self.valid, self.bev, line_mask=marker,
                                      order_step=float(self.board_spec.get("order_step", 0.6)),
                                      max_thickness=float(self.board_spec.get("max_thick", 0.3)),
                                      trace=bool(self.board_spec.get("trace", False)))
                view.border = border[(border[:, 1] < 6.0)] if len(border) else border
            else:
                curves = detect_lines(bev_img, self.valid, self.bev, self.corridor_threshold, exclude=exclude,
                                      board=board)
            if self.marker_dashes and dashes:
                # a "line" that runs through two dashes is the dashed middle line, smeared by
                # blur into a stroke - never an edge (18 Dec.: it was taken for the left edge)
                D = np.array([[b.cx, b.cy] for b in dashes], float)
                def through(c):
                    c = np.asarray(c, float)
                    d = np.min(np.linalg.norm(D[:, None, :] - c[None, :, :2], axis=2), axis=1)
                    return int((d < 0.9).sum()) >= 2         # edges are a half road (~1.7) from any dash
                curves = [c for c in curves if not through(c)]
            view.lines = curves
            if self.map_keep > 0:
                view.line_map = self._update_line_map(curves, cmotion)
            left, right = self.corridor.update(curves, cmotion,
                                               dashes=dashes if self.dash_sides else None)
            # the dashed line helps where only one wall is seen: it lies half a road from it
            fresh = [w for w, age in ((left, self.corridor.left_age), (right, self.corridor.right_age)) if age == 0 and w is not None
                     and not getattr(self.corridor, ("left" if w is left else "right") + "_inferred", False)]
            if len(fresh) == 1 and len(view.dashes) >= 3 and seen is not None:
                d = np.min(np.linalg.norm(seen[:, None, :] - fresh[0][None, :, :], axis=2), axis=1)
                half = float(np.median(d))
                if 1.0 < half < 3.0:
                    w = 2 * half
                    self.corridor.width = w if self.corridor.width is None else 0.95 * self.corridor.width + 0.05 * w
            view.walls = self.corridor.walls()
            view.left_wall, view.right_wall = self.corridor.left, self.corridor.right
            view.corridor_width = self.corridor.width
            view.fake_lane = self.corridor.fake
            view.outside = self.corridor.outside
            view.wall_fresh = (self.corridor.left_age == 0 and not self.corridor.left_inferred,
                               self.corridor.right_age == 0 and not self.corridor.right_inferred)
            view.inferred = [side for side in ("left", "right") if getattr(self.corridor, side + "_inferred", False)]
            mid = self.corridor.center()
            if mid is not None:
                view.center, view.source = mid, "corridor"
                view.confidence = 0.9 if (self.corridor.left_age == 0 or self.corridor.right_age == 0) else 0.6
                view.n_seen = len(mid)
            elif self.corridor_only:
                # no corridor: no road at all, rather than a line made of dashes. On the pink board
                # (17 December 2026) the dashes' line was the outer edge line seen across the road at
                # a corner, and the car turned full left after it, off the board
                view.center, view.source, view.confidence = None, "none", 0.0
            if (self.dash_first or self.lanes is not None) and dashes and self.dash_floor_gap > 0 \
                    and is_floor is not None and is_floor.any():
                # a dash lies half a road from the board's edge: a mark next to the floor (the outer line's
                # bits, the number written in the board's corner) is not one (24 Dec.: one 1.8 to the left,
                # by the edge, turned the car left in a right-hand corner and sent it at the edge)
                gap = cv2.distanceTransform((~is_floor.astype(bool)).astype(np.uint8), cv2.DIST_L2, 5)
                def far_from_floor(b):
                    col, row = self.bev.to_px(b.cx, b.cy)
                    r_, c_ = int(round(float(row))), int(round(float(col)))
                    if not (0 <= r_ < gap.shape[0] and 0 <= c_ < gap.shape[1]):
                        return True
                    return gap[r_, c_] >= self.dash_floor_gap * self.bev.px_per_unit
                dashes = [b for b in dashes if far_from_floor(b)]
            if self.dash_first and dashes:
                # its own chain, started only from a dash right by the car (the longest chain may be
                # another road's, farther off)
                near_chain = validate_chain(chain_dashes(dashes, prior=self.prior, period_hint=self.period,
                                                         max_turn_deg=self.max_turn_deg,
                                                         max_start_dist=self.dash_near_y))
                if len(near_chain) < 2:
                    # one dash is enough to know where the middle is and which way it runs (the low
                    # camera often sees only one or two near dashes: 24 Dec., a manual drive)
                    cand = [d for d in dashes if abs(d.cx) <= self.dash_near_x and d.cy <= self.dash_near_y]
                    if cand:
                        d0 = min(cand, key=lambda d: np.hypot(d.cx, d.cy))
                        u = np.array([np.sin(d0.angle), np.cos(d0.angle)])
                        if u[1] < 0:
                            u = -u
                        if u[1] > 0.3:              # running roughly ahead, not across the road
                            p0 = np.array([d0.cx, d0.cy])
                            seg = np.array([p0 + k * u for k in np.arange(-0.5, 2.51, 0.25)])
                            view.center, view.source, view.confidence = seg, "dashes", 0.8
                            view.dashes = [d0]
                elif len(near_chain) >= 2:
                    pts = np.array([[d.cx, d.cy] for d in near_chain], float)
                    if np.hypot(*pts[-1]) < np.hypot(*pts[0]):
                        pts = pts[::-1]
                    if abs(pts[0, 0]) <= self.dash_near_x and pts[0, 1] <= self.dash_near_y:
                        view.center = smooth_curve(pts) if len(pts) >= 3 else pts
                        view.source, view.confidence = "dashes", 0.95
                        view.dashes = near_chain
            if self.dash_first and view.source == "dashes" and view.center is not None:
                self.last_mid = np.asarray(view.center, float)[:, :2]       # where the middle was (for the side)
                self.mid_age = 0.0
            elif self.dash_first and self.dash_memory > 0 and self.last_mid is not None \
                    and self.mid_age + (dt or 0.08) <= self.dash_memory and cmotion is not None:
                # the dashes just went out of view (a bend, a moment of blur): the dashed line as last
                # seen, moved with the car, for a short while - not the walls' middle at once
                self.last_mid = move_points(self.last_mid, cmotion[0], cmotion[1], self.memory.rear_axle)
                self.mid_age += dt or 0.08
                ahead = self.last_mid[self.last_mid[:, 1] > 0.3]
                if len(ahead) >= 3:
                    view.center, view.source, view.confidence = ahead, "dash memory", 0.7
            if self.lanes is not None:
                # 24 Dec. 20:15, Yair's rules: the edges first, each one LEFT or RIGHT, only so far ahead,
                # nothing outside them, the dashes between them (racer/perception/lanes.py)
                r_ = self.lanes.update(curves, dashes, is_floor, cmotion)
                view.left_wall, view.right_wall = r_["left"], r_["right"]
                view.walls = [w for w in (r_["left"], r_["right"]) if w is not None]
                view.inferred = []
                view.line_map = None
                D_in = r_["dashes_in"]
                kept = [b for b in dashes if np.hypot(b.cx, b.cy) <= self.lanes.reach]
                view.dash_blobs = [kept[i] for i in r_["dash_idx"]] if len(kept) == len(D_in) else []
                view.dashes = []
                view.center, view.source = r_["center"], r_["source"]
                view.confidence = 0.9 if view.center is not None else 0.0
            elif self.edge_follow and view.source not in ("dashes", "dash memory"):
                # no dashes: follow ONE edge line, half a road from it (24 Dec.: the walls' middle made a
                # hook in the left S-bend and the car turned full right for 5 s, across the inner line)
                mid = self._edge_follow(curves, is_floor, cmotion)
                if mid is not None:
                    view.center, view.source, view.confidence = mid, "edge", 0.7

        if seen is not None and len(seen) >= 2:
            self.prior = seen
        else:
            self.prior = None
        if view.center is not None and len(view.center) >= 2:
            first = view.center[0]
            seg = np.linalg.norm(np.diff(view.center, axis=0), axis=1).sum()
            view.visible_length = float(np.hypot(first[0], first[1]) + seg)
        view.road_width = self.road_width
        return view

    def _edge_follow(self, curves, is_floor, motion):
        """The road's middle from one edge line: the nearest line beside the car, moved half a road to
        the road's side. The side: floor seen just beyond the line means the outer line (the road is on
        the other side); otherwise the side the dashes' middle was last seen on (moved with the car)."""
        if self.last_mid is not None and motion is not None:
            self.last_mid = move_points(self.last_mid, motion[0], motion[1], self.memory.rear_axle)
        best = None
        for c in curves or []:
            c = np.asarray(c, float)[:, :2]
            if len(c) < 4:
                continue
            if np.hypot(*c[-1]) < np.hypot(*c[0]):
                c = c[::-1]
            seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
            if seg.sum() < 1.0 or c[0, 1] > 3.0:
                continue
            x0 = _x_at(c, max(c[0, 1], 1.5))
            if x0 is None:
                x0 = c[0, 0]
            if best is None or abs(x0) < abs(best[1]):
                best = (c, x0)
        if best is None:
            return None
        c, x0 = best
        t = np.gradient(c, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
        n = np.stack([t[:, 1], -t[:, 0]], axis=1)          # to the right of the line's direction
        side = 0
        if is_floor is not None:
            votes = []
            for sgn in (1, -1):
                q = c + sgn * 0.5 * n
                col, row = self.bev.to_px(q[:, 0], q[:, 1])
                ok = (row >= 0) & (row < is_floor.shape[0]) & (col >= 0) & (col < is_floor.shape[1])
                if ok.sum() < 3:
                    votes.append(0.0)
                    continue
                votes.append(float(np.mean(is_floor[row[ok].astype(int), col[ok].astype(int)])))
            if max(votes) > 0.5 and min(votes) < 0.2:
                side = -1 if votes[0] > votes[1] else 1        # floor on the right: the road is to the left
        if side == 0 and self.edge_side_memory and self.last_mid is not None and len(self.last_mid) >= 2:
            m = self.last_mid[(self.last_mid[:, 1] > 0.5) & (self.last_mid[:, 1] < 4.0)]
            if len(m):
                d = np.min(np.linalg.norm(c[:, None, :] - m[None, :, :], axis=2), axis=0)
                k = int(np.argmin(np.abs(d - self.edge_half)))
                j = int(np.argmin(np.linalg.norm(c - m[k], axis=1)))
                side = 1 if np.dot(m[k] - c[j], n[j]) > 0 else -1
        if side == 0:
            return None
        return c + side * self.edge_half * n

    def _update_width(self, w: float):
        if self.road_width is None:
            self.road_width = w
        else:
            a = self.width_smoothing
            self.road_width = (1 - a) * self.road_width + a * w


def _x_at(curve, y: float):
    """The line's sideways position at distance y ahead (None if it does not reach there)."""
    if curve is None or len(curve) < 2:
        return None
    ys = curve[:, 1]
    if not (ys.min() <= y <= ys.max()):
        return None
    order = np.argsort(ys)
    return float(np.interp(y, ys[order], curve[order, 0]))


class CurveTracker:
    """Guards against sudden jumps of the center line between frames.

    Every frame stands on its own: the line shown is always this frame's line.
    A line far from the previous frame's line (a "jump", usually to another part of the
    track in view) is believed only if it persists for a few frames. Until then the
    frame reports no line; the controller keeps its last steering for a moment (FR-7.2).
    An old line is never shown again: the car has moved since.
    """

    def __init__(self, smoothing: float = 0.0, jump_frames: int = 3):
        self.alpha = 1.0 - smoothing      # weight of the new line (1.0 = no blending)
        self.jump_frames = jump_frames
        self.reset()

    def reset(self):
        self.curve = None
        self.pending = 0

    def update(self, curve, confidence, road_width):
        if curve is None or len(curve) < 2:
            self.curve, self.pending = None, 0
            return None, 0.0
        if self.curve is None:
            self.curve, self.pending = curve, 0
            return curve, confidence

        near = curve[np.hypot(curve[:, 0], curve[:, 1]) < 6.0]
        if len(near) < 2:
            near = curve[:10]
        d = np.min(np.linalg.norm(near[:, None, :] - self.curve[None, ::2, :], axis=2), axis=1)
        gap = float(np.median(d))
        gate = max(0.5, 0.2 * road_width) if road_width else 0.6

        if gap > gate:
            self.pending += 1
            if self.pending < self.jump_frames:
                return None, 0.0          # not convinced yet: show nothing
            self.curve, self.pending = curve, 0
            return curve, confidence
        if self.alpha < 1.0:
            idx = np.argmin(np.linalg.norm(curve[:, None, :] - self.curve[None, :, :], axis=2), axis=1)
            curve = smooth_curve(self.alpha * curve + (1 - self.alpha) * self.curve[idx])
        self.curve, self.pending = curve, 0
        return curve, confidence
