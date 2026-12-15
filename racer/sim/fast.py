"""Fast simulation mode: driving without pictures, for comparing many control methods.

A run in the full simulator renders every camera frame and runs the real perception on it:
about 1.5 s of computer time per second driven. Comparing control methods over hundreds of
runs needs something much faster, so this mode skips the pictures and models what perception
would report, from the true track, with the errors measured on the real perception:

- Geometry, exactly: the line is seen through the real camera model. Each dash is projected
  into the picture by the simulated camera (with its tilt error and wobble) and back onto the
  floor by the camera profile perception uses, so tilt errors distort it just as in the full
  simulator (far points move most). Only what is inside the picture, above the skipped LED
  rows and within the perception range, is seen; dashes are the points used, smoothed like
  the real line.
- Measured imperfections (tools/perception_check.py on the real boards): noise on each dash
  position, growing with distance; the found line ending early in some frames (on average
  about 2/3 of the line in view is found); now and then a frame without a line, or with a
  wrong dash chained on so the far part bends off.
- Odometry from the true motion, with noise; the same line memory (D39) as the real perception.

The control methods are then compared here, and the best ones checked in the full simulator.
"""
from __future__ import annotations

import numpy as np

from ..camera import CameraModel
from ..perception.centerline import smooth_curve
from ..perception.memory import LineMemory
from ..perception.perception import RoadView
from ..control.lap_map import make_controller


TICK = 0.01        # s: the loop checks for a new frame this often (physics runs finer inside)


class FastPerception:
    def __init__(self, cam: CameraModel, track, params: dict | None = None, seed: int = 0,
                 miss_rate: float = 0.03, short_rate: float = 0.5, noise: float = 0.03,
                 odo_noise: float = 0.05, wrong_rate: float = 0.05):
        p = params or {}
        self.cam = cam
        self.track = track
        self.rng = np.random.default_rng(seed + 99)
        self.max_range = float(p.get("max_range", 8.0))
        self.bottom = cam.height * (1.0 - p.get("ignore_bottom", 0.1))
        self.period = float(track.dash_len + track.gap_len)
        self.miss_rate, self.short_rate, self.noise, self.odo_noise = miss_rate, short_rate, noise, odo_noise
        self.wrong_rate = wrong_rate
        self.use_memory = bool(p.get("use_memory", True))
        self.use_motion_hint = bool(p.get("use_motion_hint", False))
        self.use_floor = bool(p.get("use_floor", False))
        g = np.arange(0.0, 1.0001, 0.125)
        self._floor_grid = {name: np.array([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * b) for a in g for b in g])
                            for name, (x0, x1, y0, y1) in
                            {"ahead": (-0.8, 0.8, 1.0, 3.5), "left": (-2.5, -0.8, 1.0, 4.5),
                             "right": (0.8, 2.5, 1.0, 4.5)}.items()}
        self.memory = LineMemory(rear_axle=p.get("rear_axle", 1.125), max_frames=int(p.get("memory_frames", 20)))
        self.road_width = None
        self.prev_pose = None
        from collections import deque
        self.poses = deque()
        self.last_motion = None
        self.lost_frames = 0
        self.use_corridor = bool((params or {}).get("use_corridor", False))
        self.wall_view = bool((params or {}).get("fast_wall_view", True))     # D70: only what the camera saw
        self.floor_arc = bool(p.get("floor_arc", False))
        self.floor_arc_len = float(p.get("floor_arc_len", 2.5))
        self.floor_lock = tuple(p.get("floor_lock", (0.2, 0.3)))
        self.rear_axle = float(p.get("rear_axle", 1.125))
        self.wall_keep = float((params or {}).get("corridor_keep", 12)) / 25.7
        self.wall_ahead = float((params or {}).get("fast_wall_ahead", 8.0))   # study only: how far the truth reaches

    def _walls(self, sim, pose, view, sim_cam=None):
        """The two edge lines near the car, as the corridor would report them: the parts the camera
        sees now (D70: not the whole truth - in a tight turn the walls leave the picture as in the
        full simulator), and the parts seen within the last corridor_keep frames, moved with the car
        (the corridor keeps them, D67)."""
        t = self.track
        cx, cy, h = pose
        f = np.array([np.cos(h), np.sin(h)])
        r = np.array([-f[1], f[0]])
        idx, _, _ = t.locate(np.array([[cx, cy]]))
        n = len(t.center)
        step = t.length / n
        ids = (idx[0] + np.arange(int(-1.5 / step), int(self.wall_ahead / step))) % n
        hl = t.half_left[ids] if t.half_left is not None else np.full(len(ids), t.road_width / 2)
        hr = t.half_right[ids] if t.half_right is not None else np.full(len(ids), t.road_width / 2)
        if not hasattr(self, "_wall_seen"):
            self._wall_seen = {1.0: np.full(n, -np.inf), -1.0: np.full(n, -np.inf)}
        now = sim.frame_time
        walls = []
        known = np.zeros(len(ids), bool)
        for sign, half in ((1.0, hl), (-1.0, hr)):
            world = t.center[ids] + sign * t.normal[ids] * half[:, None]
            pts = world - np.array([cx, cy])
            w = np.column_stack([pts @ r, pts @ f])
            if sim_cam is not None and self.wall_view:
                u, v, ok = sim_cam.ground_to_image(w[:, 0], w[:, 1])
                vis = ok & (u >= 0) & (u < self.cam.width) & (v >= 0) & (v < self.bottom) & (w[:, 1] <= 9.0)
                self._wall_seen[sign][ids[vis]] = now
                keep = (now - self._wall_seen[sign][ids]) <= self.wall_keep
            else:
                keep = np.ones(len(w), bool)
            known |= keep
            w = w[keep][::3]
            walls.append(w[(w[:, 1] > -1.5) & (w[:, 1] < self.wall_ahead)])
        # which is on the left: the one with the smaller x near the car
        walls.sort(key=lambda w: float(w[np.argmin(np.abs(w[:, 1] - 1.0)), 0]) if len(w) else 0.0)
        view.walls = [w for w in walls if len(w) >= 2]
        if len(walls) == 2:
            view.left_wall, view.right_wall = walls
        # the corridor's middle where a wall is known (Perception: the middle replaces the dash line,
        # also where no dash is in view, D67)
        mid = t.center[ids][known] - np.array([cx, cy])
        mid = np.column_stack([mid @ r, mid @ f])
        mid = mid[(mid[:, 1] > -0.5) & (np.hypot(mid[:, 0], mid[:, 1]) < self.wall_ahead)][::4]
        if len(mid) >= 3:
            # (no polynomial fit here: the corridor's middle follows any shape, U-turns and S's too)
            d = np.hypot(mid[:, 0], mid[:, 1])
            mid = mid + self.rng.normal(0, 1, mid.shape) * (self.noise * (1 + d / 3))[:, None]
            if len(mid) >= 5:
                k = np.ones(3) / 3
                mid = np.column_stack([np.convolve(np.pad(mid[:, 0], 1, mode="edge"), k, "valid"),
                                       np.convolve(np.pad(mid[:, 1], 1, mode="edge"), k, "valid")])
            view.center, view.confidence = mid, 0.9
            view.visible_length = float(np.hypot(*view.center[0]) +
                                        np.linalg.norm(np.diff(view.center, axis=0), axis=1).sum())
        if view.center is not None:
            view.source = "corridor"

    def process(self, sim, hint=None) -> RoadView:
        """What perception would report for the frame the simulator just delivered (sim.read())."""
        pose, sim_cam = sim.frame_pose, sim.frame_camera
        view = RoadView()
        seen = self._line(sim, pose, sim_cam)
        if seen is not None:
            view.center, view.source, view.confidence = seen, "dashes", 1.0
            w = self.track.road_width * (1 + self.rng.normal(0, 0.05))
            self.road_width = w if self.road_width is None else 0.9 * self.road_width + 0.1 * w
        view.n_seen = len(seen) if seen is not None else 0
        # odometry: the true motion between the two frames, with noise (needs dashes in view)
        moved = turned = None
        if self.prev_pose is not None and seen is not None and self.rng.random() > 0.05:
            moved, turned = self._motion(self.prev_pose, pose)
            moved *= 1 + self.rng.normal(0, self.odo_noise)
            turned += self.rng.normal(0, 0.004)
            self.last_motion, self.lost_frames = (moved, turned), 0
        else:
            self.lost_frames += 1
        # standing still: the picture has not changed in about half a second (as Perception, D45)
        self.poses.append((sim.frame_time, pose))
        while len(self.poses) > 2 and sim.frame_time - self.poses[1][0] >= 0.5:
            self.poses.popleft()
        t_old, old = self.poses[0]
        if sim.frame_time - t_old >= 0.4:
            view.still = bool(np.hypot(pose[0] - old[0], pose[1] - old[1]) < 0.01 and abs(pose[2] - old[2]) < 0.003)
        self.prev_pose = pose
        view.moved, view.turned = moved, turned
        if self.use_memory:
            if moved is not None:
                motion = (moved, turned)
            elif self.use_motion_hint and hint is not None:      # the car's own model (D48)
                motion = hint
            elif self.last_motion is not None and self.lost_frames <= self.memory.max_frames:
                motion = self.last_motion
            else:
                motion = None
            line, n_seen = self.memory.update(seen, motion)
            if seen is None and line is not None:
                view.center, view.source = line, "memory"
                view.confidence = 0.2 + 0.4 * self.memory.certainty()
            elif line is not None:
                view.center = line
            view.n_seen = n_seen
        if view.center is not None and len(view.center) >= 2:
            first = view.center[0]
            view.visible_length = float(np.hypot(*first) + np.linalg.norm(np.diff(view.center, axis=0), axis=1).sum())
        view.road_width = self.road_width
        if self.use_corridor:                  # the corridor's walls, from the truth (D67)
            self._walls(sim, pose, view, sim_cam)
        if self.use_floor:                     # the floor beyond the board, from the truth (D55)
            cx, cy, h = pose
            f = np.array([np.cos(h), np.sin(h)])
            r = np.array([-f[1], f[0]])
            share = {k: float(1.0 - self.track.on_board(np.array([cx, cy]) + g[:, :1] * r + g[:, 1:] * f).mean())
                     for k, g in self._floor_grid.items()}
            view.floor = (share["ahead"], share["left"], share["right"])
            if self.floor_arc:
                # as Perception (D64, D70): the floor along the way the car turns now and its tightest
                # turn that way, only where the camera sees the floor, and very near
                k_now = hint[1] / hint[0] if (hint is not None and hint[0] > 1e-4) else 0.0
                way = np.sign(k_now) if abs(k_now) > 0.03 else self._turn_ahead(sim, pose)
                ks = [k_now] + ([self.floor_lock[1]] if way > 0 else [-self.floor_lock[0]] if way < 0 else [])
                ahead = min(self._arc_floor(pose, sim_cam, k, self.floor_arc_len) for k in ks)
                view.floor = (ahead, share["left"], share["right"])
                view.floor_near = min(self._arc_floor(pose, sim_cam, k, 1.0) for k in ks)
            view.border = self._border(pose, sim_cam)
        return view

    def _turn_ahead(self, sim, pose) -> float:
        """Which way the line ahead turns (+1 right), as Perception's turn readout."""
        c = sim.true_center(pose, max_dist=4.0)
        if len(c) < 10:
            return 0.0
        a = np.arctan2(c[-1, 0] - c[len(c) // 2, 0], c[-1, 1] - c[len(c) // 2, 1]) - \
            np.arctan2(c[len(c) // 2, 0] - c[0, 0], c[len(c) // 2, 1] - c[0, 1])
        return float(np.sign(a)) if abs(a) > np.radians(15) else 0.0

    def _visible(self, sim_cam, X, Y):
        u, v, ok = sim_cam.ground_to_image(X, Y)
        return ok & (u >= 0) & (u < self.cam.width) & (v >= 0) & (v < self.bottom) & (Y >= self.cam.bev.y_near)

    def _arc_floor(self, pose, sim_cam, kappa, length, half=0.65) -> float:
        """Share of floor (off the board) along an arc, as markings.floor_on_arc, from the truth."""
        ra = self.rear_axle
        s = np.arange(0.0, length + self.cam.bev.y_near + 1e-9, 0.1)
        if abs(kappa) < 1e-4:
            hx, hy, hh = np.zeros_like(s), s, np.zeros_like(s)
        else:
            hh = kappa * s
            hx, hy = (1 - np.cos(hh)) / kappa, np.sin(hh) / kappa
        ax, ay = hx + ra * np.sin(hh), hy - ra + ra * np.cos(hh)
        offs = np.linspace(-half, half, 9)
        X = (ax[:, None] + np.cos(hh)[:, None] * offs[None, :]).ravel()
        Y = (ay[:, None] - np.sin(hh)[:, None] * offs[None, :]).ravel()
        vis = self._visible(sim_cam, X, Y)
        if vis.sum() < 20:
            return 0.0
        cx, cy, h = pose
        f = np.array([np.cos(h), np.sin(h)])
        r = np.array([-f[1], f[0]])
        world = np.array([cx, cy]) + X[vis, None] * r + Y[vis, None] * f
        return float(1.0 - self.track.on_board(world).mean())

    def _border(self, pose, sim_cam):
        """The board's own edge where the camera sees it, within 6 ahead (Perception's view.border)."""
        t = self.track
        if not hasattr(self, "_edge"):
            lo = np.asarray(t.origin, float)
            hi = np.asarray(t.canvas_size, float) - lo
            e = []
            for a in np.arange(lo[0], hi[0], 0.2):
                e += [(a, lo[1]), (a, hi[1])]
            for b in np.arange(lo[1], hi[1], 0.2):
                e += [(lo[0], b), (hi[0], b)]
            self._edge = np.array(e)
        cx, cy, h = pose
        f = np.array([np.cos(h), np.sin(h)])
        r = np.array([-f[1], f[0]])
        rel = self._edge - np.array([cx, cy])
        X, Y = rel @ r, rel @ f
        near = (Y > 0) & (Y < 6.0) & (np.abs(X) < 6.0)
        X, Y = X[near], Y[near]
        vis = self._visible(sim_cam, X, Y) if len(X) else np.zeros(0, bool)
        return np.column_stack([X[vis], Y[vis]]) if vis.any() else np.zeros((0, 2))

    def _line(self, sim, pose, sim_cam):
        if self.rng.random() < self.miss_rate:
            return None
        truth = sim.true_center(pose, max_dist=self.max_range + 4)
        # dash centers along the line: one every period (the phase moves with the car)
        seg = np.linalg.norm(np.diff(truth, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        idx, _, s_car = self.track.locate(np.array(pose[:2])[None])
        phase = (-s_car[0]) % self.period
        ds = np.arange(phase, s[-1], self.period)
        if len(ds) < 2:
            return None
        pts = np.column_stack([np.interp(ds, s, truth[:, 0]), np.interp(ds, s, truth[:, 1])])
        # through the real camera (with its errors) into the picture...
        u, v, ok = sim_cam.ground_to_image(pts[:, 0], pts[:, 1])
        inside = ok & (u >= 0) & (u < self.cam.width) & (v >= 0) & (v < self.bottom)
        # ...and back to the floor with the camera profile perception uses
        X, Y, ok2 = self.cam.image_to_ground(np.where(inside, u, self.cam.cx), np.where(inside, v, self.cam.height - 1))
        seen = inside & ok2 & (Y <= self.max_range) & (Y >= self.cam.bev.y_near)
        # the chain starts at the first dash in view and stops at the first gap
        if not seen.any():
            return None
        first = int(np.argmax(seen))
        last = first + (int(np.argmin(seen[first:])) if not seen[first:].all() else len(seen) - first)
        pts = np.column_stack([X[first:last], Y[first:last]])
        if len(pts) >= 3 and self.rng.random() < self.short_rate:      # the chain ended early
            keep = max(2, int(np.ceil(len(pts) * self.rng.uniform(0.4, 1.0))))
            pts = pts[:keep]
        if len(pts) < 2:
            return None
        if len(pts) >= 4 and self.rng.random() < self.wrong_rate:
            # a wrong dash chained on: the far part bends off (measured: 5-12% of frames wrong, far)
            j = int(self.rng.integers(len(pts) // 2, len(pts) - 1))
            a = np.radians(self.rng.uniform(15, 40)) * self.rng.choice([-1, 1])
            rel = pts[j:] - pts[j]
            c, s_ = np.cos(a), np.sin(a)
            pts[j:] = pts[j] + rel @ np.array([[c, s_], [-s_, c]])
        d = np.hypot(pts[:, 0], pts[:, 1])
        pts = pts + self.rng.normal(0, 1, pts.shape) * (self.noise * (1 + d / 3))[:, None]
        return smooth_curve(pts)

    @staticmethod
    def _motion(a, b):
        """Forward distance and turn (+ right) from camera pose a to b, about the rear axle."""
        (xa, ya, ha), (xb, yb, hb) = a, b
        d = np.hypot(xb - xa, yb - ya)
        dth = (hb - ha + np.pi) % (2 * np.pi) - np.pi
        return float(d), float(dth)


def run_fast(cfg: dict, track, seed: int = 0, duration: float = 30.0, params: dict | None = None,
             start: dict | None = None, perception_params: dict | None = None, randomize: bool = True) -> dict:
    """One run in fast mode. Same controller, car and camera errors as run_sim; no pictures.

    start: optional starting situation, e.g. {"index": 120, "offset": 1.2, "heading_deg": 30}
           (offset to the right of the line in camera heights, heading turned to the right),
           for testing how the car returns to the track.
    """
    from ..control.controller import ControlParams, Controller
    from ..pipeline import _resolve
    from .simulator import CarParams, Effects, Simulator, draw_car

    sim_cfg = cfg.get("sim", {})
    fps = sim_cfg.get("fps")
    cam = CameraModel.load(_resolve(sim_cfg.get("camera_profile", "profiles/car_1280.yaml")))
    rng = np.random.default_rng(seed + 7)
    if randomize:
        car, fx = draw_car(sim_cfg, rng), Effects.random(rng)
        cam_err = (float(rng.normal(0, 0.5)), float(rng.normal(0, 0.5)))
    else:
        car, fx, cam_err = CarParams.from_dict(sim_cfg.get("car")), Effects(), (0.0, 0.0)
    sim = Simulator(track, cam, car, fx, fps=fps, seed=seed, camera_error=cam_err, render=False)
    if start:
        sim.reset(int(start.get("index", 0)) % len(track.center), float(start.get("offset", 0.0)))
        sim.turn(np.radians(start.get("heading_deg", 0.0)))
    per = FastPerception(cam, track, {**cfg.get("perception", {}), **(perception_params or {})}, seed=seed)
    ctrl = make_controller(params if params is not None else cfg.get("control"))
    tick = TICK
    last = None
    back_at = None                      # for start scenarios: when the car was back on the track
    while sim.t < duration:
        sim.read()
        if sim.frame_is_new:            # like the real loop: decide when a new frame arrives
            # time between the frames' capture (the stream's own timestamps), not their arrival:
            # arrival times jitter with the WiFi, and speed is measured over this interval
            dt = sim.frame_time - last if last is not None else 1.0 / sim.fps
            last = sim.frame_time
            view = per.process(sim, hint=ctrl.motion_hint(dt))
            cmd = ctrl.step(view, max(dt, 1e-3))
            sim.send(cmd.wheel, cmd.speed)
        sim.advance(tick)
        if start and back_at is None and not sim._off and _on_line(sim):
            back_at = sim.t
        if sim.lost:
            break
    out = sim.summary()
    out["track"] = track.name
    if start:
        out["back_at"] = None if back_at is None else round(back_at, 2)
    return out


def _on_line(sim) -> bool:
    """Back on the track: all wheels inside, near the line, heading along it."""
    cx, cy, h = sim.camera_pose()
    idx, off, _ = sim.track.locate(np.array([[cx, cy]]))
    t = sim.track.tangent[idx[0]]
    dh = abs((np.arctan2(t[1], t[0]) - h + np.pi) % (2 * np.pi) - np.pi)
    return abs(off[0]) < 0.5 and dh < np.radians(20)
