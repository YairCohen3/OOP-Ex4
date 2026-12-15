"""The mapping lap (D72): lap 1 maps the road, from lap 2 the car drives a line worked out on the map.

The camera sees too little of a U-turn to take it well (D71): when the second half of the turn comes
into view it is too late to have come in wide. So the first lap is driven as before (the corridor,
slowly), and meanwhile the road's middle is put together into a map; once the car is back where it
started, the map is closed into a loop and the corner-hugging line is worked out on all of it at
once - every turn known in advance. From then on the car only needs to know where on the map it is.

Map: the middle line by its own arc length s - its heading theta(s), so a few centimeters of drift in
the car's dead reckoning only bend the map a little and never tear it. Pieces of the middle seen
1-2.5 camera heights ahead are laid down in the car's dead-reckoned frame and the line is extended
from them. The lap is closed by matching the bends of the road just driven against the first few
camera heights of the map (the car has come round when they repeat); the small heading and position
errors left are spread over the lap.

Where am I: s grows with the distance driven; it is corrected by matching the bend of the middle
seen ahead to the map's bends around s; how far beside the middle the car is and how it is turned to
it are read from the middle seen right in front of the car, every frame.

Driving: the race line ahead (from the map, put into the car's frame by the above) is handed to the
usual controller as the line to follow, with its own speed limits. The floor and border guards stay.
"""
from __future__ import annotations

import numpy as np

from .controller import Command, ControlParams, Controller


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _resample(curve: np.ndarray, spacing: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < spacing:
        return curve
    t = np.arange(0.0, s[-1] + 1e-9, spacing)
    return np.column_stack([np.interp(t, s, curve[:, 0]), np.interp(t, s, curve[:, 1])])


class LoopMap:
    """The road's middle around the loop (closed): points every `step`, heading, curvature, and the
    race line (sideways offset from the middle, + right) with the share of the car's turn it needs."""

    def __init__(self, center: np.ndarray, width: float, step: float = 0.25):
        self.step = step
        self.center = center
        self.n = len(center)
        self.length = self.n * step
        d = np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0)
        self.heading = np.arctan2(d[:, 0], d[:, 1])        # 0 = +y, + toward +x (as the car's frame)
        t = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
        self.tangent = t
        self.normal = np.column_stack([t[:, 1], -t[:, 0]])   # to the right of travel
        self.width = width
        self.offset = np.zeros(self.n)
        self.race = center.copy()
        self.need = np.zeros(self.n)

    def idx(self, s: float) -> int:
        return int(round(s / self.step)) % self.n

    def heading_change(self, s0: float, s1: float) -> float:
        i0, i1 = self.idx(s0), self.idx(s1)
        k = int(round((s1 - s0) / self.step))
        ids = (i0 + np.arange(k + 1)) % self.n
        h = np.unwrap(self.heading[ids])
        return float(h[-1] - h[0])

    def plan(self, car_half: float, margin: float, k_left: float, k_right: float, aim: float = 0.6,
             knot: float = 1.0, max_nfev: int = 200):
        """The corner-hugging line on the whole loop (as planner.plan_race, closed)."""
        from scipy.optimize import least_squares

        N = self.n
        b = max(self.width / 2 - car_half - margin, 0.05)
        M = max(int(self.length / knot), 8)
        xk = np.arange(M) * N / M

        def offs(w):
            return np.interp(np.arange(N), np.r_[xk, N], np.r_[w, w[:1]])

        def kappa(P, w=4):
            a, c = np.roll(P, w, 0), np.roll(P, -w, 0)
            h1 = np.arctan2((P - a)[:, 0], (P - a)[:, 1])
            h2 = np.arctan2((c - P)[:, 0], (c - P)[:, 1])
            ds = (np.linalg.norm(P - a, axis=1) + np.linalg.norm(c - P, axis=1)) / 2
            return _wrap(h2 - h1) / np.maximum(ds, 1e-6)                    # + = right

        def res(w):
            P = self.center + self.normal * offs(w)[:, None]
            k = kappa(P)
            share = np.abs(k) / np.where(k >= 0, k_right, k_left)
            return np.r_[np.maximum(share - aim, 0) * 4.0, 0.05 * share, 0.02 * w]

        r = least_squares(res, np.zeros(M), bounds=(-b, b), max_nfev=max_nfev, diff_step=1e-3)
        self.offset = offs(r.x)
        self.race = self.center + self.normal * self.offset[:, None]
        k = kappa(self.race)
        self.need = np.abs(k) / np.where(k >= 0, k_right, k_left)
        self.race_k = k
        return float(self.need.max())


class Mapper:
    """Lap 1: lays the middle seen ahead down in the dead-reckoned frame and closes the loop."""

    def __init__(self, step: float = 0.25, near: float = 0.8, far: float = 2.5, match: float = 8.0,
                 min_lap: float = 30.0, close_tol: float = 0.12):
        self.step, self.near, self.far, self.match, self.min_lap = step, near, far, match, min_lap
        self.close_tol = close_tol
        self.close_err = None
        self.line = np.zeros((0, 2))            # the middle so far, dead-reckoned frame, every `step`
        self.acc = np.zeros((0, 2))             # each point is the weighted mean of every sight of it
        self.wsum = np.zeros(0)
        self.widths = []

    def add(self, center_car: np.ndarray, pose, width=None):
        """center_car: the middle seen (camera frame), pose: (x, y, heading) of the camera when the
        picture was taken (dead reckoning)."""
        if center_car is None or len(center_car) < 3:
            return
        c = np.asarray(center_car, float)
        d = np.hypot(c[:, 0], c[:, 1])
        c = c[(d >= self.near) & (d <= self.far)]
        if len(c) < 3:
            return
        x, y, h = pose
        f = np.array([np.sin(h), np.cos(h)])
        r = np.array([np.cos(h), -np.sin(h)])
        w = np.array([x, y]) + c[:, :1] * r + c[:, 1:2] * f
        w = _resample(w, self.step)
        # near is seen best: weight by distance
        wd = np.hypot(*(w - np.array([x, y])).T)
        wt = 1.0 / np.maximum(wd, 0.6) ** 2
        if len(self.line) == 0:
            self.line = w
            self.acc = w * wt[:, None]
            self.wsum = wt.copy()
        else:
            # every place is seen several times as the car comes near: average the sights
            t0 = max(0, len(self.line) - int(4.0 / self.step))
            T = self.line[t0:]
            d2 = ((w[:, None, :] - T[None, :, :]) ** 2).sum(-1)
            j = np.argmin(d2, axis=1)
            ok = d2[np.arange(len(w)), j] < 0.4 ** 2
            if ok.any():
                np.add.at(self.acc, t0 + j[ok], w[ok] * wt[ok, None])
                np.add.at(self.wsum, t0 + j[ok], wt[ok])
                self.line[t0:] = self.acc[t0:] / self.wsum[t0:, None]
            end = self.line[-1]
            dirn = self.line[-1] - self.line[-min(4, len(self.line))]
            if np.linalg.norm(dirn) < 1e-6:
                dirn = f
            dirn = dirn / (np.linalg.norm(dirn) + 1e-9)
            ahead = (w - end) @ dirn
            new = w[ahead > self.step * 0.6]
            if len(new):
                # join smoothly: from the end of the line to the first new point
                pts = np.vstack([self.line[-1:], new])
                add = _resample(pts, self.step)[1:]
                if len(add):
                    aw = 1.0 / np.maximum(np.hypot(*(add - np.array([x, y])).T), 0.6) ** 2
                    self.line = np.vstack([self.line, add])
                    self.acc = np.vstack([self.acc, add * aw[:, None]])
                    self.wsum = np.concatenate([self.wsum, aw])
        if width is not None and 2.0 < width < 6.0:
            self.widths.append(float(width))

    def headings(self, smooth: int = 7):
        """The line's heading at each step (smoothed over `smooth` points: the pieces laid down
        frame by frame do not join perfectly)."""
        line = self.line
        if smooth > 1 and len(line) > smooth:
            ker = np.ones(smooth) / smooth
            pad = smooth // 2
            line = np.column_stack([np.convolve(np.pad(line[:, i], pad, mode="edge"), ker, "valid")
                                    for i in range(2)])
        d = np.diff(line, axis=0)
        return np.unwrap(np.arctan2(d[:, 0], d[:, 1]))

    def try_close(self):
        """The lap length, once the road's bends since the start repeat; else None."""
        L_now = len(self.line) * self.step
        if L_now < self.min_lap + self.match + 2.0:
            return None
        h = self.headings()
        m = int(self.match / self.step)
        ref = h[:m] - h[0]
        best, best_i = None, None
        for i in range(int(self.min_lap / self.step), len(h) - m):
            turn = h[i] - h[0]
            if abs(abs(turn) - 2 * np.pi) > 0.8:
                continue
            # the same bends again: the heading profile over the next `match`, from where it starts
            e = float(np.sqrt(np.mean((h[i:i + m] - h[i] - ref) ** 2)))
            if best is None or e < best:
                best, best_i = e, i
        self.close_err = best
        if best is None or best > self.close_tol:
            return None
        return best_i * self.step

    def build(self, lap: float, width_default: float) -> LoopMap:
        """The closed map: heading drift and the gap at the closing point spread over the lap."""
        n = int(round(lap / self.step))
        pts = self.line[:n + 1]
        # smooth first: the line is laid down piece by piece, and its wiggles would add length
        sm = 3
        ker = np.ones(sm) / sm
        pts = np.column_stack([np.convolve(np.pad(pts[:, i], sm // 2, mode="edge"), ker, "valid") for i in range(2)])
        pts = _resample(pts, self.step)
        d = np.diff(pts, axis=0)
        h = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
        turn = h[-1] - h[0]
        target = np.sign(turn) * 2 * np.pi
        self.k_gain = float(np.clip(target / turn, 0.8, 1.25)) if abs(turn) > 1e-6 else 1.0
        # the wheel's curvature is a little off: the error grows with the turning, so spread it
        # by turning (half), and by distance (half: slow drift)
        dh = np.diff(h)
        a = np.abs(dh).sum()
        share = 0.5 * np.r_[0.0, np.cumsum(np.abs(dh))] / max(a, 1e-9) + 0.5 * np.arange(len(h)) / max(len(h) - 1, 1)
        h = h - (turn - target) * share
        seg = np.linalg.norm(d, axis=1)
        xy = np.vstack([[0.0, 0.0], np.cumsum(np.column_stack([np.sin(h), np.cos(h)]) * seg[:, None], axis=0)])
        gap = xy[-1] - xy[0]
        xy = xy - gap[None, :] * (np.arange(len(xy)) / (len(xy) - 1))[:, None]
        xy = xy[:-1] + pts[0]
        # smooth a little, as a loop
        k = 3
        ker = np.ones(k) / k
        xs = np.convolve(np.r_[xy[-k:, 0], xy[:, 0], xy[:k, 0]], ker, "same")[k:-k]
        ys = np.convolve(np.r_[xy[-k:, 1], xy[:, 1], xy[:k, 1]], ker, "same")[k:-k]
        loop = _resample(np.vstack([np.column_stack([xs, ys]), [[xs[0], ys[0]]]]), self.step)[:-1]
        width = float(np.median(self.widths)) if self.widths else width_default
        return LoopMap(loop, width, self.step)


class LapController:
    """Lap 1 with the usual controller (mapping), then the race line from the map (D72)."""

    def __init__(self, p: ControlParams):
        self.p = p
        self.base = Controller(p)
        race = dict(vars(p))
        race.update(use_planner=False, steering=p.map_steering, speed_mode="profile", slow_by_wheel=False,
                    max_speed=p.map_max_speed, min_speed=p.map_min_speed, lookahead_base=p.map_lookahead,
                    lookahead_time=p.map_lookahead_time,
                    latency=p.map_latency if p.map_path == "map" else p.latency)
        self.racer = Controller(ControlParams(**race))
        self.racer.kmax = self.base.kmax
        self.mapper = Mapper(min_lap=p.map_min_lap)
        self.map: LoopMap | None = None
        self.pose = np.zeros(3)                 # dead reckoning: camera x, y, heading
        self.history = []                       # (time, pose) for the video's delay
        self.t = 0.0
        self.k_gain = 1.0
        self.stop_time = self.recover_ok = 0.0
        self.s = 0.0                            # where on the map (arc length of the middle)
        self.phase = "mapping"
        self.lap_len = None
        self.last_view = None
        self.odo_cam = self.odo_cmd = 0.0       # distance by the camera / by the throttle (scale)

    # the rest of the program talks to it as to a Controller
    def __getattr__(self, name):
        return getattr(self.base if self.phase == "mapping" else self.racer, name)

    def motion_hint(self, dt):
        return (self.base if self.phase == "mapping" else self.racer).motion_hint(dt)

    def reset(self):
        self.base.reset()
        self.racer.reset()

    def _move(self, ctrl: Controller, dt: float):
        """Dead reckoning by the car's own commands: the speed the throttle gives (with the motor's
        lag) and the curvature of the wheel (rear axle turns; the camera point follows)."""
        v = ctrl.v_est if getattr(ctrl, "v_est", None) else 0.0
        if ctrl.speed < 0:
            v = 0.0
        d = v * dt
        # the throttle's speed is uncertain at a crawl (a little dead zone changes it a lot): scale
        # it by what the camera measured moving over the same frames, when it measured anything
        moved = getattr(self.last_view, "moved", None) if self.last_view is not None else None
        if moved is not None and d > 1e-3 and 0.2 < moved / d < 3.0:
            self.odo_cam += moved
            self.odo_cmd += d
        if self.odo_cmd > 3.0:
            d *= float(np.clip(self.odo_cam / self.odo_cmd, 0.5, 2.0))
        k = ctrl._kappa_of(ctrl.wheel) * self.k_gain
        x, y, h = self.pose
        ra = self.p.rear_axle
        # rear axle position, move it on the arc, camera = rear + ra ahead
        rx, ry = x - ra * np.sin(h), y - ra * np.cos(h)
        if abs(k) < 1e-6:
            rx, ry = rx + d * np.sin(h), ry + d * np.cos(h)
        else:
            dh = d * k
            rx += (np.cos(h) - np.cos(h + dh)) / k
            ry += (np.sin(h + dh) - np.sin(h)) / k
            h = h + dh
        self.pose = np.array([rx + ra * np.sin(h), ry + ra * np.cos(h), h])
        return d

    def _pose_at(self, t):
        for tt, pz in reversed(self.history):
            if tt <= t:
                return pz
        return self.history[0][1] if self.history else self.pose

    def step(self, view, dt: float, enabled: bool = True) -> Command:
        p = self.p
        self.t += dt
        self.last_view = view
        if self.phase == "mapping":
            cmd = self.base.step(view, dt, enabled)
            d = self._move(self.base, dt)
            self.history.append((self.t, self.pose.copy()))
            self.history = self.history[-80:]
            if view is not None and view.center is not None:
                self.mapper.add(view.center, self._pose_at(self.t - p.map_delay),
                                getattr(view, "corridor_width", None))
            lap = self.mapper.try_close()
            if lap is not None:
                self._start_racing(lap)
            cmd.limit = f"mapping {cmd.limit}"
            return cmd
        if self.phase == "recover":
            # off the line after a stop: the usual controller (with its escape) until it drives on
            cmd = self.base.step(view, dt, enabled)
            self._move(self.base, dt)
            moving = cmd.speed > 0 and "stop" not in (cmd.limit or "")
            self.recover_ok = self.recover_ok + dt if moving else 0.0
            if self.recover_ok > p.map_recover_drive:
                self.phase, self.mpose, self.stop_time = "racing", None, 0.0
                self.racer.speed, self.racer.wheel, self.racer.v_est = self.base.speed, self.base.wheel, self.base.v_est
            cmd.limit = f"recover {cmd.limit}"
            return cmd
        cmd = self._race(view, dt, enabled)
        stopped = cmd.speed <= 0 or "stop" in (cmd.limit or "")
        self.stop_time = self.stop_time + dt if stopped else 0.0
        if self.stop_time > p.map_recover_after:
            self.phase, self.recover_ok = "recover", 0.0
            self.base.speed, self.base.wheel, self.base.v_est = self.racer.speed, self.racer.wheel, self.racer.v_est
        return cmd

    def _start_racing(self, lap: float):
        p = self.p
        self.map = self.mapper.build(lap, p.default_lane_width)
        self.k_gain = self.mapper.k_gain        # what the lap's closing told of the wheel's curvature
        kl, kr = self.base.kmax["left"], self.base.kmax["right"]
        self.map.plan(p.car_half_width, p.map_margin, kl, kr, aim=p.map_aim)
        self.lap_len = lap
        self.mpose = None                        # the camera's pose on the map: x, y, heading
        self.phase = "racing"
        # the racer starts from the base's state (speed, wheel)
        self.racer.speed, self.racer.wheel, self.racer.v_est = self.base.speed, self.base.wheel, self.base.v_est
        self.racer.meter = self.base.meter

    @staticmethod
    def _to_world(pose, c):
        x, y, h = pose
        f = np.array([np.sin(h), np.cos(h)])
        r = np.array([np.cos(h), -np.sin(h)])
        return np.array([x, y]) + c[:, :1] * r + c[:, 1:2] * f, f, r

    def _seen(self, view):
        if view is None or view.center is None or len(view.center) < 4:
            return None
        c = np.asarray(view.center, float)
        d = np.hypot(c[:, 0], c[:, 1])
        c = c[(d >= 0.4) & (d <= self.p.map_seen)]
        return _resample(c, 0.25) if len(c) >= 4 else None

    def _fit(self, pose, c, window=None, iters=3):
        """Point-to-line ICP of the middle seen (camera frame) onto the map's middle: the pose
        correction that lays it on the map. Returns (pose, mean distance)."""
        m = self.map
        pose = np.array(pose, float)
        err = None
        for _ in range(iters):
            P, f, r = self._to_world(pose, c)
            if window is None:
                d2 = ((P[:, None, :] - m.center[None, :, :]) ** 2).sum(-1)
                j = np.argmin(d2, axis=1)
            else:
                ids = window
                d2 = ((P[:, None, :] - m.center[None, ids, :]) ** 2).sum(-1)
                j = ids[np.argmin(d2, axis=1)]
            nrm = m.normal[j]
            e = ((P - m.center[j]) * nrm).sum(1)
            dPdh = -c[:, :1] * f[None, :] + c[:, 1:2] * r[None, :]
            J = np.column_stack([nrm[:, 0], nrm[:, 1], (nrm * dPdh).sum(1)])
            A = J.T @ J + np.diag([0.05, 0.05, 0.05])
            delta = -np.linalg.solve(A, J.T @ e)
            delta[:2] = np.clip(delta[:2], -0.5, 0.5)
            delta[2] = float(np.clip(delta[2], -0.2, 0.2))
            pose = pose + delta
            err = float(np.sqrt(np.mean(e ** 2)))
        return pose, err

    def _init_pose(self, c):
        """Where on the map the car is, from scratch: every place on the map, the middle seen laid
        onto it, the best fit kept."""
        m = self.map
        best = None
        near = c[0]
        hs = np.arctan2(*(c[1] - c[0]))
        for j in range(0, m.n, 2):
            h = m.heading[j] - hs
            f = np.array([np.sin(h), np.cos(h)])
            r = np.array([np.cos(h), -np.sin(h)])
            pos = m.center[j] - near[0] * r - near[1] * f
            pose, err = self._fit([pos[0], pos[1], h], c, window=(j + np.arange(-8, 24)) % m.n, iters=2)
            if best is None or err < best[1]:
                best = (pose, err)
        return best[0]

    def _mpose_at(self, t):
        for tt, pz in reversed(getattr(self, "mhist", [])):
            if tt <= t:
                return pz
        return self.mhist[0][1] if getattr(self, "mhist", None) else self.mpose

    def _shift(self, d, then):
        """A correction of the pose of then (dx, dy, dh): rotate the poses since then about it."""
        dx, dy, dh = d
        c, s_ = np.cos(-dh), np.sin(-dh)

        def move(pz):
            rel = pz[:2] - then[:2]
            # heading h measured from +y toward +x: a heading change dh turns positions by -dh
            rx = rel[0] * c - rel[1] * s_
            ry = rel[0] * s_ + rel[1] * c
            return np.array([then[0] + dx + rx, then[1] + dy + ry, pz[2] + dh])
        self.mpose = move(self.mpose)
        self.mhist = [(tt, move(pz)) for tt, pz in self.mhist]

    def _hybrid(self, view, then):
        """The race line laid on the middle seen now (camera frame of the picture): near, the live
        middle moved sideways by the race line's offset at that place; beyond what is seen well,
        the map's race line, joined to the end of the live part. Pose errors then only shift the
        place along the loop, never the line's direction."""
        p, m = self.p, self.map
        c = np.asarray(view.center, float)
        c = c[c[:, 1] > -0.2]
        if len(c) < 3:
            return None
        live = _resample(c, m.step)
        d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(live, axis=0).T))]
        keep = d <= p.map_live
        live, d = live[keep], d[keep]
        if len(live) < 3:
            return None
        j0 = self._s_of(then)
        # where the first live point is along the map: the camera's place plus its distance ahead
        a0 = live[0, 1]
        idx = (j0 + np.round((a0 + d) / m.step).astype(int)) % m.n
        t = np.gradient(live, axis=0)
        t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
        right = np.column_stack([t[:, 1], -t[:, 0]])
        near = live + right * m.offset[idx][:, None]
        # beyond: the map, joined to the live end
        E, u = live[-1], t[-1]
        ur = np.array([u[1], -u[0]])
        je = idx[-1]
        k = int((p.map_horizon - d[-1]) / m.step)
        if k > 2:
            ids = (je + np.arange(1, k)) % m.n
            C, T, N = m.center[je], m.tangent[je], m.normal[je]
            rel = m.race[ids] - C
            far = E + np.outer(rel @ T, u) + np.outer(rel @ N, ur)
            return np.vstack([near, far])
        return near

    def _s_of(self, pose):
        m = self.map
        j = int(np.argmin(((m.center - pose[:2]) ** 2).sum(1)))
        return j

    def _race(self, view, dt, enabled):
        p, m = self.p, self.map
        # dead reckoning on the map, then laid onto what is seen
        if self.mpose is not None:
            before = self.pose.copy()
            self._move(self.racer, dt)
            dx, dy, dh = self.pose - before
            # the move in the camera's own frame, applied on the map pose
            h0 = before[2]
            fwd = dx * np.sin(h0) + dy * np.cos(h0)
            side = dx * np.cos(h0) - dy * np.sin(h0)
            x, y, h = self.mpose
            self.mpose = np.array([x + fwd * np.sin(h) + side * np.cos(h), y + fwd * np.cos(h) - side * np.sin(h), h + dh])
        else:
            self._move(self.racer, dt)
        c = self._seen(view)
        if c is not None:
            if self.mpose is None:
                self.mpose = self._init_pose(c)
                self.mhist = []
            # the picture is map_delay old: lay it on the pose of then, carry the correction to now
            then = self._mpose_at(self.t - p.map_delay)
            j = self._s_of(then)
            fit, err = self._fit(then, c, window=(j + np.arange(-12, 32)) % m.n, iters=2)
            if err < p.map_fit_ok:
                d = p.map_correct * (fit - then)
                # one picture moves the pose only a little: a bad sight (a turn's middle guessed
                # from one line) must not swing the heading
                d[:2] = np.clip(d[:2], -p.map_step_xy, p.map_step_xy)
                d[2] = float(np.clip(d[2], -p.map_step_h, p.map_step_h))
                self._shift(d, then)
        if self.mpose is not None:
            self.mhist.append((self.t, self.mpose.copy()))
            while self.mhist and self.mhist[0][0] < self.t - 1.0:
                self.mhist.pop(0)
        if self.mpose is None:
            return self.racer.step(view, dt, enabled)
        if p.map_path == "hybrid" and view is not None and view.center is not None and len(view.center) >= 4:
            path = self._hybrid(view, self._mpose_at(self.t - p.map_delay))
            if path is not None:
                import copy
                synth = copy.copy(view)
                synth.center = path
                synth.source = "map+live"
                self.s = self._s_of(self.mpose) * m.step
                cmd = self.racer.step(synth, dt, enabled)
                cmd.limit = f"race {cmd.limit}"
                return cmd
        j = self._s_of(self.mpose)
        self.s = j * m.step
        ids = (j + np.arange(int(p.map_horizon / m.step))) % m.n
        x, y, h = self.mpose
        f = np.array([np.sin(h), np.cos(h)])
        r = np.array([np.cos(h), -np.sin(h)])
        rel = m.race[ids] - np.array([x, y])
        path = np.column_stack([rel @ r, rel @ f])
        path = path[path[:, 1] > -0.3]
        synth = view
        if len(path) >= 3:
            import copy
            synth = copy.copy(view) if view is not None else None
            if synth is not None:
                synth.center = path
                synth.confidence = 0.95
                synth.source = "map"
        cmd = self.racer.step(synth, dt, enabled)
        cmd.limit = f"race {cmd.limit}"
        return cmd


def make_controller(params: dict | None):
    p = ControlParams.from_dict(params)
    return LapController(p) if p.lap_map else Controller(p)
