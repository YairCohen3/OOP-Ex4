"""Controller: road description -> Wheel % and Speed % (decisions D13, D34; SRS FR-3).

Everything is in real units (camera heights and seconds), so the same settings suit any
car, fast or slow; the car's own speed is measured from the camera (odometry, D34).

Steering: Pure Pursuit toward a point on the center line, L ahead.
          L = lookahead_base + lookahead_time x (measured speed): look further ahead when faster.
Speed:    a target speed (camera heights per second), the smallest of
          - max_speed;
          - visibility: do not reach the end of the visible line sooner than `react_time` seconds;
          - turn: sqrt(lat_accel x radius) for the tightest bend of the line within the
            planning distance (lookahead + plan_time x speed) - slower before tighter turns.
          A regulator turns the target into Speed %, from the measured speed. Without a speed
          measurement it holds its last output.
Lost line (FR-7.2, D29): keep going for `lost_timeout`, then crawl toward where the line was
          last seen for up to `recovery_time`, then stop.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields

import numpy as np


@dataclass
class ControlParams:
    # steering (Pure Pursuit)
    lookahead_base: float = 2.0     # L when stopped (camera heights)
    lookahead_time: float = 0.35    # extra L per (camera height per second) of speed: seconds
    wheelbase: float = 1.0          # car wheelbase (camera heights)
    rear_axle: float = 0.5          # rear axle distance behind the camera
    max_steer_deg: float = 30.0     # steering angle at Wheel 0% / 100%
    wheel_rate: float = 400.0       # max change of Wheel %, per second
    # speed targets, camera heights per second
    max_speed: float = 6.0
    min_speed: float = 2.0          # never plan slower than this while the line is seen
    react_time: float = 0.6         # seconds to reach the end of the visible line, at least
    vis_margin: float = 1.0         # ... minus this safety distance
    lat_accel: float = 8.0          # turn limit: speed^2 / radius stays below this
    plan_time: float = 1.2          # look for bends this many seconds of travel ahead (plus the lookahead)
    # speed regulator: target speed -> Speed %
    # (the measured speed is always a little late - video delay - so the regulator is gentle and
    # the throttle rises slowly; otherwise the car races ahead of its own measurement)
    speed_kp: float = 2.0           # Speed % per (camera height / s) of error
    speed_ki: float = 3.0           # Speed % per (camera height / s) per second
    slow_down_gain: float = 3.0     # when too fast, react this many times harder (the car only coasts)
    start_output: float = 30.0      # Speed % to start from before the speed is known
    accel: float = 40.0             # max increase of Speed %, per second
    decel: float = 400.0            # max decrease of Speed %, per second
    # safety
    min_confidence: float = 0.2
    lost_timeout: float = 0.5       # seconds without a line before recovering or stopping
    recovery_time: float = 1.5      # seconds of turning back toward the line (0 = just stop)
    recovery_speed: float = 25.0    # Speed % while turning back

    @classmethod
    def from_dict(cls, d: dict | None) -> "ControlParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass
class Command:
    wheel: float = 50.0             # 0..100, 50 = straight, > 50 = right
    speed: float = 0.0              # 0..100, forward only
    # explanation, for the overlay and the logs
    target: tuple | None = None
    turn_deg: float = 0.0
    limit: str = "stopped"
    speed_target: float = 0.0       # camera heights per second
    speed_measured: float | None = None


def point_at_distance(curve: np.ndarray, dist: float) -> np.ndarray:
    """First point of the curve at least `dist` from the car; the last point if none."""
    d = np.hypot(curve[:, 0], curve[:, 1])
    idx = np.nonzero(d >= dist)[0]
    return curve[idx[0]] if len(idx) else curve[-1]


def tightest_radius(curve: np.ndarray, dist: float, window: int = 5) -> float:
    """Radius of the tightest bend of the line within `dist` of the car (inf if straight).
    Curvature = change of direction per distance along the line, over `window` points."""
    near = curve[np.hypot(curve[:, 0], curve[:, 1]) <= dist]
    if len(near) < window + 2:
        near = curve[: window + 2]
    if len(near) < window + 2:
        return float("inf")
    seg = np.diff(near, axis=0)
    heading = np.unwrap(np.arctan2(seg[:, 0], seg[:, 1]))
    length = np.linalg.norm(seg, axis=1)
    dh = np.abs(heading[window:] - heading[:-window])
    ds = np.convolve(length, np.ones(window), "valid")[: len(dh)]
    k = dh / np.maximum(ds, 1e-6)
    return float(1.0 / max(k.max(), 1e-6))


def turn_ahead_deg(curve: np.ndarray, dist: float) -> float:
    """How much the line turns, relative to the car's heading, within `dist` ahead."""
    d = np.hypot(curve[:, 0], curve[:, 1])
    upto = curve[d <= dist] if (d <= dist).sum() >= 2 else curve[: max(2, min(len(curve), 5))]
    if len(upto) < 2:
        return 0.0
    tail = upto[-1] - upto[max(0, len(upto) - 4)]
    return float(abs(np.degrees(np.arctan2(tail[0], tail[1]))))


class SpeedMeter:
    """Speed from odometry: median of the last few steps, then smoothed."""

    def __init__(self, n: int = 3, smooth: float = 0.5):
        self.steps = deque(maxlen=n)
        self.smooth = smooth
        self.value: float | None = None

    def update(self, moved: float | None, dt: float) -> float | None:
        if moved is not None and dt > 0:
            self.steps.append(moved / dt)
            med = float(np.median(self.steps))
            self.value = med if self.value is None else (1 - self.smooth) * self.value + self.smooth * med
        return self.value


class Controller:
    def __init__(self, params: ControlParams | None = None):
        self.p = params or ControlParams()
        self.reset()

    def reset(self):
        self.wheel = 50.0
        self.speed = 0.0                  # Speed % sent
        self.integral = self.p.start_output
        self.lost_time = 0.0
        self.last_side = 0.0
        self.meter = SpeedMeter()

    def _speed_target(self, view, curve, L, v_meas):
        p = self.p
        horizon = L + p.plan_time * (v_meas or p.min_speed)
        turn = turn_ahead_deg(curve, horizon)
        # visibility: the end of the visible line should be at least react_time away
        v_vis = max(view.visible_length - p.vis_margin, 0.0) / max(p.react_time, 1e-3)
        # turn: the tightest bend within the planning distance
        v_turn = np.sqrt(p.lat_accel * tightest_radius(curve, horizon))
        v = min(p.max_speed, v_vis, v_turn)
        limit = "clear" if v >= p.max_speed - 1e-6 else ("visibility" if v_vis < v_turn else "turn")
        return max(v, p.min_speed), limit, turn

    def step(self, view, dt: float, enabled: bool = True) -> Command:
        p = self.p
        cmd = Command()
        v_meas = self.meter.update(getattr(view, "moved", None) if view is not None else None, dt)
        cmd.speed_measured = v_meas
        has_line = view is not None and view.center is not None and len(view.center) >= 2 \
            and view.confidence >= p.min_confidence

        if has_line:
            self.lost_time = 0.0
            curve = view.center
            L = p.lookahead_base + p.lookahead_time * (v_meas or 0.0)
            target = point_at_distance(curve, L)
            # Pure Pursuit, measured from the rear axle
            tx, ty = float(target[0]), float(target[1]) + p.rear_axle
            ld = max(np.hypot(tx, ty), 1e-3)
            steer = np.arctan2(2 * p.wheelbase * np.sin(np.arctan2(tx, ty)), ld)
            wheel_goal = 50.0 + 50.0 * float(np.clip(steer / np.radians(p.max_steer_deg), -1, 1))

            v_target, cmd.limit, cmd.turn_deg = self._speed_target(view, curve, L, v_meas)
            cmd.speed_target = v_target
            # regulator: from measured speed to Speed %; hold the output if speed is unknown
            if v_meas is not None:
                err = v_target - v_meas
                k = p.slow_down_gain if err < 0 else 1.0       # too fast: cut the throttle hard
                out = self.integral + k * p.speed_kp * err
                if 0.0 < out < 100.0 or (out >= 100.0 and err < 0) or (out <= 0.0 and err > 0):
                    self.integral += k * p.speed_ki * err * dt   # no wind-up at the limits
                speed_goal = float(np.clip(self.integral + k * p.speed_kp * err, 0, 100))
            else:
                speed_goal = float(np.clip(self.integral, 0, 100))
            cmd.target = (float(target[0]), float(target[1]))
            side = float(curve[-1, 0]) if abs(curve[-1, 0]) > 0.2 else float(target[0])
            self.last_side = side if abs(side) > 1e-3 else (self.wheel - 50.0)
        else:
            self.lost_time += dt
            if self.lost_time < p.lost_timeout:                    # 1. short gap: keep going
                wheel_goal, speed_goal = self.wheel, self.speed
                cmd.limit = "searching"
            elif self.lost_time < p.lost_timeout + p.recovery_time:  # 2. turn back toward the line
                side = self.last_side if self.last_side != 0 else (self.wheel - 50.0)
                wheel_goal = 100.0 if side > 0 else 0.0
                speed_goal = p.recovery_speed
                cmd.limit = "recovering"
            else:                                                   # 3. give up: stop
                wheel_goal, speed_goal = self.wheel, 0.0
                cmd.limit = "lost"

        if not enabled:
            speed_goal, cmd.limit = 0.0, "stopped"

        # smoothing (rate limits)
        self.wheel += float(np.clip(wheel_goal - self.wheel, -p.wheel_rate * dt, p.wheel_rate * dt))
        self.speed += float(np.clip(speed_goal - self.speed, -p.decel * dt, p.accel * dt))
        if not enabled or (not has_line and self.lost_time >= p.lost_timeout + p.recovery_time):
            self.speed = 0.0
            if not enabled:
                self.wheel = 50.0
                self.integral = p.start_output
        cmd.wheel = float(np.clip(round(self.wheel, 1), 0, 100))
        cmd.speed = float(np.clip(round(self.speed, 1), 0, 100))
        return cmd
