"""Controller: road description -> Wheel % and Speed % (decision D13, SRS FR-3).

Steering: Pure Pursuit toward a point on the center curve, L ahead. L grows with speed.
Speed:    the minimum of two limits:
          (a) visibility: slow down when only a short piece of the line is visible;
          (b) sharpness:  slow down by how much the line turns over the distance L.
Then both commands are smoothed.

When the line is lost (FR-7.2, decision D29):
  1. for `lost_timeout` seconds: keep going as before (a short gap is normal);
  2. for up to `recovery_time` seconds: crawl at `recovery_speed` with full steering toward
     where the line was last seen, until the line is back in view;
  3. then stop.

Distances are in camera heights, like the rest of perception (D19).
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


@dataclass
class ControlParams:
    # steering (Pure Pursuit)
    lookahead_base: float = 2.5     # L when stopped
    lookahead_gain: float = 2.0     # extra L at full speed
    wheelbase: float = 1.0          # car wheelbase
    rear_axle: float = 0.5          # rear axle distance behind the camera
    max_steer_deg: float = 30.0     # steering angle at Wheel 0% / 100%
    # speed
    max_speed: float = 70.0         # Speed % on a clear straight
    min_speed: float = 25.0         # Speed % while driving carefully
    visibility_slow: float = 3.0    # visible length at which we drive at min_speed
    visibility_fast: float = 8.0    # visible length at which visibility no longer limits
    slow_per_degree: float = 0.6    # Speed % removed per degree of turn ahead
    # smoothing
    wheel_rate: float = 400.0       # max change of Wheel %, per second
    accel: float = 120.0            # max increase of Speed %, per second
    decel: float = 400.0            # max decrease of Speed %, per second
    # safety
    min_confidence: float = 0.2
    lost_timeout: float = 0.5       # seconds without a line before recovering or stopping (FR-7.2)
    recovery_time: float = 2.0      # seconds of turning back toward the line (0 = just stop)
    recovery_speed: float = 25.0    # Speed % while turning back

    @classmethod
    def from_dict(cls, d: dict | None) -> "ControlParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass
class Command:
    wheel: float = 50.0             # 0..100, 50 = straight, > 50 = right
    speed: float = 0.0              # 0..100, forward only
    # explanation, for the overlay
    target: tuple | None = None
    turn_deg: float = 0.0
    limit: str = "stopped"


def point_at_distance(curve: np.ndarray, dist: float) -> np.ndarray:
    """First point of the curve at least `dist` from the car; the last point if none."""
    d = np.hypot(curve[:, 0], curve[:, 1])
    idx = np.nonzero(d >= dist)[0]
    return curve[idx[0]] if len(idx) else curve[-1]


def turn_ahead_deg(curve: np.ndarray, dist: float) -> float:
    """How much the line turns, relative to the car's heading, within `dist` ahead."""
    d = np.hypot(curve[:, 0], curve[:, 1])
    upto = curve[d <= dist] if (d <= dist).sum() >= 2 else curve[: max(2, min(len(curve), 5))]
    if len(upto) < 2:
        return 0.0
    tail = upto[-1] - upto[max(0, len(upto) - 4)]
    heading = np.degrees(np.arctan2(tail[0], tail[1]))   # 0 = straight ahead
    return float(abs(heading))


class Controller:
    def __init__(self, params: ControlParams | None = None):
        self.p = params or ControlParams()
        self.reset()

    def reset(self):
        self.wheel = 50.0
        self.speed = 0.0
        self.lost_time = 0.0
        self.last_side = 0.0     # where the line was last seen: < 0 left, > 0 right

    def step(self, view, dt: float, enabled: bool = True) -> Command:
        p = self.p
        cmd = Command()
        has_line = view is not None and view.center is not None and len(view.center) >= 2 \
            and view.confidence >= p.min_confidence

        if has_line:
            self.lost_time = 0.0
            curve = view.center
            L = p.lookahead_base + p.lookahead_gain * self.speed / 100.0
            target = point_at_distance(curve, L)
            # Pure Pursuit, measured from the rear axle
            tx, ty = float(target[0]), float(target[1]) + p.rear_axle
            ld = max(np.hypot(tx, ty), 1e-3)
            alpha = np.arctan2(tx, ty)
            steer = np.arctan2(2 * p.wheelbase * np.sin(alpha), ld)
            wheel_goal = 50.0 + 50.0 * float(np.clip(steer / np.radians(p.max_steer_deg), -1, 1))

            turn = turn_ahead_deg(curve, L)
            span = max(p.visibility_fast - p.visibility_slow, 1e-6)
            vis_frac = np.clip((view.visible_length - p.visibility_slow) / span, 0, 1)
            speed_vis = p.min_speed + (p.max_speed - p.min_speed) * vis_frac
            speed_turn = max(p.min_speed, p.max_speed - p.slow_per_degree * turn)
            speed_goal = min(speed_vis, speed_turn)
            cmd.limit = "visibility" if speed_vis < speed_turn else "turn"
            if speed_goal >= p.max_speed - 1e-6:
                cmd.limit = "clear"
            cmd.target = (float(target[0]), float(target[1]))
            cmd.turn_deg = turn
            # remember where the line is heading, for recovery
            side = float(curve[-1, 0]) if abs(curve[-1, 0]) > 0.2 else float(target[0])
            self.last_side = side if abs(side) > 1e-3 else (self.wheel - 50.0)
        else:
            self.lost_time += dt
            if self.lost_time < p.lost_timeout:            # 1. short gap: keep going
                wheel_goal, speed_goal = self.wheel, self.speed
                cmd.limit = "searching"
            elif self.lost_time < p.lost_timeout + p.recovery_time:   # 2. turn back toward the line
                side = self.last_side if self.last_side != 0 else (self.wheel - 50.0)
                wheel_goal = 100.0 if side > 0 else 0.0
                speed_goal = p.recovery_speed
                cmd.limit = "recovering"
            else:                                           # 3. give up: stop
                wheel_goal, speed_goal = self.wheel, 0.0
                cmd.limit = "lost"

        if not enabled:
            speed_goal, cmd.limit = 0.0, "stopped"

        # smoothing (rate limits)
        self.wheel += float(np.clip(wheel_goal - self.wheel, -p.wheel_rate * dt, p.wheel_rate * dt))
        dv = speed_goal - self.speed
        self.speed += float(np.clip(dv, -p.decel * dt, p.accel * dt))
        if not enabled or (not has_line and self.lost_time >= p.lost_timeout + p.recovery_time):
            self.speed = 0.0
            if not enabled:
                self.wheel = 50.0
        cmd.wheel = float(np.clip(round(self.wheel, 1), 0, 100))
        cmd.speed = float(np.clip(round(self.speed, 1), 0, 100))
        return cmd
