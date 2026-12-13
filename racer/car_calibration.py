"""Measuring the car (FR-13.2, decision D42): a calibration drive, and fitting the car's numbers.

On the first day with the car we need its own numbers: how fast it goes for each Speed %, below
which Speed % it does not move at all, how quickly it speeds up and slows down, how tightly it
turns to each side, whether it pulls to one side, and the total delay from a command to seeing
its effect in the video. Everything the controller and the simulator assume about the car.

The drive: the car follows the line with its normal steering (so it stays on the board) while
the throttle follows a test schedule: first a slow ramp until the car starts to move (the
dead zone differs from car to car and with the battery), then steps above that point, up and
down, and coasting. Every frame is
logged: time, commands, and the motion measured from the video (dash odometry: how far the
car moved and turned since the last frame). No extra equipment.

The fit (all in camera heights and seconds):
- Speed: from the steady part of each throttle step, steady speed = gain x (Speed % - dead zone).
- Response: a first-order model with a dead time, v' = (v_target - v) / tau (separate tau for
  speeding up and slowing down), its dead time and tau found by a grid search against the
  measured speed. The dead time is the total delay: video + motor.
- Steering: measured curvature (turned / moved) against Wheel %, some frames earlier (the delay
  is found as the shift that fits best): curvature = k_right x share right, k_left x share left,
  plus a constant (trim: the car pulls to one side), with the tightening at speed (understeer)
  allowed for. Tightest turning radius per side = 1 / k.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# the throttle test: (seconds, what): None = the controller's own speed (warm-up), "stop",
# "ramp" = raise Speed % slowly from 5% until the car moves (or the time is up),
# a number = that many Speed % above the point where the car started to move, 0 = coast
SCHEDULE = [(2.5, "start"), (1.0, "stop"), (6.0, "ramp"), (1.6, 6), (1.6, 14), (1.6, 22), (1.2, 0),
            (1.6, 18), (1.6, 10), (1.6, 26), (1.2, 0), (1.6, 12), (1.6, 20), (1.6, 4), (1.2, 0),
            (1.6, 16), (1.6, 24), (1.6, 8)]
RAMP_RATE = 6.0      # Speed % per second


@dataclass
class LogRow:
    t: float           # frame (capture) time
    dt: float
    wheel: float       # command sent after this frame
    speed: float
    moved: float | None
    turned: float | None
    segment: int = -1  # which part of the schedule


class CalibrationDrive:
    """Wraps the controller: its steering, the schedule's throttle."""

    def __init__(self, controller, schedule=SCHEDULE, start_pct: float = 25.0):
        self.ctrl = controller
        self.start_speed = float(start_pct)     # the first seconds: a gentle fixed throttle (D58)
        self.schedule = schedule
        self.ends = np.cumsum([d for d, _ in schedule])
        self.log: list[LogRow] = []
        self.start_pct = None            # Speed % at which the car started to move (from the ramp)
        self.ramp = 5.0
        self.moving_frames = 0

    @property
    def duration(self) -> float:
        return float(self.ends[-1])

    def segment(self, t: float) -> int:
        return int(np.searchsorted(self.ends, t, side="right"))

    def step(self, view, dt: float, t: float):
        cmd = self.ctrl.step(view, dt)
        i = self.segment(t)
        what = self.schedule[i][1] if i < len(self.schedule) else "stop"
        if what == "stop":
            forced = 0.0
        elif what == "start":
            forced = self.start_speed
        elif what == "ramp":
            v = view.moved / dt if view.moved is not None and dt > 0 else 0.0
            self.moving_frames = self.moving_frames + 1 if v > 0.4 else 0
            if self.start_pct is None and self.moving_frames >= 3:      # it moves: remember where
                self.start_pct = self.ramp - RAMP_RATE * 0.3            # (minus the delay)
            if self.start_pct is None:
                self.ramp = min(self.ramp + RAMP_RATE * dt, 60.0)
            forced = self.ramp if self.start_pct is None else self.start_pct + 2
        elif what is None:
            forced = None
        elif what == 0:
            forced = 0.0
        else:
            base = self.start_pct if self.start_pct is not None else self.ramp
            forced = min(base + what, 80.0)
        if forced is not None:
            cmd.speed = float(forced)
            self.ctrl.speed = float(forced)
        self.log.append(LogRow(t, dt, cmd.wheel, cmd.speed, view.moved, view.turned, i))
        return cmd


def _series(log):
    t = np.array([r.t for r in log])
    dt = np.array([r.dt for r in log])
    wheel = np.array([r.wheel for r in log])
    speed = np.array([r.speed for r in log])
    moved = np.array([np.nan if r.moved is None else r.moved for r in log])
    turned = np.array([np.nan if r.turned is None else r.turned for r in log])
    v = moved / np.maximum(dt, 1e-3)
    # a median of 3 against odometry outliers
    vs = np.array([np.nanmedian(v[max(0, i - 1):i + 2]) if np.isfinite(v[max(0, i - 1):i + 2]).any() else np.nan
                   for i in range(len(v))])
    return t, dt, wheel, speed, moved, turned, vs


def _delayed(t, x, d):
    """x as it was d seconds earlier, at the times t (x held between samples)."""
    idx = np.searchsorted(t, t - d, side="right") - 1
    return x[np.clip(idx, 0, len(x) - 1)]


def fit(log, schedule=SCHEDULE, wheelbase: float = 1.375) -> dict:
    t, dt, wheel, speed, moved, turned, v = _series(log)
    out = {}

    # ---- steady speed per throttle step -> gain and dead zone
    # (steps are found in the log itself: the same Speed % for at least a second; so any log
    # with such steps can be fitted, also one recorded by the normal run loop)
    pts = []
    i = 0
    while i < len(t):
        j = i
        while j + 1 < len(t) and abs(speed[j + 1] - speed[i]) < 0.5:
            j += 1
        if speed[i] > 0 and t[j] - t[i] >= 1.0:
            a, b = t[i], t[j]
            m = (t >= a + 0.55 * (b - a)) & (t <= b) & np.isfinite(v)
            if m.sum() >= 3:
                pts.append((float(speed[i]), float(np.median(v[m]))))
        i = j + 1
    pts = np.array(pts) if pts else np.zeros((0, 2))
    moving = pts[pts[:, 1] > 0.3] if len(pts) else pts
    if len(moving) >= 2:
        A = np.column_stack([moving[:, 0], np.ones(len(moving))])
        (g, c), *_ = np.linalg.lstsq(A, moving[:, 1], rcond=None)
        g = max(g, 1e-3)
        u0 = -c / g
        still = pts[pts[:, 1] <= 0.3]
        if len(still):                         # a step that did not move the car bounds the dead zone
            u0 = max(u0, float(still[:, 0].max()))
        out["speed_gain"] = round(float(g), 4)          # camera heights / s per Speed %
        out["dead_zone_pct"] = round(float(u0), 1)
        out["top_speed"] = round(float(g * (100 - u0)), 2)
    out["steady_points"] = pts.tolist()

    # ---- response: dead time and time constants, against the measured speed
    if "speed_gain" in out:
        g, u0 = out["speed_gain"], out["dead_zone_pct"]
        target = g * np.maximum(speed - u0, 0.0)
        m = np.isfinite(v)
        best = None
        for d in np.arange(0.0, 0.52, 0.02):
            tgt = _delayed(t, target, d)
            for tau_up in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8):
                for tau_dn in (0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2):
                    vm = np.empty(len(t))
                    x = v[np.isfinite(v)][0] if m.any() else 0.0
                    for i in range(len(t)):
                        tau = tau_up if tgt[i] > x else tau_dn
                        x += (tgt[i] - x) * min(1.0, dt[i] / tau)
                        vm[i] = x
                    err = float(np.mean((vm[m] - v[m]) ** 2))
                    if best is None or err < best[0]:
                        best = (err, d, tau_up, tau_dn)
        out["delay"] = round(float(best[1]), 2)
        out["tau_up"] = best[2]
        out["tau_down"] = best[3]
        out["speed_fit_rms"] = round(float(np.sqrt(best[0])), 3)

    # ---- steering: curvature against the delayed Wheel %
    kap = turned / np.where(moved > 0.05, moved, np.nan)
    frac = (wheel - 50.0) / 50.0
    best = None
    for d in np.arange(0.0, 0.52, 0.02):
        f = _delayed(t, frac, d)
        m = np.isfinite(kap) & (np.abs(kap) < 1.5)
        if m.sum() < 30:
            continue
        for K in (0.0, 0.002, 0.005, 0.01, 0.02, 0.04):          # understeer: 1 / (1 + K v^2)
            s = 1.0 / (1.0 + K * np.nan_to_num(v) ** 2)
            A = np.column_stack([np.maximum(f, 0) * s, np.minimum(f, 0) * s, np.ones(len(f))])[m]
            coef, res, *_ = np.linalg.lstsq(A, kap[m], rcond=None)
            err = float(np.mean((A @ coef - kap[m]) ** 2))
            if best is None or err < best[0]:
                best = (err, d, K, coef)
    if best is not None:
        err, d, K, (kr, kl, k0) = best
        out["steer_delay"] = round(float(d), 2)
        out["understeer_K"] = K
        out["kmax_right"] = round(float(kr), 4)
        out["kmax_left"] = round(float(kl), 4)
        out["radius_right"] = round(float(1 / max(kr, 1e-3)), 2)
        out["radius_left"] = round(float(1 / max(kl, 1e-3)), 2)
        out["max_steer_right_deg"] = round(float(np.degrees(np.arctan(kr * wheelbase))), 1)
        out["max_steer_left_deg"] = round(float(np.degrees(np.arctan(kl * wheelbase))), 1)
        # the Wheel % that drives straight (trim)
        out["straight_wheel_pct"] = round(float(50 - 50 * k0 / (kr if k0 < 0 else kl)), 1)
        out["steer_fit_rms"] = round(float(np.sqrt(err)), 4)
    return out


def settings_from(fitted: dict) -> dict:
    """The fitted numbers as config.yaml settings (control: and sim: car:)."""
    c, car = {}, {}
    if "max_steer_left_deg" in fitted:
        c["max_steer_left_deg"] = car["max_steer_left_deg"] = fitted["max_steer_left_deg"]
        c["max_steer_right_deg"] = car["max_steer_right_deg"] = fitted["max_steer_right_deg"]
    if "delay" in fitted:
        c["latency"] = fitted["delay"]
        car["speed_tau"] = fitted["tau_up"]
    if "top_speed" in fitted:
        c["ff_top_speed"] = car["max_speed"] = fitted["top_speed"]
        c["ff_dead_zone"] = car["min_speed_pct"] = fitted["dead_zone_pct"]
    return {"control": c, "sim_car": car}
