"""The simulated car's physics (decision D41): a dynamic single-track ("bicycle") model.

Until now the simulated car followed its wheels exactly (a kinematic model): it could never slide,
and its speed simply approached Speed% x top speed. The real car has a mass, tyres with limited
grip, a small DC motor, a servo, and a battery that runs down. This module models those, in SI
units (metres, kilograms, seconds); the simulator converts to camera heights (1 = 3.2 cm).

The car (WLtoys 6401, 1/64): about 29 g without the camera, 0610 coreless motor, 3.7 V 100 mAh
battery, top speed 3 km/h (0.83 m/s) in the fast mode, 2.5 and 1.7 km/h in the others; 4.4 cm
wheelbase, about 13 cm tightest turning radius (hardware report, D36).

Model, per time step (a few milliseconds):
- Steering servo: Wheel % -> angle (per-side maximum), moved at a limited rate with a short lag,
  with play (backlash) in the linkage and a trim error (the car pulls to one side). An optional
  steering gyro (the car has one) counter-steers against the yaw rate.
- Motor: a brushed DC motor driven by PWM. Its force falls linearly with speed (back-EMF):
  F = F_stall x (u x battery - v / v0). Below a dead zone of the throttle it does not turn at all.
  When it is driven slower than the car rolls, it brakes, more or less depending on the speed
  controller (a share of the back-EMF braking; 0 = coasting).
- Battery: the speed for a given throttle falls as the battery runs down (a few % per minute).
- Resistance: rolling resistance and drivetrain friction (C_rr x m x g) and air drag
  (1/2 x rho x CdA x v^2). At 0.8 m/s the air drag is about 1% of the rolling resistance: it is in
  the model for completeness, it hardly matters at this size.
- Tyres: the lateral force of each axle from its slip angle by a simplified Pacejka "magic
  formula", F = D sin(C atan(B alpha)), with D = mu x load: linear for small slip, saturating at
  the grip limit. Too fast into a turn and the front saturates (the car runs wide, understeer);
  hard throttle in a turn and the rear saturates (the rear slides). The rear-wheel drive force
  shares the rear tyres' grip with the lateral force (friction circle), and accelerating moves
  load to the rear.
- Body: mass and yaw inertia; the lateral speed and yaw rate are integrated with a linearly
  implicit Euler step (stable with the stiff tyre forces of such a light car). Below a few cm/s,
  where slip angles are not defined, it blends into the kinematic model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

G = 9.81
RHO_AIR = 1.2


@dataclass
class VehicleParams:
    # body
    mass: float = 0.034              # kg (29 g car + camera and battery)
    yaw_inertia: float = 1.6e-5      # kg m^2 (a 6.8 x 3.2 cm box of 34 g: m (l^2 + w^2) / 12)
    wheelbase: float = 0.044         # m (hardware report)
    cg_to_rear: float = 0.022        # m, centre of mass ahead of the rear axle
    cg_height: float = 0.012         # m
    # steering
    max_steer_left_deg: float = 19.0
    max_steer_right_deg: float = 19.0
    steer_rate_dps: float = 400.0    # servo speed, degrees per second
    steer_tau: float = 0.04          # servo lag, s
    steer_play_deg: float = 0.5      # backlash in the linkage
    steer_trim_deg: float = 0.0      # straight-ahead error: + pulls right
    gyro_gain: float = 0.0           # s: counter-steer per yaw rate (0 = gyro off)
    # 20 Dec. 2026 (loop, cycle 6): the Wheel % at which each side reaches its full lock (0 / 100 = linear over the
    # whole range, as before). The real servo is not linear on the left: car1 (runs/cars/car1.json) turned a 47 cm
    # circle at byte 0x40 and 30 cm at 0x00 - 64% of the full curvature at 44% of the bytes from straight (0x73
    # then), i.e. full lock about 80 bytes from straight; with config.yaml (0x00 at Wheel 0, straight 0x78) that is
    # Wheel ~17%. Right: 0xC0 23 cm against 20 at 0xFF (87%), full by ~0xD0 = Wheel 100 - linear, as before
    steer_lock_wheel_left: float = 0.0
    steer_lock_wheel_right: float = 100.0
    # 21 Dec. 2026 (loop, cycle 8): True = the full lock is the wheels' mechanical stop - the trim shifts the servo's
    # centre, so it cannot turn the wheels past the stop, and what is sent beyond the lock makes up for it. False
    # (as before) = the trim is added at full lock too: a car pulling 2 degrees right turned 26.3 degrees right
    # (nobody measured more than 24.3) and only 14.5 left
    steer_stops: bool = False
    # tyres
    mu: float = 0.7                  # grip (tyre on that surface)
    stiffness_front: float = 9.0     # cornering stiffness / axle load, per radian
    stiffness_rear: float = 10.0
    pacejka_c: float = 1.4           # shape of the force curve past its linear part
    # drive
    top_speed: float = 0.83          # m/s at Speed 100% with a full battery (the fast mode)
    accel_time: float = 0.35         # s: motor time constant m v0 / F_stall
    dead_zone: float = 0.12          # throttle share that does not move the car
    throttle_map: list = None        # [[Speed %, m/s], ...] the steady speed per throttle, measured (overrides the linear motor)
    reverse_share: float = 0.35      # backward top speed as a share of the forward one (slow, D56)
    motor_brake: float = 0.3         # braking when driven slower than it rolls (0 = coast)
    rolling: float = 0.05            # rolling resistance + drivetrain friction coefficient
    kinematic_below: float = 0.03    # m/s: slower than this, no tyre slip (our car drives at 3 cm/s,
                                     # right on the old switch: its speed jumped as it crossed it)
    scrub: float = 0.0               # extra resistance at full lock, share of the weight (the front
                                     # wheels scrub and the motor strains: measured on our car,
                                     # 18 Dec. - at 12% it slows to half, and at 11.5% it can stall)
    # 20 Dec. 2026 (loop, cycle 4): True = "full lock" is each side's own lock (the scrub is the front wheels at
    # their stop, whichever side). False (as before) = relative to the larger side's lock, so the car's left
    # full lock (16.5 degrees against 24.3 right) got only 46% of the scrub and slowed far less than measured
    scrub_per_side: bool = False
    drag_area: float = 3.8e-4        # Cd x frontal area, m^2
    battery: float = 1.0             # charge at the start (1 = full)
    battery_drain: float = 0.006     # share of speed lost per minute of driving

    @classmethod
    def from_dict(cls, d: dict | None) -> "VehicleParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


class Vehicle:
    """State: centre-of-mass position (X, Y), heading psi, body speeds vx (forward) and vy
    (sideways, toward the side a positive steering angle turns to), yaw rate r, steering angle.
    Positive steering (Wheel > 50%, right) makes psi grow, as in the simulator's world."""

    def __init__(self, p: VehicleParams):
        self.p = p
        self.lf = p.wheelbase - p.cg_to_rear
        self.lr = p.cg_to_rear
        self.f_res_static = p.rolling * p.mass * G
        # no-load motor speed v0, so that the top speed is reached against the resistances:
        # F_stall (1 - v/v0) = R(v) with F_stall = m v0 / accel_time  ->  v0 = v + accel_time R / m
        r_top = p.rolling * p.mass * G + 0.5 * RHO_AIR * p.drag_area * p.top_speed ** 2
        self.v0 = p.top_speed + p.accel_time * r_top / p.mass
        self.f_stall = p.mass * self.v0 / p.accel_time
        self.reset(0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, psi: float):
        self.x, self.y, self.psi = x, y, psi
        self.vx = self.vy = self.r = 0.0
        self.delta = 0.0                 # wheel angle, rad
        self.servo = 0.0                 # servo output (before the play), rad
        self.t = 0.0
        self.ax = 0.0
        self.ay = 0.0
        self.front_slide = self.rear_slide = False

    # -------------------------------------------------------------- inputs
    def _steer_target(self, wheel_pct: float) -> float:
        p = self.p
        if wheel_pct >= 50.0:
            frac = min(1.0, (wheel_pct - 50.0) / max(p.steer_lock_wheel_right - 50.0, 1e-6))
        else:
            frac = -min(1.0, (50.0 - wheel_pct) / max(50.0 - p.steer_lock_wheel_left, 1e-6))
        side = p.max_steer_right_deg if frac >= 0 else p.max_steer_left_deg
        if p.steer_stops:   # 21 Dec. 2026 (loop, cycle 8): trim before the stops, not after them
            if wheel_pct < 50.0:   # not cut at -1: the Wheel sent beyond the left lock (17 -> 0) takes up the trim
                frac = -(50.0 - wheel_pct) / max(50.0 - p.steer_lock_wheel_left, 1e-6)
            else:
                frac = (wheel_pct - 50.0) / max(p.steer_lock_wheel_right - 50.0, 1e-6)
            deg = max(-p.max_steer_left_deg, min(p.max_steer_right_deg, frac * side + p.steer_trim_deg))
            return math.radians(deg) - p.gyro_gain * self.r
        deg = frac * side + p.steer_trim_deg
        return math.radians(deg) - p.gyro_gain * self.r

    def _servo(self, target: float, h: float):
        p = self.p
        step = (target - self.servo) * min(1.0, h / max(p.steer_tau, 1e-4))
        lim = math.radians(p.steer_rate_dps) * h
        self.servo += max(-lim, min(lim, step))
        half = math.radians(p.steer_play_deg) / 2
        if self.servo - self.delta > half:          # the linkage takes up the play, then follows
            self.delta = self.servo - half
        elif self.delta - self.servo > half:
            self.delta = self.servo + half

    def _drive_force(self, speed_pct: float) -> float:
        p = self.p
        u = speed_pct / 100.0
        u_eff = max(0.0, (u - p.dead_zone) / (1.0 - p.dead_zone)) if u > p.dead_zone else 0.0
        if p.throttle_map:
            # the real motor is far from linear (20 Dec., the car tracked in six top-down videos: 11.5%
            # 2.8 cm/s, 13.5% 3.9, 15.3% 12.9, 16.5% 18.6): the share that gives that steady speed
            tm = p.throttle_map
            xs, vs = [r[0] for r in tm], [r[1] for r in tm]
            if speed_pct <= xs[0]:
                v_t = 0.0
            else:
                v_t = vs[-1]
                for i in range(1, len(xs)):
                    if speed_pct <= xs[i]:
                        f_ = (speed_pct - xs[i - 1]) / max(xs[i] - xs[i - 1], 1e-9)
                        v_t = vs[i - 1] + f_ * (vs[i] - vs[i - 1])
                        break
            # steady state: f_stall (u_eff - v/v0) = resistance at v  ->  u_eff
            r_v = p.rolling * p.mass * G + 0.5 * RHO_AIR * p.drag_area * v_t * v_t
            u_eff = (v_t / self.v0 + r_v / self.f_stall) if v_t > 0 else 0.0
        charge = p.battery * (1.0 - p.battery_drain * self.t / 60.0)
        f = self.f_stall * (u_eff * charge - self.vx / self.v0)
        if f < 0:                                   # driven slower than it rolls: brakes, partly
            f *= p.motor_brake
        return f

    # -------------------------------------------------------------- step
    def step(self, wheel_pct: float, speed_pct: float, h: float):
        p = self.p
        self._servo(self._steer_target(wheel_pct), h)
        d = self.delta
        m, lf, lr, L = p.mass, self.lf, self.lr, p.wheelbase

        # loads, with the load moved to the rear when accelerating
        fz_f = m * G * lr / L - m * self.ax * p.cg_height / L
        fz_r = m * G * lf / L + m * self.ax * p.cg_height / L
        fz_f, fz_r = max(fz_f, 0.1 * m * G), max(fz_r, 0.1 * m * G)

        # backward (D56): slow, so the kinematic model is enough; the motor runs the other way at
        # reverse_share of its forward top speed, with the same dead zone and time constant
        if speed_pct < 0 or self.vx < 0:
            u = -speed_pct / 100.0
            u_eff = (u - p.dead_zone) / (1.0 - p.dead_zone) if u > p.dead_zone else 0.0
            target = -u_eff * p.reverse_share * p.top_speed
            vx = self.vx + (target - self.vx) * min(1.0, h / max(p.accel_time, 1e-3))
            if speed_pct >= 0 or abs(vx) < 1e-4:
                vx = min(vx, 0.0) if speed_pct < 0 else min(0.0, vx + 3.0 * h)    # stops quickly
            self.vx = vx
            beta = math.atan(lr / L * math.tan(d))
            self.vy = self.vx * math.tan(beta)
            self.r = self.vx * math.cos(beta) * math.tan(d) / L
            self.ax, self.ay = 0.0, self.vx * self.r
            self.front_slide = self.rear_slide = False
            c, s_ = math.cos(self.psi), math.sin(self.psi)
            self.x += (self.vx * c - self.vy * s_) * h
            self.y += (self.vx * s_ + self.vy * c) * h
            self.psi += self.r * h
            self.t += h
            return

        # longitudinal: motor (limited by the rear tyres' grip), rolling and air resistance
        fx = self._drive_force(speed_pct)
        fx = max(-p.mu * fz_r, min(p.mu * fz_r, fx))
        if p.scrub_per_side:   # 20 Dec. 2026: each side's own full lock (positive delta = right)
            lock = min(1.0, abs(d) / max(math.radians(p.max_steer_right_deg if d >= 0 else p.max_steer_left_deg), 1e-6))
        else:
            lock = abs(d) / max(math.radians(max(p.max_steer_left_deg, p.max_steer_right_deg)), 1e-6)
        f_scrub = p.scrub * m * G * lock * lock
        f_res = p.rolling * m * G + f_scrub + 0.5 * RHO_AIR * p.drag_area * self.vx * self.vx
        if self.vx < 1e-3 and abs(fx) <= self.f_res_static + f_scrub:    # standing: static friction holds
            self.vx = self.vy = self.r = 0.0
            self.ax = self.ay = 0.0
            self.t += h
            return

        if self.vx < p.kinematic_below:            # too slow for slip angles: kinematic
            ax = (fx - f_res) / m
            self.vx = max(0.0, self.vx + ax * h)
            beta = math.atan(lr / L * math.tan(d))
            self.vy = self.vx * math.tan(beta)
            self.r = self.vx * math.cos(beta) * math.tan(d) / L
            self.ax, self.ay = ax, self.vx * self.r
            self.front_slide = self.rear_slide = False
        else:
            vx, vy, r = self.vx, self.vy, self.r
            # lateral tyre forces (simplified Pacejka) and their slopes
            C = p.pacejka_c
            Df = p.mu * fz_f
            Dr = math.sqrt(max((p.mu * fz_r) ** 2 - fx * fx, (0.1 * p.mu * fz_r) ** 2))   # friction circle
            Bf = p.stiffness_front * fz_f / (C * Df)
            Br = p.stiffness_rear * fz_r / (C * Dr)
            af = d - math.atan2(vy + lf * r, vx)
            ar = -math.atan2(vy - lr * r, vx)
            fyf = Df * math.sin(C * math.atan(Bf * af))
            fyr = Dr * math.sin(C * math.atan(Br * ar))
            kf = Df * C * math.cos(C * math.atan(Bf * af)) * Bf / (1 + (Bf * af) ** 2)
            kr = Dr * C * math.cos(C * math.atan(Br * ar)) * Br / (1 + (Br * ar) ** 2)
            self.front_slide = abs(Bf * af) > math.tan(math.pi / (2 * C))       # past the peak
            self.rear_slide = abs(Br * ar) > math.tan(math.pi / (2 * C))
            nf = vx * vx + (vy + lf * r) ** 2
            nr = vx * vx + (vy - lr * r) ** 2
            daf_dvy, daf_dr = -vx / nf, -lf * vx / nf
            dar_dvy, dar_dr = -vx / nr, lr * vx / nr
            cd = math.cos(d)
            # f(vy, r) and its Jacobian
            f1 = (fyf * cd + fyr) / m - vx * r
            f2 = (lf * fyf * cd - lr * fyr) / p.yaw_inertia
            j11 = (kf * daf_dvy * cd + kr * dar_dvy) / m
            j12 = (kf * daf_dr * cd + kr * dar_dr) / m - vx
            j21 = (lf * kf * daf_dvy * cd - lr * kr * dar_dvy) / p.yaw_inertia
            j22 = (lf * kf * daf_dr * cd - lr * kr * dar_dr) / p.yaw_inertia
            # linearly implicit Euler: (I - h J) dx = h f
            a11, a12, a21, a22 = 1 - h * j11, -h * j12, -h * j21, 1 - h * j22
            det = a11 * a22 - a12 * a21
            dvy = h * (a22 * f1 - a12 * f2) / det
            dr = h * (-a21 * f1 + a11 * f2) / det
            ax = (fx - fyf * math.sin(d) - f_res) / m + vy * r
            self.vx = max(0.0, vx + ax * h)
            self.vy, self.r = vy + dvy, r + dr
            self.ax, self.ay = ax, (fyf * cd + fyr) / m
            # blend into the kinematic model just above the crawl
            w = min(1.0, (self.vx - 0.03) / 0.04)
            if w < 1.0:
                beta = math.atan(lr / L * math.tan(d))
                self.vy = w * self.vy + (1 - w) * self.vx * math.tan(beta)
                self.r = w * self.r + (1 - w) * self.vx * math.cos(beta) * math.tan(d) / L
        # move: body speeds to the world
        c, s = math.cos(self.psi), math.sin(self.psi)
        self.x += (self.vx * c - self.vy * s) * h
        self.y += (self.vx * s + self.vy * c) * h
        self.psi += self.r * h
        self.t += h

    # -------------------------------------------------------------- read-outs
    def rear_axle(self):
        return self.x - self.lr * math.cos(self.psi), self.y - self.lr * math.sin(self.psi)

    def set_rear_axle(self, x: float, y: float, psi: float):
        self.reset(x + self.lr * math.cos(psi), y + self.lr * math.sin(psi), psi)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)
