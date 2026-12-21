"""The simulator (simulator_design.md): a car on a track, seen through its camera.

It plugs into the control loop like the real car (SRS 2.1):
    ok, frame, t = sim.read()        # video source (the frame arrives late: latency)
    sim.send(wheel, speed)           # command output
    sim.advance(dt)                  # move time forward
It also knows the truth: exits, laps and distance from the center line.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields, replace

import cv2
import numpy as np

from ..camera import CameraModel
from .render import FpvRenderer
from .track import PPU, Track, draw_board


M_PER_UNIT = 0.032          # one camera height in metres (D36)


@dataclass
class CarParams:
    """The car, in camera heights (1 = 3.2 cm) and seconds, plus its physics in SI (D41).

    Nominal values from the hardware report on our car model (D36) and the maker's data:
    wheelbase 4.4 cm, camera 3.6 cm ahead of the rear axle, axles 2.6-2.8 cm wide, tightest
    turning radius about 13 cm (19 degrees of steering), about 29 g, top speed 3 km/h in the
    fast mode (2.5 and 1.7 km/h in the others), video 1280 x 720 at 20 frames per second over
    WiFi, delay 0.17-0.20 s. Left and right may differ. Until our own car is calibrated (FR-13.2),
    each run draws values around these.
    """
    wheelbase: float = 1.375
    max_steer_left_deg: float = 19.0   # at Wheel 0%
    max_steer_right_deg: float = 19.0  # at Wheel 100%
    max_speed: float = 26.0         # camera heights per second at Speed 100% (0.83 m/s)
    speed_tau: float = 0.35         # motor time constant, seconds
    steer_tau: float = 0.04         # steering servo lag, seconds
    camera_ahead: float = 1.125     # camera position ahead of the rear axle
    wheel_track: float = 0.84       # distance between left and right wheels
    latency: float = 0.18           # video delay, seconds
    min_speed_pct: float = 12.0     # motor dead zone, Speed %
    reverse_share: float = 0.35     # backward top speed / forward top speed ("possible but slow", D56)
    throttle_map: list = None       # [[Speed %, camera heights/s], ...] measured steady speeds (overrides max_speed/min_speed_pct)
    # physics (D41), SI
    model: str = "dynamic"          # "dynamic" (tyres, motor, mass) or "kinematic" (the old model)
    mass: float = 0.034
    yaw_inertia: float = 1.6e-5
    cg_share_rear: float = 0.5      # where the centre of mass is: 0 = on the rear axle, 1 = front
    mu: float = 0.7
    stiffness_front: float = 9.0
    stiffness_rear: float = 10.0
    steer_rate_dps: float = 400.0
    steer_play_deg: float = 0.5
    steer_trim_deg: float = 0.0
    gyro_gain: float = 0.0
    steer_lock_wheel_left: float = 0.0     # 20 Dec. 2026 (loop, cycle 6): Wheel % of full left lock (see vehicle)
    steer_lock_wheel_right: float = 100.0  # ...and of full right lock (0 / 100: linear, as before)
    steer_stops: bool = False              # 21 Dec. 2026 (loop, cycle 8): the trim cannot pass the full lock (see vehicle)
    motor_brake: float = 0.3
    rolling: float = 0.05
    scrub: float = 0.0              # extra resistance at full lock, share of the weight (see vehicle)
    kinematic_below: float = 0.03   # m/s: slower than this the car moves without tyre slip (see vehicle)
    scrub_per_side: bool = False    # 20 Dec. 2026 (loop, cycle 4): scrub at each side's own full lock (see vehicle)
    drag_area: float = 3.8e-4
    battery: float = 1.0
    battery_drain: float = 0.006
    # the video link (WiFi): delay varies, frames get lost, sometimes the stream stalls
    fps: float = 20.0
    latency_jitter: float = 0.02    # s, mean of the extra delay of a frame
    drop_rate: float = 0.02         # share of frames that never arrive
    freeze_rate: float = 0.03       # stalls per second
    freeze_time: float = 0.25       # s, length of a stall

    def turn_radius(self, side: str) -> float:
        deg = self.max_steer_left_deg if side == "left" else self.max_steer_right_deg
        return self.wheelbase / np.tan(np.radians(deg))

    def vehicle(self):
        """The physics model's parameters, in SI."""
        from .vehicle import VehicleParams
        L = self.wheelbase * M_PER_UNIT
        return VehicleParams(
            mass=self.mass, yaw_inertia=self.yaw_inertia, wheelbase=L,
            cg_to_rear=self.cg_share_rear * L, max_steer_left_deg=self.max_steer_left_deg,
            max_steer_right_deg=self.max_steer_right_deg, steer_rate_dps=self.steer_rate_dps,
            steer_tau=self.steer_tau, steer_play_deg=self.steer_play_deg, steer_trim_deg=self.steer_trim_deg,
            gyro_gain=self.gyro_gain, steer_lock_wheel_left=self.steer_lock_wheel_left,
            steer_lock_wheel_right=self.steer_lock_wheel_right, steer_stops=bool(self.steer_stops), mu=self.mu, stiffness_front=self.stiffness_front,
            stiffness_rear=self.stiffness_rear, top_speed=self.max_speed * M_PER_UNIT,
            accel_time=self.speed_tau, dead_zone=self.min_speed_pct / 100.0, motor_brake=self.motor_brake,
            reverse_share=self.reverse_share,
            throttle_map=None if not self.throttle_map else [[float(r[0]), float(r[1]) * M_PER_UNIT] for r in self.throttle_map],
            rolling=self.rolling, scrub=self.scrub, scrub_per_side=bool(self.scrub_per_side), kinematic_below=self.kinematic_below, drag_area=self.drag_area, battery=self.battery,
            battery_drain=self.battery_drain)

    @classmethod
    def random(cls, rng) -> "CarParams":
        wheelbase = rng.uniform(1.3, 1.45)
        radius = rng.uniform(3.6, 4.6)               # ~11.5-14.7 cm, around the measured 13 cm
        skew = float(np.exp(rng.uniform(-0.15, 0.15)))  # one side up to ~16% wider than the other
        left, right = radius * skew, radius / skew
        mass = rng.uniform(0.030, 0.040)
        front = rng.uniform(6.0, 12.0)
        return cls(wheelbase=wheelbase,
                   max_steer_left_deg=float(np.degrees(np.arctan(wheelbase / left))),
                   max_steer_right_deg=float(np.degrees(np.arctan(wheelbase / right))),
                   # any of the 3 speed modes: 1.7, 2.5 or 3 km/h at full throttle, +-10%
                   max_speed=float(rng.choice([14.8, 21.7, 26.0]) * rng.uniform(0.9, 1.1)),
                   speed_tau=rng.uniform(0.2, 0.5), steer_tau=rng.uniform(0.02, 0.08),
                   camera_ahead=rng.uniform(1.05, 1.2), wheel_track=rng.uniform(0.78, 0.9),
                   latency=rng.uniform(0.15, 0.23), min_speed_pct=rng.uniform(5, 20),
                   mass=mass, yaw_inertia=mass * (0.068 ** 2 + 0.032 ** 2) / 12 * rng.uniform(0.8, 1.2),
                   cg_share_rear=rng.uniform(0.4, 0.6), mu=rng.uniform(0.35, 0.9),
                   stiffness_front=front, stiffness_rear=front * rng.uniform(1.0, 1.3),
                   steer_rate_dps=rng.uniform(250, 600), steer_play_deg=rng.uniform(0.0, 1.5),
                   steer_trim_deg=float(np.clip(rng.normal(0, 1.0), -2.5, 2.5)),
                   gyro_gain=rng.uniform(0.005, 0.03) if rng.random() < 0.5 else 0.0,
                   motor_brake=rng.uniform(0.0, 0.6), rolling=rng.uniform(0.03, 0.08),
                   drag_area=rng.uniform(2.5e-4, 5e-4), battery=rng.uniform(0.85, 1.0),
                   reverse_share=rng.uniform(0.2, 0.5),
                   battery_drain=rng.uniform(0.003, 0.012),
                   latency_jitter=rng.uniform(0.005, 0.04), drop_rate=rng.uniform(0.0, 0.05),
                   freeze_rate=rng.uniform(0.0, 0.06), freeze_time=rng.uniform(0.15, 0.4))

    @classmethod
    def around(cls, measured: dict, rng) -> "CarParams":
        """A car like ours: the measured numbers with small errors (as measured on car day), the
        rest (tyres, motor details, the WiFi link) drawn as in random()."""
        c = cls.random(rng)
        for k, v in measured.items():
            if not hasattr(c, k) or v is None:
                continue
            if k == "throttle_map":
                # each run a little faster or slower (battery, tyres): +-10% on the whole curve
                f_ = rng.uniform(0.9, 1.1)
                setattr(c, k, [[float(r[0]), float(r[1]) * f_] for r in v])
                continue
            v = float(v) if not isinstance(v, str) else v
            if k in ("max_steer_left_deg", "max_steer_right_deg"):     # the radius within +-3%
                v = float(np.degrees(np.arctan(np.tan(np.radians(v)) * rng.uniform(0.97, 1.03))))
            elif k == "max_speed":
                v *= rng.uniform(0.95, 1.05)
            elif k == "speed_tau":
                v *= rng.uniform(0.85, 1.15)
            elif k == "latency":
                v = max(0.05, v + rng.uniform(-0.02, 0.02))
            elif k == "min_speed_pct":
                # +-0.5 (was +-2): at our 12% throttle +-2 swung the speed from 1.8 to 5.5 cm/s -
                # far more than the real car varies from run to run (18 Dec., tracked top-down videos)
                v = max(0.0, v + rng.uniform(-0.5, 0.5))
            elif k == "scrub":
                v *= rng.uniform(0.7, 1.3)
            elif k == "latency_jitter":
                # 20 Dec. (loop, cycle 3): measured (runs/cars/car*.json: longest frame gap 73-84 ms over
                # 10 s), so only a small spread around it, not the 0.005-0.04 s drawn for an unknown link.
                # x0.5-1.5 from the value random() already drew (uniform 0.005-0.04): no new draw, so every
                # seed keeps its light and camera effects as before (they are drawn from the same rng after)
                v = max(0.0, v * (0.5 + (c.latency_jitter - 0.005) / 0.035))
            elif k == "steer_trim_deg":
                # 20 Dec. (loop, cycle 2): the spread is a parameter, steer_trim_sd in the measured block
                # (default 0.3 as before). The real trim drifts between sessions: 0x73 drove straight on
                # 13 Dec. (1 cm off over 71 cm) and on 19 Dec. the car pulled left there - five drives held
                # Wheel 52-58% (median 55, ~2.4 degrees) on their straights (config.yaml steer_center)
                sd = float(measured.get("steer_trim_sd", 0.3))
                v = float(np.clip(v + rng.normal(0, sd), -2.5, 2.5))
            setattr(c, k, v)
        return c

    @classmethod
    def from_dict(cls, d: dict | None) -> "CarParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


def draw_car(sim_cfg: dict, rng) -> "CarParams":
    """The car for one randomized run: around our measured car once there is one (car day,
    sim: car_mode ours), otherwise around the report's numbers."""
    ours = sim_cfg.get("our_car")
    if sim_cfg.get("car_mode") == "ours" and ours:
        return CarParams.around(ours, rng)
    return CarParams.random(rng)


@dataclass
class Effects:
    """Camera imperfections, drawn per run."""
    blur: float = 0.8               # sigma, pixels
    noise: float = 3.0              # sigma, gray levels
    gain: float = 1.0               # brightness
    motion_blur: float = 0.04       # blur length per (camera heights / s) of speed, as a frame fraction
    pitch_jitter: float = 0.4       # degrees: camera wobble (mat waves, suspension)
    led_glow: float = 0.0           # the car's purple LED lighting the bottom of the image (dark rooms)
    # the real camera (D70, seen on the pink board's recordings): automatic exposure makes the
    # board's brightness wander from frame to frame; white balance is never quite right; the video
    # comes compressed
    flicker: float = 0.0            # exposure wander, share of brightness (random walk, frame to frame)
    white_balance: tuple = (1.0, 1.0, 1.0)   # gains on blue, green, red
    jpeg: int = 0                   # compression quality (0: none)
    # 20 Dec.: other rooms' light (the living room: lines only 74 levels darker than the board, 115 in the
    # bedroom; lamps reflecting white on the board)
    contrast: float = 1.0           # <1: everything pulled towards grey (dim, flat light)
    gradient: float = 0.0           # brightness falling across the picture (a lamp to one side), share
    glare: int = 0                  # white lamp reflections on the board (blobs in the lower picture)

    @classmethod
    def random(cls, rng) -> "Effects":
        return cls(blur=rng.uniform(0.3, 1.5), noise=rng.uniform(1, 6), gain=rng.uniform(0.8, 1.2),
                   motion_blur=rng.uniform(0.0, 0.08), pitch_jitter=rng.uniform(0.0, 0.8),
                   led_glow=rng.uniform(0.0, 0.6) if rng.random() < 0.5 else 0.0,
                   flicker=rng.uniform(0.0, 0.08),
                   white_balance=tuple(float(v) for v in np.clip(1 + rng.normal(0, 0.04, 3), 0.9, 1.1)),
                   jpeg=int(rng.integers(55, 90)) if rng.random() < 0.6 else 0,
                   contrast=float(rng.uniform(0.6, 1.0)), gradient=float(rng.uniform(0.0, 0.35)),
                   glare=int(rng.integers(0, 3)) if rng.random() < 0.4 else 0)

    @classmethod
    def none(cls) -> "Effects":
        return cls(blur=0, noise=0, gain=1, motion_blur=0, pitch_jitter=0, led_glow=0)


def valid_laps(lap_times, exit_times) -> int:
    """Laps with no exit between their start and their end (the first lap starts at 0)."""
    n, start = 0, 0.0
    for end in lap_times:
        if not any(start <= e <= end for e in exit_times):
            n += 1
        start = end
    return n


class Simulator:
    def __init__(self, track: Track, cam: CameraModel, car: CarParams | None = None,
                 effects: Effects | None = None, fps: float | None = None, seed: int = 0,
                 camera_error: tuple = (0.0, 0.0), render: bool = True):
        """camera_error: (pitch, roll) in degrees by which the simulated camera differs from the
        profile that perception uses: models an imperfect calibration.
        render: False for the fast mode (racer/sim/fast.py): no pictures, only the camera pose and
        tilt of every frame; a model of perception turns them into what perception would report."""
        self.render = render
        self.camera_error = camera_error
        self.track = track
        self.cam = cam
        self.car = car or CarParams()
        self.fx = effects if effects is not None else Effects()
        self.fps = float(fps or self.car.fps)
        self.rng = np.random.default_rng(seed)
        self.link_rng = np.random.default_rng(seed + 31)     # the video link's own randomness
        self.board = (track.image if track.image is not None else draw_board(track)) if render else None
        self._noise = None
        # a few slightly tilted cameras, to model wobble without re-building every frame;
        # the tilt drifts gradually between neighbours (bumps and suspension are not random jumps)
        self.renderers = []
        self._tilt = 0
        self.tilts = list(np.linspace(-self.fx.pitch_jitter, self.fx.pitch_jitter, 5 if self.fx.pitch_jitter else 1))
        for dp in self.tilts:
            sim_cam = replace(cam, pitch_deg=cam.pitch_deg + camera_error[0] + dp,
                              roll_deg=cam.roll_deg + camera_error[1])
            self.renderers.append(FpvRenderer(sim_cam, background=(190, 190, 185)) if render else sim_cam)
        self.reset()

    # ---------- state ----------
    def reset(self, start_index: int = 0, offset: float = 0.0):
        x, y, h = self.track.start_pose(start_index, offset)
        # the pose is the rear axle; put the camera on the line
        self.x = x - self.car.camera_ahead * np.cos(h)
        self.y = y - self.car.camera_ahead * np.sin(h)
        self.heading = h
        self.v = 0.0
        self.steer = 0.0
        self.vehicle = None
        if self.car.model == "dynamic":
            from .vehicle import Vehicle
            self.vehicle = Vehicle(self.car.vehicle())
            self.vehicle.set_rear_axle(self.x * M_PER_UNIT, self.y * M_PER_UNIT, h)
        self.cmd = (50.0, 0.0)
        self.slide_time = 0.0      # seconds with a tyre past its grip limit
        self.max_lat_acc = 0.0     # m/s^2
        self._next_capture = 0.0
        self._freeze_until = -1.0
        self._delivered = None     # capture time of the last frame delivered
        self.frame_is_new = False
        self.t = 0.0
        self.progress = 0.0
        self._last_s = self.track.locate(np.array([[x, y]]))[2][0]
        self.exited = False        # left the track at least once
        self.exit_time = None      # first time
        self.exit_times = []       # every exit's time
        # 20 Dec. 2026: how long each exit lasted (s), for the owner's bar - an exit is small if the car
        # is back on the road by itself within 1.5 s; an exit still open when the run ends counts to the end
        self.exit_durations = []
        self._exit_start = None
        self.fell_off = False      # drove off the board (ends the run, D54)
        self.fell_time = None
        self.exits = 0             # how many times it left the track
        self.time_off = 0.0        # seconds with a wheel outside the track
        self._off = False
        self.lost = False          # so far off that it cannot come back (ends the run)
        self.offsets = []
        self.lap_times = []        # time each lap was completed
        self.progress_at_exit = None
        self.frames = deque()
        self._render_now()

    def turn(self, angle: float):
        """Turn the car in place by `angle` radians about its rear axle (for start scenarios)."""
        self.heading += angle
        if self.vehicle is not None:
            self.vehicle.set_rear_axle(self.x * M_PER_UNIT, self.y * M_PER_UNIT, self.heading)
        self.frames.clear()
        self._render_now()

    @property
    def laps(self) -> int:
        return int(max(self.progress, 0) // self.track.length)

    def camera_pose(self):
        cx = self.x + self.car.camera_ahead * np.cos(self.heading)
        cy = self.y + self.car.camera_ahead * np.sin(self.heading)
        return cx, cy, self.heading

    def wheels(self) -> np.ndarray:
        f = np.array([np.cos(self.heading), np.sin(self.heading)])
        r = np.array([-f[1], f[0]])
        rear = np.array([self.x, self.y])
        front = rear + f * self.car.wheelbase
        half = r * self.car.wheel_track / 2
        return np.array([rear - half, rear + half, front - half, front + half])

    # ---------- interface: like the real car ----------
    def read(self):
        """The newest frame that has arrived over the video link (taken `latency` + a variable
        extra delay ago; some frames never arrive, and now and then the stream stalls).
        If nothing new has arrived since the last read, the same frame again: frame_is_new
        tells (the real camera reader also only hands over new frames)."""
        newest = None                     # the newest frame that has arrived
        for i, f in enumerate(self.frames):
            if f[3] <= self.t:
                newest = i
        if newest is not None:
            for _ in range(newest):           # older ones are of no use any more
                self.frames.popleft()
            t_cap, frame, pose, _ = self.frames[0]
            if self._delivered is not None and t_cap < self._delivered:   # arrived out of order
                t_cap, frame, pose = self._last_frame
        elif self._delivered is not None:
            t_cap, frame, pose = self._last_frame
        else:                                 # nothing has arrived yet: the first frame
            t_cap, frame, pose, _ = self.frames[0]
        self.frame_is_new = t_cap != self._delivered
        self._delivered = t_cap
        self._last_frame = (t_cap, frame, pose)
        self.frame_pose = pose            # where the delivered frame was taken (for checking perception)
        self.frame_time = t_cap
        if not self.render:               # fast mode: no picture, the camera that would have taken it
            self.frame_camera, frame = frame, None
        return True, frame, self.t

    def send(self, wheel: float, speed: float):
        self.cmd = (float(np.clip(wheel, 0, 100)), float(np.clip(speed, -100, 100)))   # < 0: backward (D56)

    def advance(self, dt: float, substeps: int | None = None):
        c = self.car
        wheel, speed = self.cmd
        if self.vehicle is not None:               # the dynamic model (D41)
            n = substeps or max(1, int(np.ceil(dt / 0.004)))
            veh = self.vehicle
            for _ in range(n):
                veh.step(wheel, speed, dt / n)
                if veh.front_slide or veh.rear_slide:
                    self.slide_time += dt / n
            xr, yr = veh.rear_axle()
            self.x, self.y, self.heading = xr / M_PER_UNIT, yr / M_PER_UNIT, veh.psi
            self.v, self.steer = veh.vx / M_PER_UNIT, veh.delta
            self.max_lat_acc = max(self.max_lat_acc, abs(veh.ay))
        else:                                      # the kinematic model (before D41)
            side_max = c.max_steer_right_deg if wheel >= 50.0 else c.max_steer_left_deg
            target_steer = np.radians(side_max) * (wheel - 50.0) / 50.0
            target_v = 0.0 if speed < c.min_speed_pct else c.max_speed * speed / 100.0
            n = substeps or 4
            h = dt / n
            for _ in range(n):
                self.steer += (target_steer - self.steer) * min(1.0, h / max(c.steer_tau, 1e-3))
                self.v += (target_v - self.v) * min(1.0, h / max(c.speed_tau, 1e-3))
                self.x += self.v * np.cos(self.heading) * h
                self.y += self.v * np.sin(self.heading) * h
                self.heading += self.v / c.wheelbase * np.tan(self.steer) * h
        self.t += dt
        self._dt = dt
        self._truth()
        if self.t + 1e-9 >= self._next_capture:   # the camera takes pictures at its own rate
            self._render_now()

    # ---------- truth ----------
    def _truth(self):
        cx, cy, _ = self.camera_pose()
        _, off, s = self.track.locate(np.array([[cx, cy]]))
        ds = s[0] - self._last_s
        L = self.track.length
        if ds < -L / 2:
            ds += L
        elif ds > L / 2:
            ds -= L
        laps_before = self.laps
        # progress only while driving along the road: off it, the nearest point of the track can jump
        # to another part of the board, and a car that comes back further on gets no credit for the
        # part it skipped (D54)
        if abs(off[0]) <= self.track.road_width and abs(ds) <= 0.5:
            self.progress += ds
        self._last_s = s[0]
        if self.laps > laps_before:
            self.lap_times.append(round(self.t, 2))
        self.offsets.append(float(off[0]))
        off_now = bool(np.any(self.track.outside(self.wheels())))   # outer edge of an edge line (D10)
        if off_now:
            self.time_off += self._dt
            if not self._off:                  # a new exit
                self.exits += 1
                self.exit_times.append(round(self.t, 2))
                self._exit_start = self.t
                if not self.exited:
                    self.exited, self.exit_time = True, self.t
                    self.progress_at_exit = self.progress
        elif self._off and self._exit_start is not None:   # back on the road (20 Dec. 2026)
            self.exit_durations.append(round(self.t - self._exit_start, 2))
            self._exit_start = None
        self._off = off_now
        # over the board's border: the board is thicker than the car's clearance, so a car that
        # drives off it cannot climb back - the run ends. Leaving the lane but staying on the board
        # does not end it: the car may come back to the road and go on (D54)
        if not bool(np.all(self.track.on_board(self.wheels()))):
            self.lost = self.fell_off = True
            self.fell_time = round(self.t, 2)

    def true_center(self, pose=None, max_dist: float = 14.0) -> np.ndarray:
        """The real center line ahead, in the camera's floor coordinates (X right, Y forward).

        pose: the camera pose the frame was taken from (default: now). Only the stretch of
        track ahead of the car, up to max_dist along the track, is returned.
        """
        cx, cy, h = pose if pose is not None else self.camera_pose()
        f = np.array([np.cos(h), np.sin(h)])
        r = np.array([-f[1], f[0]])
        idx, _, _ = self.track.locate(np.array([[cx, cy]]))
        n = len(self.track.center)
        step = self.track.length / n
        ahead = (idx[0] + np.arange(0, int(max_dist / step))) % n
        rel = self.track.center[ahead] - np.array([cx, cy])
        return np.column_stack([rel @ r, rel @ f])

    def true_edges(self, pose=None, max_dist: float = 14.0) -> tuple:
        """21 Dec. 2026 (loop, cycle 8): the real road's left and right edges ahead (the lines the exits are counted
        by: each point's own half width, not half the road's median width), like true_center."""
        cx, cy, h = pose if pose is not None else self.camera_pose()
        f = np.array([np.cos(h), np.sin(h)])
        r = np.array([-f[1], f[0]])
        tr = self.track
        idx, _, _ = tr.locate(np.array([[cx, cy]]))
        n = len(tr.center)
        a = (idx[0] + np.arange(0, int(max_dist / (tr.length / n)))) % n
        out = []
        for side, half in ((-1.0, tr.half_left), (1.0, tr.half_right)):
            rel = tr.center[a] + side * tr.normal[a] * half[a][:, None] - np.array([cx, cy])
            out.append(np.column_stack([rel @ r, rel @ f]))
        return out[0], out[1]

    # ---------- rendering ----------
    def _arrival(self) -> float:
        """When the frame taken now arrives at the laptop (inf: lost on the way)."""
        c = self.car
        r = self.link_rng
        if r.random() < c.freeze_rate / self.fps:       # the stream stalls for a moment
            self._freeze_until = self.t + c.latency + c.freeze_time
        if r.random() < c.drop_rate:
            return np.inf
        arrival = self.t + c.latency + r.exponential(c.latency_jitter) if c.latency_jitter > 0 else \
            self.t + c.latency
        return max(arrival, self._freeze_until)

    def _render_now(self):
        # on a fixed schedule (from the previous capture), not from whenever this ran
        self._next_capture = max(self._next_capture + 1.0 / self.fps, self.t + 0.5 / self.fps)
        if len(self.renderers) > 1 and self.rng.random() < 0.3:
            self._tilt = int(np.clip(self._tilt + self.rng.choice([-1, 1]), -2, 2))
        renderer = self.renderers[self._tilt + len(self.renderers) // 2]
        pose = self.camera_pose()
        arrival = self._arrival() if self.frames else self.t + self.car.latency
        if not self.render:              # fast mode: the camera that would have taken the picture
            self.frames.append((self.t, renderer, pose, arrival))
            return
        if arrival == np.inf:            # lost on the way: no need to draw it
            return
        img = renderer.render(self.board, PPU, pose)
        img = self._effects(img)
        self.frames.append((self.t, img, pose, arrival))

    def _effects(self, img):
        fx = self.fx
        if fx.blur > 0.05:
            img = cv2.GaussianBlur(img, (0, 0), fx.blur)
        k = int(fx.motion_blur * abs(self.v) * img.shape[1] / 100)
        if k >= 2:
            kernel = np.zeros((1, k), np.float32)
            kernel[0, :] = 1.0 / k
            img = cv2.filter2D(img, -1, kernel)
        if fx.led_glow > 0:
            if getattr(self, "_glow", None) is None or self._glow.shape[:2] != img.shape[:2]:
                h = img.shape[0]
                rows = np.clip((np.arange(h) - 0.88 * h) / (0.12 * h), 0, 1) ** 1.5
                self._glow = (rows[:, None, None] * np.array([255, 60, 200], np.float32)).astype(np.float32)
            img = np.clip(img.astype(np.float32) + fx.led_glow * self._glow, 0, 255).astype(np.uint8)
        g = fx.gain
        if fx.flicker > 0:             # exposure wanders, pulled back to normal
            e = getattr(self, "_expo", 1.0)
            e += -0.15 * (e - 1.0) + self.rng.normal(0, fx.flicker / 2)
            self._expo = e = float(np.clip(e, 1 - 2 * fx.flicker, 1 + 2 * fx.flicker))
            g *= e
        wb = fx.white_balance
        if g != 1.0 or wb != (1.0, 1.0, 1.0):
            img = cv2.multiply(img, (g * wb[0], g * wb[1], g * wb[2], 0.0), dtype=cv2.CV_8U) \
                if wb != (1.0, 1.0, 1.0) else cv2.convertScaleAbs(img, alpha=g)
        if getattr(fx, "contrast", 1.0) < 0.999 or getattr(fx, "gradient", 0.0) > 0:
            h_, w_ = img.shape[:2]
            if getattr(self, "_light", None) is None or self._light.shape[:2] != (h_, w_):
                side = 1.0 if self.rng.random() < 0.5 else -1.0
                ramp = 1.0 - fx.gradient * (0.5 + 0.5 * side * np.linspace(-1, 1, w_))
                self._light = np.repeat(ramp[None, :], h_, axis=0).astype(np.float32)[:, :, None]
            f_ = img.astype(np.float32)
            m_ = float(f_.mean())
            f_ = (m_ + fx.contrast * (f_ - m_)) * self._light
            img = np.clip(f_, 0, 255).astype(np.uint8)
        if getattr(fx, "glare", 0) > 0:
            h_, w_ = img.shape[:2]
            if getattr(self, "_glare_pos", None) is None:
                self._glare_pos = [[self.rng.uniform(0.1, 0.9) * w_, self.rng.uniform(0.6, 0.95) * h_,
                                    self.rng.uniform(0.04, 0.12) * w_] for _ in range(fx.glare)]
            over = np.zeros((h_, w_), np.float32)
            for g_ in self._glare_pos:
                g_[0] = float(np.clip(g_[0] + self.rng.normal(0, 0.004 * w_), 0, w_))   # drifts as the car moves
                cv2.ellipse(over, (int(g_[0]), int(g_[1])), (int(g_[2]), int(g_[2] * 0.35)), 0, 0, 360, 1.0, -1)
            over = cv2.GaussianBlur(over, (0, 0), max(2.0, 0.01 * w_))
            img = np.clip(img.astype(np.float32) + 200.0 * over[:, :, None], 0, 255).astype(np.uint8)
        if fx.noise > 0:
            if self._noise is None:   # a few noise images, reused at random (much faster)
                self._noise = [self.rng.normal(0, fx.noise, img.shape).astype(np.int16) for _ in range(6)]
            n = self._noise[int(self.rng.integers(0, len(self._noise)))]
            img = cv2.add(img.astype(np.int16), n, dtype=cv2.CV_16S)
            img = np.clip(img, 0, 255).astype(np.uint8)
        if fx.jpeg:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, fx.jpeg])
            if ok:
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img

    # ---------- summary ----------
    def summary(self) -> dict:
        off = np.abs(np.array(self.offsets)) if self.offsets else np.zeros(1)
        minutes = max(self.t, 1e-6) / 60.0
        return {
            "time": round(self.t, 2),
            "laps": self.laps,
            # how far round the road (in laps) the car got before its first exit
            "clean_progress": round(float((self.progress_at_exit if self.exited else self.progress)
                                          / self.track.length), 3),
            "laps_per_min": round(float(self.progress / self.track.length / minutes), 2),
            "exited": self.exited,
            "exits": self.exits,
            "time_off": round(self.time_off, 2),
            "lost": self.lost,
            "exit_time": None if self.exit_time is None else round(self.exit_time, 2),
            "exit_times": list(self.exit_times),
            # 20 Dec. 2026: each exit's duration (s); an exit still open at the end counts to the end
            "exit_durations": list(self.exit_durations) + ([round(self.t - self._exit_start, 2)]
                                                           if self._exit_start is not None else []),
            "fell_off": self.fell_off,
            "fell_time": self.fell_time,
            # laps with no exit in them (an exit voids its lap), per minute of the run (D49)
            "valid_laps_per_min": round(valid_laps(self.lap_times, self.exit_times) / minutes, 3),
            "mean_offset": round(float(off.mean()), 3),
            "max_offset": round(float(off.max()), 3),
            "road_width": round(self.track.road_width, 2),
            "lap_times": list(self.lap_times),
            # laps driven before the first exit, per minute of the run: the goal in one number
            "clean_laps_per_min": round(float(max(self.progress if self.progress_at_exit is None
                                                  else self.progress_at_exit, 0) / self.track.length / minutes), 3),
            "slide_time": round(self.slide_time, 2),
            "max_lat_acc": round(self.max_lat_acc, 2),
            # the class pass bar: a full lap in under 60 s before any exit
            "clean_lap": bool(self.lap_times) and self.lap_times[0] < 60.0 and
                         (self.exit_time is None or self.exit_time > self.lap_times[0]),
        }
