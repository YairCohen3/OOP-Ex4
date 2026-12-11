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


@dataclass
class CarParams:
    """The car, in camera heights (1 = 3.2 cm) and seconds.

    Nominal values from the hardware report on our car model (D36): wheelbase 4.4 cm,
    camera 3.6 cm ahead of the rear axle, axles 2.6-2.8 cm wide, tightest turning radius
    about 13 cm (19 degrees of steering), video delay 0.17-0.20 s. Left and right may differ.
    Until our own car is calibrated (FR-13.2), each run draws values around these.
    """
    wheelbase: float = 1.375
    max_steer_left_deg: float = 19.0   # at Wheel 0%
    max_steer_right_deg: float = 19.0  # at Wheel 100%
    max_speed: float = 10.0         # camera heights per second at Speed 100%
    speed_tau: float = 0.25         # seconds to get most of the way to a new speed
    steer_tau: float = 0.08         # steering servo delay, seconds
    camera_ahead: float = 1.125     # camera position ahead of the rear axle
    wheel_track: float = 0.84       # distance between left and right wheels
    latency: float = 0.18           # video delay, seconds
    min_speed_pct: float = 12.0     # below this Speed % the car does not move (motor dead zone)

    def turn_radius(self, side: str) -> float:
        deg = self.max_steer_left_deg if side == "left" else self.max_steer_right_deg
        return self.wheelbase / np.tan(np.radians(deg))

    @classmethod
    def random(cls, rng) -> "CarParams":
        wheelbase = rng.uniform(1.3, 1.45)
        radius = rng.uniform(3.6, 4.6)               # ~11.5-14.7 cm, around the measured 13 cm
        skew = float(np.exp(rng.uniform(-0.15, 0.15)))  # one side up to ~16% wider than the other
        left, right = radius * skew, radius / skew
        return cls(wheelbase=wheelbase,
                   max_steer_left_deg=float(np.degrees(np.arctan(wheelbase / left))),
                   max_steer_right_deg=float(np.degrees(np.arctan(wheelbase / right))),
                   max_speed=rng.uniform(6, 14), speed_tau=rng.uniform(0.15, 0.4),
                   steer_tau=rng.uniform(0.04, 0.12), camera_ahead=rng.uniform(1.05, 1.2),
                   wheel_track=rng.uniform(0.78, 0.9), latency=rng.uniform(0.15, 0.23),
                   min_speed_pct=rng.uniform(5, 20))

    @classmethod
    def from_dict(cls, d: dict | None) -> "CarParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass
class Effects:
    """Camera imperfections, drawn per run."""
    blur: float = 0.8               # sigma, pixels
    noise: float = 3.0              # sigma, gray levels
    gain: float = 1.0               # brightness
    motion_blur: float = 0.04       # blur length per (camera heights / s) of speed, as a frame fraction
    pitch_jitter: float = 0.4       # degrees: camera wobble (mat waves, suspension)
    led_glow: float = 0.0           # the car's purple LED lighting the bottom of the image (dark rooms)

    @classmethod
    def random(cls, rng) -> "Effects":
        return cls(blur=rng.uniform(0.3, 1.5), noise=rng.uniform(1, 6), gain=rng.uniform(0.8, 1.2),
                   motion_blur=rng.uniform(0.0, 0.08), pitch_jitter=rng.uniform(0.0, 0.8),
                   led_glow=rng.uniform(0.0, 0.6) if rng.random() < 0.5 else 0.0)

    @classmethod
    def none(cls) -> "Effects":
        return cls(blur=0, noise=0, gain=1, motion_blur=0, pitch_jitter=0, led_glow=0)


class Simulator:
    def __init__(self, track: Track, cam: CameraModel, car: CarParams | None = None,
                 effects: Effects | None = None, fps: float = 25.0, seed: int = 0,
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
        self.fps = fps
        self.rng = np.random.default_rng(seed)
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
        self.cmd = (50.0, 0.0)
        self.t = 0.0
        self.progress = 0.0
        self._last_s = self.track.locate(np.array([[x, y]]))[2][0]
        self.exited = False        # left the track at least once
        self.exit_time = None      # first time
        self.exits = 0             # how many times it left the track
        self.time_off = 0.0        # seconds with a wheel outside the track
        self._off = False
        self.lost = False          # so far off that it cannot come back (ends the run)
        self.offsets = []
        self.lap_times = []        # time each lap was completed
        self.frames = deque()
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
        """The newest frame that has 'arrived', i.e. was taken `latency` seconds ago."""
        while len(self.frames) > 1 and self.frames[1][0] <= self.t - self.car.latency:
            self.frames.popleft()
        _, frame, pose = self.frames[0]
        self.frame_pose = pose            # where the delivered frame was taken (for checking perception)
        if not self.render:               # fast mode: no picture, the camera that would have taken it
            self.frame_camera, frame = frame, None
        return True, frame, self.t

    def send(self, wheel: float, speed: float):
        self.cmd = (float(np.clip(wheel, 0, 100)), float(np.clip(speed, 0, 100)))

    def advance(self, dt: float, substeps: int = 4):
        c = self.car
        wheel, speed = self.cmd
        side_max = c.max_steer_right_deg if wheel >= 50.0 else c.max_steer_left_deg
        target_steer = np.radians(side_max) * (wheel - 50.0) / 50.0
        target_v = 0.0 if speed < c.min_speed_pct else c.max_speed * speed / 100.0
        h = dt / substeps
        for _ in range(substeps):
            self.steer += (target_steer - self.steer) * min(1.0, h / max(c.steer_tau, 1e-3))
            self.v += (target_v - self.v) * min(1.0, h / max(c.speed_tau, 1e-3))
            self.x += self.v * np.cos(self.heading) * h
            self.y += self.v * np.sin(self.heading) * h
            self.heading += self.v / c.wheelbase * np.tan(self.steer) * h
        self.t += dt
        self._dt = dt
        self._truth()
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
                if not self.exited:
                    self.exited, self.exit_time = True, self.t
        self._off = off_now
        if abs(off[0]) > 1.5 * self.track.road_width:    # far from the road: it will not come back
            self.lost = True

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

    # ---------- rendering ----------
    def _render_now(self):
        if len(self.renderers) > 1 and self.rng.random() < 0.3:
            self._tilt = int(np.clip(self._tilt + self.rng.choice([-1, 1]), -2, 2))
        renderer = self.renderers[self._tilt + len(self.renderers) // 2]
        pose = self.camera_pose()
        if not self.render:              # fast mode: the camera that would have taken the picture
            self.frames.append((self.t, renderer, pose))
            return
        img = renderer.render(self.board, PPU, pose)
        img = self._effects(img)
        self.frames.append((self.t, img, pose))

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
        if fx.gain != 1.0:
            img = cv2.convertScaleAbs(img, alpha=fx.gain)
        if fx.noise > 0:
            if self._noise is None:   # a few noise images, reused at random (much faster)
                self._noise = [self.rng.normal(0, fx.noise, img.shape).astype(np.int16) for _ in range(6)]
            n = self._noise[int(self.rng.integers(0, len(self._noise)))]
            img = cv2.add(img.astype(np.int16), n, dtype=cv2.CV_16S)
            img = np.clip(img, 0, 255).astype(np.uint8)
        return img

    # ---------- summary ----------
    def summary(self) -> dict:
        off = np.abs(np.array(self.offsets)) if self.offsets else np.zeros(1)
        minutes = max(self.t, 1e-6) / 60.0
        return {
            "time": round(self.t, 2),
            "laps": self.laps,
            "laps_per_min": round(float(self.progress / self.track.length / minutes), 2),
            "exited": self.exited,
            "exits": self.exits,
            "time_off": round(self.time_off, 2),
            "lost": self.lost,
            "exit_time": None if self.exit_time is None else round(self.exit_time, 2),
            "mean_offset": round(float(off.mean()), 3),
            "max_offset": round(float(off.max()), 3),
            "road_width": round(self.track.road_width, 2),
            "lap_times": list(self.lap_times),
            # the class pass bar: a full lap in under 60 s before any exit
            "clean_lap": bool(self.lap_times) and self.lap_times[0] < 60.0 and
                         (self.exit_time is None or self.exit_time > self.lap_times[0]),
        }
