"""The control loop: source -> perception -> controller -> overlay -> recording.

The same loop serves every mode (SRS 2.2). For now: Video mode, which shows and
records the overlay and the required commands for a recorded FPV video
(assignment requirement 2a).
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .config import load_profile
from .control import ControlParams, Controller
from .overlay import draw_overlay
from .perception import Perception
from .recorder import Recorder


def run_video(path: str, cfg: dict, show: bool | None = None, record: bool = True,
              max_frames: int | None = None) -> dict:
    from .sources import VideoFileSource

    src = VideoFileSource(path)
    cam = load_profile(cfg.get("camera_profile", "auto"), *src.size)
    perception = Perception(cam, cfg.get("perception"))
    controller = Controller(ControlParams.from_dict(cfg.get("control")))
    show = cfg.get("show_window", True) if show is None else show
    debug = cfg.get("debug_overlay", True)
    rec = Recorder(cfg.get("recordings_folder", "runs"), src.fps, name=_stem(path)) if record else None

    dt = 1.0 / src.fps
    times, sources, speeds = [], [], []
    try:
        while True:
            ok, frame, t = src.read()
            if not ok or (max_frames and src.index >= max_frames):
                break
            t0 = time.perf_counter()
            view = perception.process(frame)
            cmd = controller.step(view, dt)
            times.append(time.perf_counter() - t0)
            sources.append(view.source)
            speeds.append(cmd.speed)
            over = draw_overlay(frame, cam, view, cmd, debug=debug)
            if rec:
                rec.write(t, src.index, frame, over, cmd.wheel, cmd.speed, dt, view.moved, view.turned)
            if show:
                cv2.imshow("Amazing Race - overlay (q to quit)", over)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        src.close()
        if rec:
            rec.close()
        if show:
            cv2.destroyAllWindows()

    times_ms = np.array(times) * 1000 if times else np.array([0.0])
    n = max(len(sources), 1)
    summary = {
        "frames": len(sources),
        "profile": cam.name,
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "fps_possible": float(1000 / max(np.median(times_ms), 1e-6)),
        "dashes_pct": 100 * sources.count("dashes") / n,
        "edges_pct": 100 * sources.count("edges") / n,
        "none_pct": 100 * sources.count("none") / n,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "folder": str(rec.folder) if rec else None,
    }
    return summary


def _stem(path: str) -> str:
    from pathlib import Path
    return Path(path).stem


# ---------------------------------------------------------------- Simulation mode
def minimap(sim, size: int = 220) -> np.ndarray:
    """Top-down map of the track with the car, for watching a simulated run."""
    import cv2
    tr = sim.track
    c = tr.center
    lo, hi = c.min(axis=0) - tr.road_width, c.max(axis=0) + tr.road_width
    k = size / float(np.max(hi - lo))
    img = np.full((int((hi - lo)[1] * k) + 1, int((hi - lo)[0] * k) + 1, 3), 30, np.uint8)
    pts = ((c - lo) * k).astype(np.int32)
    cv2.polylines(img, [pts], True, (90, 90, 90), max(1, int(tr.road_width * k)))
    cv2.polylines(img, [pts], True, (0, 200, 255), 1)
    wheels = ((sim.wheels() - lo) * k).astype(np.int32)
    cv2.fillConvexPoly(img, wheels[[0, 2, 3, 1]], (0, 0, 255) if sim._off else (60, 220, 60))
    return img


def run_sim(cfg: dict, seed: int = 0, style: str | None = None, duration: float = 60.0,
            realtime: bool = True, show: bool | None = None, record: bool = True,
            randomize: bool | None = None, stop_on_exit: bool = False, params: dict | None = None,
            track=None) -> dict:
    """Drive the simulated car with the same perception and controller as the real car."""
    import cv2
    from .camera import CameraModel
    from .sim.simulator import CarParams, Effects, Simulator
    from .sim.track import random_track

    sim_cfg = cfg.get("sim", {})
    randomize = sim_cfg.get("randomize", True) if randomize is None else randomize
    fps = sim_cfg.get("fps")
    cam = CameraModel.load(_resolve(sim_cfg.get("camera_profile", "profiles/car_1280.yaml")))
    track = track or random_track(seed, style)
    rng = np.random.default_rng(seed + 7)
    if randomize:
        car, fx = CarParams.random(rng), Effects.random(rng)
        cam_err = (float(rng.normal(0, 0.5)), float(rng.normal(0, 0.5)))
    else:
        car, fx, cam_err = CarParams.from_dict(sim_cfg.get("car")), Effects(), (0.0, 0.0)
    sim = Simulator(track, cam, car, fx, fps=fps, seed=seed, camera_error=cam_err)
    perception = Perception(cam, cfg.get("perception"))
    controller = Controller(ControlParams.from_dict(params if params is not None else cfg.get("control")))
    show = cfg.get("show_window", True) if show is None else show
    debug = cfg.get("debug_overlay", False)
    rec = Recorder(cfg.get("recordings_folder", "runs"), sim.fps, name=f"sim_{track.name}") if record else None

    tick = 0.01                    # the loop checks for a new frame this often; physics runs finer
    last = None
    times, sources = [], []
    wall0 = time.perf_counter()
    try:
        while sim.t < duration:
            ok, frame, t = sim.read()
            if not sim.frame_is_new:   # like the real loop: decide only when a new frame arrives
                sim.advance(tick)
                if sim.lost:
                    break
                continue
            # time between the frames' capture (the stream's own timestamps), not their arrival:
            # arrival times jitter with the WiFi, and speed is measured over this interval
            dt = sim.frame_time - last if last is not None else 1.0 / sim.fps
            last = sim.frame_time
            t0 = time.perf_counter()
            view = perception.process(frame, dt)
            cmd = controller.step(view, max(dt, 1e-3))
            times.append(time.perf_counter() - t0)
            sources.append(view.source)
            sim.send(cmd.wheel, cmd.speed)
            if rec or show:
                over = draw_overlay(frame, cam, view, cmd, debug=debug)
                mm = minimap(sim)
                h, w = mm.shape[:2]
                over[over.shape[0] - h - 5:over.shape[0] - 5, 5:5 + w] = mm
                status = f"lap {sim.laps}  t {sim.t:4.1f}s  exits {sim.exits}" + ("  OFF TRACK" if sim._off else "")
                cv2.putText(over, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(over, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                if rec:
                    rec.write(sim.frame_time, len(times) - 1, frame, over, cmd.wheel, cmd.speed, dt,
                              view.moved, view.turned)
                if show:
                    cv2.imshow("Amazing Race - simulator (q to quit)", over)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
            sim.advance(tick)
            if sim.lost or (sim.exited and stop_on_exit):
                break
            if realtime:
                lag = sim.t - (time.perf_counter() - wall0)
                if lag > 0:
                    time.sleep(lag)
    finally:
        if rec:
            rec.close()
        if show:
            cv2.destroyAllWindows()

    out = sim.summary()
    times_ms = np.array(times) * 1000 if times else np.array([0.0])
    n = max(len(sources), 1)
    out.update({"track": track.name, "style": track.style, "median_ms": float(np.median(times_ms)),
                "no_line_pct": round(100 * sources.count("none") / n, 1),
                "folder": str(rec.folder) if rec else None})
    return out


def _resolve(path: str):
    """A path as given, or relative to the project folder."""
    from pathlib import Path
    from .config import ROOT
    p = Path(path)
    return p if p.is_absolute() or p.exists() else ROOT / p
