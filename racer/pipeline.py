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
                rec.write(t, src.index, frame, over, cmd.wheel, cmd.speed)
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
        "held_pct": 100 * sources.count("held") / n,
        "none_pct": 100 * sources.count("none") / n,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "folder": str(rec.folder) if rec else None,
    }
    return summary


def _stem(path: str) -> str:
    from pathlib import Path
    return Path(path).stem
