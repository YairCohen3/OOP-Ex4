"""The control loop: source -> perception -> controller -> overlay -> recording.

The same loop serves every mode (SRS 2.2): Video mode (a recorded FPV video: the overlay and the
required commands, assignment requirement 2a), Simulation mode, and Real car mode (the car's
video over RTSP, commands over UDP, as the course's starting point connects to it; D44).
"""
from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np

from .config import load_profile
from .control import ControlParams, Controller
from .control.lap_map import make_controller
from .overlay import draw_overlay
from .perception import Perception
from .recorder import Recorder


def run_video(path: str, cfg: dict, show: bool | None = None, record: bool = True,
              max_frames: int | None = None) -> dict:
    from .sources import VideoFileSource

    src = VideoFileSource(path)
    cam = load_profile(cfg.get("camera_profile", "auto"), *src.size)
    perception = Perception(cam, cfg.get("perception"))
    controller = make_controller(cfg.get("control"))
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
        "dashes_pct": 100 * sum(str(x).endswith("dashes") for x in sources) / n,
        "edges_pct": 100 * sum("edge" in str(x) for x in sources) / n,
        "none_pct": 100 * sum(str(x).endswith("none") for x in sources) / n,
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
    b_lo = np.asarray(tr.origin, float)                    # the board: its border is a "wall" (D54)
    b_hi = np.asarray(tr.canvas_size, float) - b_lo
    lo = np.minimum(c.min(axis=0) - tr.road_width, b_lo - 0.5)
    hi = np.maximum(c.max(axis=0) + tr.road_width, b_hi + 0.5)
    k = size / float(np.max(hi - lo))
    img = np.full((int((hi - lo)[1] * k) + 1, int((hi - lo)[0] * k) + 1, 3), 30, np.uint8)
    cv2.rectangle(img, tuple(((b_lo - lo) * k).astype(int)), tuple(((b_hi - lo) * k).astype(int)), (0, 0, 200), 2)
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
    from .sim.simulator import CarParams, Effects, Simulator, draw_car
    from .sim.track import random_track

    sim_cfg = cfg.get("sim", {})
    randomize = sim_cfg.get("randomize", True) if randomize is None else randomize
    fps = sim_cfg.get("fps")
    cam = CameraModel.load(_resolve(sim_cfg.get("camera_profile", "profiles/car_1280.yaml")))
    track = track or random_track(seed, style)
    rng = np.random.default_rng(seed + 7)
    if randomize:
        car, fx = draw_car(sim_cfg, rng), Effects.random(rng)
        cam_err = (float(rng.normal(0, 0.5)), float(rng.normal(0, 0.5)))
    else:
        car, fx, cam_err = CarParams.from_dict(sim_cfg.get("car")), Effects(), (0.0, 0.0)
    sim = Simulator(track, cam, car, fx, fps=fps, seed=seed, camera_error=cam_err)
    perception = Perception(cam, cfg.get("perception"))
    controller = make_controller(params if params is not None else cfg.get("control"))
    show = cfg.get("show_window", True) if show is None else show
    debug = cfg.get("debug_overlay", False)
    rec = Recorder(cfg.get("recordings_folder", "runs"), sim.fps, name=f"sim_{track.name}") if record else None

    tick = 0.01                    # the loop checks for a new frame this often; physics runs finer
    process_time = float(sim_cfg.get("process_time", 0.0))
    # or this many times this computer's own processing time: the car's laptop took about 4 times
    # as long as the development machine for the same frames (17 December 2026)
    process_scale = float(sim_cfg.get("process_scale", 0.0))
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
            view = perception.process(frame, dt, hint=controller.motion_hint(dt))
            cmd = controller.step(view, max(dt, 1e-3))
            times.append(time.perf_counter() - t0)
            sources.append(view.source)
            pt = process_time + process_scale * times[-1]
            if pt > 0:
                # the laptop's processing time: the car drives on with the last command meanwhile,
                # and the next frame is the newest one when processing ends (frames in between are
                # never seen) - the real car was processed at 7 frames a second while driving
                sim.advance(pt)
                if sim.lost:
                    break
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


# ---------------------------------------------------------------- Real car mode
CAR_KEYS = """Keys (click the video window first; English keyboard layout):
  G          go: start driving (the car waits, stopped, until then)
  SPACE      stop (G to go again)
  Q / ESC    quit (stops the car first)
 manual mode only (python run.py car --manual), to check directions and trim:
  A / D      steer left / right    C  straight
  W / S      more / less speed (S below 0: backward)      X  stop + straight"""


def _terminal_key() -> int:
    """A key pressed in the terminal window (Windows), or 255: so SPACE and Q work whichever window
    has the keyboard - the video window or the terminal (D58: SPACE once did not reach the video window)."""
    try:
        import msvcrt
    except ImportError:
        return 255
    if not msvcrt.kbhit():
        return 255
    ch = msvcrt.getwch()
    return ord(ch.lower()) if len(ch) == 1 else 255


def run_car(cfg: dict, mode: str = "auto", source=None, link=None, show: bool | None = None,
            record: bool = True, duration: float | None = None, go: bool = False,
            dry_run: bool = False, ui=None) -> dict:
    """Drive the real car (SRS 2.2, Real car mode; D44): the car's RTSP video in, UDP commands out,
    exactly as the course's starting point connects to it, with our perception and controller.

    mode: "auto"      drive autonomously;
          "calibrate" the calibration drive (D42): steering on the line, the throttle test schedule;
                      at the end the car stops and its fitted numbers are printed and saved;
          "manual"    keyboard driving (as in the starting point), with the overlay and recording.
    source / link: for tests (a recorded video, a dry-run link). dry_run: no packets are sent.
    ui: the web app's hub (web app): its keys are read like the keyboard's, each frame's overlay and
    telemetry go to it, and the car stops if the driver's page stops answering.
    Safety (FR-7): the car starts stopped and waits for G; it stops when no new frame has come
    for `car.video_timeout` seconds, when processing fails, and always on exit.
    """
    from .car import CarLink
    from .sources import RtspSource

    car_cfg = cfg.get("car", {})
    own_source = source is None
    src = source
    video_ = str(car_cfg.get("video", "rtsp")).lower()
    if src is None and video_ in ("udp", "udp_or_rtsp"):
        # the car's own UDP stream: about 0.2 s behind where RTSP is 0.95 s (25 Dec.); RTSP if it fails
        try:
            from .sources.udp import UdpSource
            err_ = None
            for try_ in range(3):                               # 25 Dec. 18:20: once it did not start - try again
                try:
                    src = UdpSource(str(car_cfg.get("ip", "172.16.11.1")), int(car_cfg.get("video_cmd_port", 23459)),
                                    int(car_cfg.get("video_udp_port", 1234)))
                    break
                except Exception as e_:
                    err_ = e_
                    print(f"UDP video, try {try_ + 1} of 3: {e_}")
                    time.sleep(1.0)
            if src is None:
                raise err_
            print(f"Video: the car's UDP stream ({src.codec}, {src.size[0]}x{src.size[1]})")
            # control settings named "..._udp" replace their own with the UDP video (tuned for its short delay)
            ctl_ = cfg.setdefault("control", {})
            for k_, v_ in list(ctl_.items()):
                if k_.endswith("_udp"):
                    ctl_[k_[:-4]] = v_
                    print(f"UDP video: {k_[:-4]} = {v_}")
        except Exception as e:                                  # PyAV missing, no answer, ...
            if video_ == "udp":
                # 25 Dec. 18:24, Yair: UDP only - no quiet fall back to RTSP and its slower settings
                raise ConnectionError(f"No video from the car over UDP ({e}). Is the computer on the car's WiFi? "
                                      f"Connect to it, then press Connect again.") from e
            print(f"UDP video did not work ({e}): using RTSP - the RTSP settings (slower, 0.95 s late)")
            if ui is not None:
                try:
                    ui.event("video", "UDP video did not start: RTSP, its slower settings")
                except Exception:
                    pass
            src = None
    if src is None:
        src = RtspSource(car_cfg.get("video_url", "rtsp://172.16.11.1/live/ch00_1"),
                         options=car_cfg.get("rtsp_options", RtspSource.LOW_DELAY) or None)
    link = link or CarLink(car_cfg, dry_run=dry_run)
    link.start()
    cam = load_profile(cfg.get("camera_profile", "auto"), *src.size)
    if car_cfg.get("bev_px_per_unit"):
        # a coarser top view (25 Dec.): 20 pixels a camera height, not 30 - the picture's processing about 35% faster
        # (more decisions a second); on recorded drives the steering came out the same (correlation 0.995)
        cam.bev.px_per_unit = float(car_cfg["bev_px_per_unit"])
    perception = Perception(cam, cfg.get("perception"))
    controller = make_controller(cfg.get("control"))
    drive = None
    if mode == "calibrate":
        from .car_calibration import CalibrationDrive
        drive = CalibrationDrive(controller, start_pct=float(car_cfg.get("calib_start_pct", 25.0)))
        duration = drive.duration if duration is None else min(duration, drive.duration)
    show = cfg.get("show_window", True) if show is None else show
    debug = cfg.get("debug_overlay", False)
    rec = Recorder(cfg.get("recordings_folder", "runs"), src.fps, name=f"car_{mode}",
                   overlay_scale=float(cfg.get("overlay_video_scale", 1.0))) if record else None
    timeout = float(car_cfg.get("video_timeout", 0.5))
    manual_wheel, manual_speed = 50.0, 0.0
    from .manual_pad import ManualPad
    pad = ManualPad(car_cfg) if (mode == "manual" and ui is not None and hasattr(ui, "pad_state")) else None
    pad_t = time.monotonic()
    step_wheel, step_speed = float(car_cfg.get("manual_wheel_step", 10)), float(car_cfg.get("manual_speed_step", 5))
    # safety (D58): a cap on the throttle whatever the program asks, and a stop when the line has
    # not been seen for a while (not in manual mode)
    speed_cap = float(car_cfg.get("speed_cap_pct", 100.0))
    lost_stop = float(car_cfg.get("lost_line_stop_s", 0.0))
    blind_for = 0.0
    if ui is not None and rec is not None:
        ui.started(rec.folder)
    v_of = getattr(getattr(controller, "base", controller), "_v_of", None)
    cp = getattr(controller, "p", None)
    steer_l = float(getattr(cp, "max_steer_left_deg", 20.0))
    steer_r = float(getattr(cp, "max_steer_right_deg", 20.0))
    if ui is not None:
        ui.limits = {"steer_left_deg": steer_l, "steer_right_deg": steer_r, "speed_cap": speed_cap}
    fps_t = deque(maxlen=30)
    new_dt = deque(maxlen=10)
    min_fps = float(car_cfg.get("min_fps", 0.0))

    driving = bool(go)
    t_go = None
    last_t = None
    last_new = time.monotonic()
    times, sources_seen = [], []
    stopped_reason = "quit"
    print(CAR_KEYS)
    try:
        while True:
            ok, frame, t = src.read()
            if not ok:
                stopped_reason = "video ended"
                break
            is_new = getattr(src, "is_new", True)
            now = time.monotonic()
            if not is_new:
                if now - last_new > timeout:             # no video: stop at once (FR-7)
                    link.stop_car()
                time.sleep(0.002)
                key = cv2.waitKey(1) & 0xFF if show else 255
                if key == 255:
                    key = _terminal_key()
                if key == 255 and ui is not None:
                    key = ui.key()
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):                      # stop even between frames (D58)
                    driving, t_go = False, None
                    link.stop_car()
                continue
            last_new = now
            ft = getattr(src, "frame_time", t)
            dt = ft - last_t if last_t is not None else 1.0 / src.fps
            last_t = ft
            dt = dt if 0 < dt < 1.0 else 1.0 / src.fps
            new_dt.append(dt)
            if driving and mode != "manual" and min_fps > 0 and len(new_dt) == new_dt.maxlen \
                    and float(np.median(new_dt)) > 1.0 / min_fps:
                # the camera's pictures come too slowly (19 Dec. 22:01: 3.8 a second instead of 10 - every
                # steering decision a quarter of a second late, and the car left the road in the U-turn)
                driving, t_go = False, None
                rate = 1.0 / float(np.median(new_dt))
                print(f"STOPPED: the camera sends only {rate:.1f} pictures a second (needs {min_fps:.0f}). "
                      "Check the camera's connection and the laptop's power, then press G.")
                if ui is not None:
                    ui.event("stop", f"the camera sends only {rate:.1f} pictures a second")
                new_dt.clear()

            t0 = time.perf_counter()
            view = perception.process(frame, dt, hint=controller.motion_hint(dt))
            if driving and t_go is None:
                t_go = ft
            run_t = (ft - t_go) if t_go is not None else 0.0
            if mode == "calibrate" and driving:
                cmd = drive.step(view, dt, run_t)
            else:
                cmd = controller.step(view, dt)
            times.append(time.perf_counter() - t0)
            sources_seen.append(view.source)

            in_u = bool(getattr(getattr(controller, "base", controller), "u_dir", 0)) \
                or abs(float(getattr(cmd, "wheel", 50.0)) - 50.0) > 40.0     # turning hard: lines leave the view
            if driving and mode != "manual" and lost_stop > 0:
                blind_for = blind_for + dt if view.source in ("none", "lost") else 0.0
                # in a U-turn the lines leave the picture coming round: longer (18 Dec.)
                if blind_for > (max(lost_stop, float(car_cfg.get("u_blind_s", 3.0))) if in_u else lost_stop):
                    driving, t_go = False, None
                    print(f"STOPPED: no line for {blind_for:.1f} s. Put the car back on the line, press G.")
                    if ui is not None:
                        ui.event("stop", "the road's edge lines were lost")
                    blind_for = 0.0
            in_u = bool(getattr(getattr(controller, "base", controller), "u_dir", 0))
            if driving and mode != "manual" and getattr(view, "lane_switch", False) and not in_u:
                driving, t_go = False, None              # another lane's line: stop, wait for G (D59)
                print("STOPPED: the line jumped sideways (another lane?). Put the car back on its line, press G.")
                if ui is not None:
                    ui.event("stop", "the road line jumped sideways")
            if driving and mode != "manual" and cmd.limit in ("floor stop", "border stop"):
                driving, t_go = False, None              # the board's border ahead: stop, wait for G (D59)
                print("STOPPED: the board's border is ahead. Put the car back on the line, press G.")
                if ui is not None:
                    ui.event("stop", "the board's border is ahead")
            if driving and ui is not None and ui.stale():
                driving, t_go = False, None              # the driver's page is gone: stop (web app)
                print("STOPPED: the web page stopped answering.")
                ui.event("stop", "the web page stopped answering")
            if mode == "manual" and pad is not None:
                # game-style keys held in the web page (24 Dec.): gas starts the drive by itself
                gas, brk, st = ui.pad_state()
                now_ = time.monotonic()
                if (gas or brk) and not driving:
                    ui.event("go")
                    driving = True
                pw, ps = pad.update(gas, brk, st, now_ - pad_t)
                pad_t = now_
                wheel, speed = pw, ps if driving else 0.0
            elif mode == "manual":
                wheel, speed = manual_wheel, manual_speed if driving else 0.0
            elif driving:
                wheel, speed = cmd.wheel, cmd.speed
            else:
                wheel, speed = 50.0, 0.0
                controller.reset()                       # start fresh when G is pressed
            speed = float(np.clip(speed, -speed_cap, speed_cap))
            link.send(wheel, speed)

            if rec or show or ui is not None:
                cmd.wheel, cmd.speed = wheel, speed      # the overlay shows what was sent
                over = draw_overlay(frame, cam, view, cmd, debug=debug)
                state = {"auto": "DRIVING", "calibrate": "CALIBRATING", "manual": "MANUAL"}[mode] \
                    if driving else "STOPPED - press G"
                cv2.putText(over, state, (10, over.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(over, state, (10, over.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (60, 220, 60) if driving else (0, 0, 255), 2)
                if rec:
                    rec.write(ft, src.index, frame, over, wheel, speed, dt, view.moved, view.turned)
                if ui is not None:
                    fps_t.append(now)
                    fl = getattr(view, "floor", None)
                    v_hs = float(v_of(abs(speed))) if (v_of and speed) else 0.0
                    ui.publish(over, {
                        "state": ("driving" if driving else "stopped"), "mode": mode,
                        "run_time": round(run_t, 2), "wheel": round(wheel, 1), "speed": round(speed, 1),
                        "speed_cm_s": round(v_hs * 3.2, 1), "speed_h_s": round(v_hs, 2),
                        "steer_deg": round((wheel - 50) / 50 * (steer_r if wheel >= 50 else steer_l), 1),
                        "limit": cmd.limit, "source": view.source,
                        "clearance": None if getattr(cmd, "clearance", None) is None else round(cmd.clearance, 2),
                        "floor": None if fl is None else round(float(fl[0]), 2),
                        "walls": len(getattr(view, "walls", []) or []),
                        "fps": round((len(fps_t) - 1) / (fps_t[-1] - fps_t[0]), 1) if len(fps_t) > 2 else 0.0,
                        "lost_frames": getattr(src, "lost", 0), "duration": duration,
                        "proc_ms": round(1000.0 * times[-1], 1) if times else None,   # perception + control
                        "folder": str(rec.folder) if rec else None})
                key = 255
                if show:
                    cv2.imshow("Amazing Race - real car (G go, SPACE stop, Q quit)", over)
                    key = cv2.waitKey(1) & 0xFF
                if key == 255:
                    key = _terminal_key()
                if key == 255 and ui is not None:
                    key = ui.key()
                if key in (ord("q"), 27):
                    break
                if key == ord("g"):
                    if not driving and ui is not None:
                        ui.event("go")
                    driving = True
                elif key == ord(" "):
                    if driving and ui is not None:
                        ui.event("stop", "SPACE")
                    driving, t_go = False, None
                    link.stop_car()
                elif mode == "manual":
                    if key == ord("a"):
                        manual_wheel = max(0.0, manual_wheel - step_wheel)
                    elif key == ord("d"):
                        manual_wheel = min(100.0, manual_wheel + step_wheel)
                    elif key == ord("c"):
                        manual_wheel = 50.0
                    elif key == ord("w"):
                        manual_speed = min(100.0, manual_speed + step_speed)
                    elif key == ord("s"):
                        manual_speed = max(-100.0, manual_speed - step_speed)   # below 0: backward (D56)
                    elif key == ord("x"):
                        manual_wheel, manual_speed = 50.0, 0.0
            if duration is not None and t_go is not None and run_t >= duration:
                stopped_reason = "time up"
                if ui is not None:
                    ui.event("end", "time up")
                break
    except Exception:
        link.stop_car()                                  # processing failed: stop first (FR-7)
        raise
    finally:
        link.close()                                     # 10 x stop + straight (starting point)
        if own_source:
            src.close()
        if rec:
            rec.close()
        if show:
            cv2.destroyAllWindows()

    out = {"mode": mode, "frames": len(sources_seen), "stopped": stopped_reason,
           "lost_frames": getattr(src, "lost", 0), "packets_sent": link.sent,
           "median_ms": float(np.median(np.array(times) * 1000)) if times else 0.0,
           "no_line_pct": round(100 * sources_seen.count("none") / max(len(sources_seen), 1), 1),
           "folder": str(rec.folder) if rec else None}
    if mode == "calibrate" and drive is not None and drive.log:
        import json
        from .car_calibration import fit, settings_from
        fitted = fit(drive.log, wheelbase=cfg.get("control", {}).get("wheelbase", 1.375))
        out["calibration"] = fitted
        out["settings"] = settings_from(fitted)
        if rec:
            (rec.folder / "calibration.json").write_text(json.dumps(out["settings"] | {"fit": fitted}, indent=1))
    return out
