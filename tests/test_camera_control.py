import csv
from types import SimpleNamespace

import numpy as np

from helpers import make_camera
from racer.calibration import fit_camera
from racer.camera import CameraModel
from racer.control import ControlParams, Controller
from racer.recorder import Recorder


# ---------- camera ----------
def test_floor_to_image_and_back():
    cam = make_camera()
    cam.k1 = -0.1
    X = np.array([-1.0, 0.0, 1.5, 0.3])
    Y = np.array([2.0, 5.0, 3.0, 9.0])
    u, v, ok = cam.ground_to_image(X, Y)
    assert ok.all()
    X2, Y2, ok2 = cam.image_to_ground(u, v)
    assert ok2.all()
    assert np.allclose(X, X2, atol=1e-3) and np.allclose(Y, Y2, atol=1e-3)


def test_profile_save_load(tmp_path):
    cam = make_camera()
    cam.save(tmp_path / "p.yaml")
    back = CameraModel.load(tmp_path / "p.yaml")
    assert back.fx == cam.fx and back.bev.px_per_unit == cam.bev.px_per_unit


def test_calibration_recovers_tilt_and_roll():
    truth = make_camera()
    truth.pitch_deg, truth.roll_deg, truth.k1 = 6.0, -2.0, -0.05
    ys = np.linspace(2, 8, 6)
    left = np.column_stack(truth.ground_to_image(np.full_like(ys, -1.4), ys)[:2])
    right = np.column_stack(truth.ground_to_image(np.full_like(ys, 1.4), ys)[:2])
    dy = np.arange(2.0, 8.0, 0.9)
    dashes = np.column_stack(truth.ground_to_image(np.zeros_like(dy), dy)[:2])
    cam, rms = fit_camera(truth.width, truth.height, left, right, dashes, hfov_deg=100)
    assert rms < 1e-3
    assert abs(cam.pitch_deg - 6.0) < 0.3
    # roll is only weakly fixed by one straight road (one vanishing point), so allow 1 degree
    assert abs(cam.roll_deg + 2.0) < 1.0


# ---------- controller ----------
def view_with(points, visible=10.0, conf=1.0):
    return SimpleNamespace(center=np.asarray(points, float), visible_length=visible, confidence=conf)


def run(ctrl, view, seconds, enabled=True, dt=0.04):
    cmd = None
    for _ in range(int(seconds / dt)):
        cmd = ctrl.step(view, dt, enabled)
    return cmd


def straight(x=0.0):
    return [[x, y] for y in np.arange(1.5, 10, 0.1)]


def test_straight_is_center_and_fast():
    cmd = run(Controller(), view_with(straight()), 2.0)
    assert abs(cmd.wheel - 50) < 1
    assert cmd.speed >= ControlParams().max_speed - 1


def test_line_to_the_right_steers_right():
    cmd = run(Controller(), view_with(straight(x=0.8)), 1.0)
    assert cmd.wheel > 55


def test_sharp_turn_is_slower_than_straight():
    ang = np.linspace(0, np.pi / 2, 60)
    turn = [[-3 + 3 * np.cos(a), 1.5 + 3 * np.sin(a)] for a in ang]   # bends left
    slow = run(Controller(), view_with(turn), 2.0)
    fast = run(Controller(), view_with(straight()), 2.0)
    assert slow.speed < fast.speed
    assert slow.wheel < 50


def test_short_visibility_is_slower():
    short = run(Controller(), view_with(straight(), visible=3.0), 2.0)
    long = run(Controller(), view_with(straight(), visible=10.0), 2.0)
    assert short.speed < long.speed


def test_stops_when_line_lost_without_recovery():
    ctrl = Controller(ControlParams(recovery_time=0.0))
    run(ctrl, view_with(straight()), 1.0)
    lost = SimpleNamespace(center=None, visible_length=0.0, confidence=0.0)
    assert run(ctrl, lost, 0.2).speed > 0          # short gap: keep going
    assert run(ctrl, lost, 0.5).speed == 0         # after 0.5 s: stop (FR-7.2)


def test_recovery_turns_toward_where_the_line_went_then_stops():
    ctrl = Controller(ControlParams(recovery_time=1.0, recovery_speed=25.0))
    ang = np.linspace(0, np.pi / 3, 40)
    left_turn = [[-3 + 3 * np.cos(a), 1.5 + 3 * np.sin(a)] for a in ang]
    run(ctrl, view_with(left_turn), 1.0)
    lost = SimpleNamespace(center=None, visible_length=0.0, confidence=0.0)
    cmd = run(ctrl, lost, 0.8)                     # past the short gap: recovering
    assert cmd.limit == "recovering" and cmd.wheel < 30 and 0 < cmd.speed <= 30
    cmd = run(ctrl, lost, 1.0)                     # recovery time over: stop
    assert cmd.speed == 0


def test_no_speed_before_start():
    cmd = run(Controller(), view_with(straight()), 1.0, enabled=False)
    assert cmd.speed == 0 and cmd.wheel == 50


# ---------- recording ----------
def test_recorder_one_row_per_frame(tmp_path):
    rec = Recorder(tmp_path, fps=25)
    frame = np.zeros((48, 64, 3), np.uint8)
    for i in range(10):
        rec.write(i / 25, i, frame, frame, 50.0, 30.0)
    rec.close()
    with open(rec.folder / "commands.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["time", "frame", "wheel", "speed"]
    assert len(rows) == 11
    assert (rec.folder / "original.mp4").exists() and (rec.folder / "overlay.mp4").exists()
