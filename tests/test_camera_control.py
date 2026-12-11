import pytest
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
def view_with(points, visible=10.0, conf=1.0, moved=None):
    return SimpleNamespace(center=np.asarray(points, float), visible_length=visible, confidence=conf,
                           moved=moved)


def run(ctrl, view, seconds, enabled=True, dt=0.04):
    cmd = None
    for _ in range(int(seconds / dt)):
        cmd = ctrl.step(view, dt, enabled)
    return cmd


def straight(x=0.0):
    return [[x, y] for y in np.arange(1.5, 10, 0.1)]


def left_turn(radius=3.0, sweep=np.pi / 2):
    ang = np.linspace(0, sweep, 60)
    return [[-radius + radius * np.cos(a), 1.5 + radius * np.sin(a)] for a in ang]


def test_straight_is_center_and_targets_max_speed():
    cmd = run(Controller(), view_with(straight(), moved=0.1), 1.0)
    assert abs(cmd.wheel - 50) < 1
    assert cmd.speed_target == ControlParams().max_speed


def test_line_to_the_right_steers_right():
    # 0.8 to the side is still inside the lane band (the planner may stay there): use 1.6
    cmd = run(Controller(), view_with(straight(x=1.6)), 1.0)
    assert cmd.wheel > 55


def test_turn_and_short_visibility_lower_the_target_speed():
    straight_t = run(Controller(), view_with(straight()), 0.5).speed_target
    turn = run(Controller(), view_with(left_turn()), 0.5)
    short = run(Controller(), view_with(straight(), visible=2.5), 0.5).speed_target
    assert turn.speed_target < straight_t and turn.wheel < 50
    assert short < straight_t


def test_regulator_speeds_up_when_slow_and_slows_down_when_fast():
    p = ControlParams(max_speed=6.0)
    slow = run(Controller(p), view_with(straight(), moved=2.0 * 0.04), 2.0)    # measured 2 < 6
    fast = run(Controller(p), view_with(straight(), moved=12.0 * 0.04), 2.0)   # measured 12 > 6
    assert slow.speed > p.start_output > fast.speed


def test_same_settings_suit_fast_and_slow_cars():
    """A car twice as fast per % ends at about half the Speed % for the same real speed."""
    def settle(gain):              # camera heights per second per Speed %
        ctrl, v = Controller(ControlParams(max_speed=6.0)), 0.0
        for _ in range(400):
            cmd = ctrl.step(view_with(straight(), moved=v * 0.04), 0.04)
            v += (gain * cmd.speed - v) * 0.2      # the car follows the command with a lag
        return cmd.speed, v
    slow_pct, slow_v = settle(0.07)
    fast_pct, fast_v = settle(0.14)
    assert abs(slow_v - 6.0) < 0.5 and abs(fast_v - 6.0) < 0.5
    assert abs(fast_pct - slow_pct / 2) < 5


def test_stops_when_line_lost_without_recovery():
    ctrl = Controller(ControlParams(recovery_time=0.0))
    run(ctrl, view_with(straight()), 1.0)
    lost = SimpleNamespace(center=None, visible_length=0.0, confidence=0.0, moved=None)
    assert run(ctrl, lost, 0.2).speed > 0          # short gap: keep going
    assert run(ctrl, lost, 0.5).speed == 0         # after 0.5 s: stop (FR-7.2)


def test_recovery_turns_toward_where_the_line_went_then_stops():
    ctrl = Controller(ControlParams(recovery_time=1.0, recovery_speed=25.0))
    run(ctrl, view_with(left_turn(sweep=np.pi / 3)), 1.0)
    lost = SimpleNamespace(center=None, visible_length=0.0, confidence=0.0, moved=None)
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
    assert rows[0] == ["time", "frame", "wheel", "speed", "dt", "moved", "turned"]
    assert len(rows) == 11
    assert (rec.folder / "original.mp4").exists() and (rec.folder / "overlay.mp4").exists()


# ---- lane planner (D38) ----

from racer.control.planner import plan_path  # noqa: E402
from racer.control.controller import tightest_radius  # noqa: E402


def _band_offsets(center, path):
    """Distance of each path point (after the car) from the center line."""
    c = np.asarray(center)
    return np.array([np.min(np.hypot(*(c - q).T)) for q in path[1:]])


def test_planner_keeps_center_on_a_straight():
    path = plan_path(np.array(straight()), 0.9)
    assert np.all(np.abs(path[:, 0]) < 0.05)


def test_planner_widens_a_turn_and_stays_in_the_band():
    for sign in (1, -1):                        # the same rule in both directions (mirror)
        turn = np.array(left_turn(radius=2.0)) * [sign, 1]
        path = plan_path(turn, 0.9)
        assert tightest_radius(path, 8) > 1.25 * tightest_radius(turn, 8)
        assert np.all(_band_offsets(turn, path) < 0.9 + 0.05)


def test_planner_is_mirror_symmetric():
    turn = np.array(left_turn(radius=2.0))
    left = plan_path(turn, 0.9)
    right = plan_path(turn * [-1, 1], 0.9)
    assert np.allclose(left * [-1, 1], right, atol=0.02)


def test_unequal_steering_limits_scale_each_side():
    """Wheel % is the asked curvature over that side's tightest curvature."""
    p = ControlParams(max_steer_left_deg=15, max_steer_right_deg=30, use_planner=False)
    ctrl = Controller(p)
    assert ctrl._wheel_for(0.5 * ctrl.kmax["right"]) == pytest.approx(75)
    assert ctrl._wheel_for(-0.5 * ctrl.kmax["left"]) == pytest.approx(25)


def test_steering_limit_learns_a_weaker_side():
    """If the car turns right only 70% as tight as believed, the right limit comes down."""
    p = ControlParams(steer_learn=0.1, steer_delay=0.0, use_planner=False)
    ctrl, dt = Controller(p), 0.04
    believed = ctrl.kmax["right"]
    for _ in range(200):
        ctrl.wheel_history.append(100.0)
        view = SimpleNamespace(moved=0.2, turned=0.2 * 0.7 * believed)
        ctrl._learn_steering(view, dt)
    assert ctrl.kmax["right"] == pytest.approx(0.7 * believed, rel=0.05)
    assert ctrl.kmax["left"] == ctrl.kmax_nominal["left"]


# ---- methods of the control study (D40) ----

def _method(name, **kw):
    return Controller(ControlParams(steering=name, use_planner=False, latency=0.0, **kw))


def test_every_steering_method_steers_toward_the_line():
    for name in ("pursuit", "stanley", "feedback", "mpc"):
        right = run(_method(name), view_with(straight(x=1.0), moved=3 * 0.04), 0.5)
        left = run(_method(name), view_with(straight(x=-1.0), moved=3 * 0.04), 0.5)
        assert right.wheel > 55 and left.wheel < 45, name


def test_every_steering_method_follows_a_turn():
    # (not Stanley: it reads the line at the front axle, where the camera cannot see, and the
    # line extended back from where a turn starts heads the wrong way - why it did badly, D40)
    # in the middle of a left turn of radius 4 (MPC may rightly wait while a turn is still ahead)
    a = np.linspace(0.0, np.pi / 2, 80)
    arc = np.column_stack([-4.0 + 4.0 * np.cos(a), -1.125 + 4.0 * np.sin(a)])
    arc = arc[arc[:, 1] > 1.5]
    for name in ("pursuit", "feedback", "mpc"):
        cmd = run(_method(name), view_with(arc, moved=3 * 0.04), 0.5)
        assert cmd.wheel < 45, name


def test_speed_profile_slows_before_a_sharp_turn():
    p = dict(speed_mode="profile", max_speed=6.0)
    straight_v = run(_method("pursuit", **p), view_with(straight(), moved=3 * 0.04), 0.5).speed_target
    turn_v = run(_method("pursuit", **p), view_with(left_turn(radius=2.0), moved=3 * 0.04), 0.5).speed_target
    assert turn_v < straight_v


def test_stall_guard_raises_the_throttle_when_the_car_does_not_move():
    ctrl = Controller(ControlParams(latency=0.0))
    first = ctrl.step(view_with(straight(), moved=0.0), 0.04).speed
    for _ in range(50):                         # 2 s standing still while it should move
        cmd = ctrl.step(view_with(straight(), moved=0.0), 0.04)
    assert ctrl.floor > 0 and cmd.speed >= ctrl.floor


def test_fast_mode_runs_and_reports():
    from racer.config import load_config
    from racer.sim.fast import run_fast
    from racer.sim.track import random_track
    r = run_fast(load_config(), random_track(3), seed=3, duration=4.0)
    assert r["time"] >= 3.9 and "exits" in r and "lap_times" in r


def test_corner_setup_moves_to_the_outside_before_a_sharp_turn():
    """D46: before a sharp right turn the path moves left (outside), and the same mirrored."""
    from racer.control.methods import corner_setup
    pts = [[0, y] for y in np.arange(1.5, 5.5, 0.1)]
    a = np.linspace(0, np.pi / 2, 40)
    pts += [[3 - 3 * np.cos(t), 5.5 + 3 * np.sin(t)] for t in a]
    right = np.array(pts)
    path, turn = corner_setup(right, 0.8, 0.25, 0.25)
    assert turn == 1
    x_at_turn_start = path[np.argmin(np.abs(path[:, 1] - 5.4)), 0]
    assert x_at_turn_start < -0.6                       # well to the left of the line (x = 0)
    mirrored, turn_l = corner_setup(right * [-1, 1], 0.8, 0.25, 0.25)
    assert turn_l == -1 and np.allclose(mirrored * [-1, 1], path, atol=1e-6)
    straight = np.array([[0, y] for y in np.arange(1.5, 9, 0.1)])
    same, none = corner_setup(straight, 0.8, 0.25, 0.25)
    assert none == 0 and np.allclose(same, straight)


def test_edge_ahead_way():
    """An edge line straight ahead: the way to turn is the way it runs (D47)."""
    from racer.perception.outer_edge import edge_ahead
    s = np.linspace(-4, 4, 200)
    up_right = np.c_[s * 0.84, 3.0 + s * 0.55]          # crosses the car's way at 3 h, runs up-right
    dist, way = edge_ahead([up_right])
    assert way == 1 and 2.5 < dist < 3.5
    up_left = np.c_[-s * 0.84, 3.0 + s * 0.55]
    assert edge_ahead([up_left])[1] == -1
    across = np.c_[s, np.full_like(s, 3.0)]              # straight across: only the turn decides
    assert edge_ahead([across]) == (None, 0)
    assert edge_ahead([across], turn=-1)[1] == -1
    beside = np.c_[np.full_like(s, 1.5), 4.0 + s]       # a lane edge beside the car: not ahead
    assert edge_ahead([beside]) == (None, 0)


def test_motion_hint_follows_the_wheel():
    """Blind in a turn, the car's own model moves the remembered line (D48)."""
    from racer.control.controller import Controller
    c = Controller()
    assert c.motion_hint(0.05) is None                  # no speed measured yet
    c.meter.value = 4.0
    c.wheel = 100.0
    d, th = c.motion_hint(0.05)
    assert abs(d - 0.2) < 1e-9 and th > 0               # full right: turning right
    c.wheel = 0.0
    assert c.motion_hint(0.05)[1] < 0


def test_road_around_tells_a_dash_from_a_piece_of_the_border():
    """A dash has road all round it; a mark at the board's border does not (D51)."""
    import cv2
    from racer.perception.markings import find_blobs, road_around
    from racer.camera import BevSpec
    bev = BevSpec()
    w, h = int(2 * bev.x_half * bev.px_per_unit), int((bev.y_far - bev.y_near) * bev.px_per_unit)
    mask = np.zeros((h, w), np.uint8)
    valid = np.ones((h, w), bool)
    cv2.rectangle(mask, (w // 2 - 2, 20), (w // 2 + 2, 35), 1, -1)        # a dash in the middle of the road
    mask[:, :12] = 1                                                     # the floor beyond the board's border
    cv2.rectangle(mask, (14, 50), (18, 65), 1, -1)                       # a mark right next to it
    blobs, labels = find_blobs(mask, bev)
    by_x = sorted(blobs, key=lambda b: b.cx)
    dash = min(blobs, key=lambda b: abs(b.cx))
    mark = [b for b in by_x if b.area < 5 and b.cx < dash.cx][0]
    assert road_around(dash, labels, mask, valid) > 0.95
    assert road_around(mark, labels, mask, valid) < 0.9


def test_floor_guard_turns_away_and_stops():
    """D54: floor beyond the board ahead: crawl and turn away; close and straight ahead: stop."""
    from racer.control.controller import Controller
    from racer.perception.perception import RoadView
    c = Controller()
    c.meter.value = 3.0
    line = np.c_[np.zeros(10), np.linspace(1, 6, 10)]
    v = RoadView(center=line, confidence=1.0, source="dashes")
    v.floor = (0.3, 0.1, 0.8)                                 # some ahead, mostly on the right
    cmd = c.step(v, 0.05)
    assert cmd.limit == "floor" and cmd.wheel < 50            # turning left, away from it
    v.floor = (0.9, 0.9, 0.9)
    cmd = c.step(v, 0.05)
    assert cmd.limit == "floor stop" and cmd.speed == 0.0


def test_escape_backs_up_then_drives_away():
    """D56: stopped before the board's border: stop, back up with the wheels the other way, drive off."""
    from racer.control.controller import Controller, ControlParams
    from racer.perception.perception import RoadView
    c = Controller(ControlParams(reverse_escape=True))
    c.meter.value = 2.0
    v = RoadView(source="none")
    v.floor, v.turn = (0.9, 0.5, 0.9), 1                       # border ahead, in a right turn
    phases = []
    for _ in range(60):
        cmd = c.step(v, 0.05)
        phases.append(cmd.limit)
        if cmd.limit == "escape: back":
            assert cmd.wheel < 50 and cmd.speed < 0              # wheels left, backward: nose swings right
            v.floor = (0.1, 0.0, 0.3)                             # the border falls behind
    assert "escape: back" in phases and "escape: out" in phases
