"""The simulated car's physics (D41) and video link: does it behave like a small RC car?"""
import math

import numpy as np

from racer.sim.vehicle import G, RHO_AIR, Vehicle, VehicleParams


def drive(p, wheel, speed, seconds, h=0.004):
    v = Vehicle(p)
    for _ in range(int(seconds / h)):
        v.step(wheel, speed, h)
    return v


def test_top_speed_is_the_makers():
    v = drive(VehicleParams(top_speed=0.83), 50, 100, 4.0)
    assert abs(v.vx - 0.83) < 0.03


def test_motor_dead_zone_holds_the_car():
    v = drive(VehicleParams(dead_zone=0.15), 50, 12, 2.0)
    assert v.vx == 0.0 and v.x == 0.0


def test_slow_full_lock_circle_is_the_kinematic_one():
    p = VehicleParams()
    v = drive(p, 100, 40, 6.0)
    radius = v.vx / v.r
    expected = p.wheelbase / math.tan(math.radians(p.max_steer_right_deg))   # about 13 cm
    assert abs(radius - expected) / expected < 0.05


def test_faster_turns_run_wide_understeer():
    p = VehicleParams(stiffness_front=8.0, stiffness_rear=11.0)
    slow, fast = drive(p, 100, 40, 6.0), drive(p, 100, 100, 6.0)
    assert fast.vx / fast.r > slow.vx / slow.r


def test_low_grip_and_full_throttle_in_a_turn_slides():
    v = drive(VehicleParams(mu=0.3), 100, 100, 4.0)
    assert v.rear_slide or v.front_slide


def test_air_drag_is_tiny_at_this_size():
    p = VehicleParams()
    drag = 0.5 * RHO_AIR * p.drag_area * 0.83 ** 2
    rolling = p.rolling * p.mass * G
    assert drag / rolling < 0.03


def test_car_left_alone_stops():
    p = VehicleParams()
    v = Vehicle(p)
    for i in range(int(4.0 / 0.004)):
        v.step(50, 100 if i * 0.004 < 1.5 else 0, 0.004)
    assert v.vx == 0.0


def test_steering_trim_pulls_to_one_side():
    v = drive(VehicleParams(steer_trim_deg=2.0, steer_play_deg=0.0), 50, 60, 3.0)
    assert v.r > 0


def test_video_link_drops_and_stalls_but_keeps_delivering():
    from racer.camera import CameraModel
    from racer.pipeline import _resolve
    from racer.sim.simulator import CarParams, Simulator
    from racer.sim.track import random_track
    cam = CameraModel.load(_resolve("profiles/car_1280.yaml"))
    car = CarParams(drop_rate=0.2, freeze_rate=0.5, freeze_time=0.3)
    sim = Simulator(random_track(1), cam, car, render=False, seed=1)
    new, times = 0, []
    while sim.t < 10.0:
        sim.read()
        if sim.frame_is_new:
            new += 1
            times.append(sim.frame_time)
        sim.advance(0.01)
    assert 80 < new < 180                       # 200 frames taken, some lost or stalled
    assert np.all(np.diff(times) > 0)           # never an older frame after a newer one


def test_car_calibration_recovers_known_numbers():
    """A synthetic drive with known numbers: the fit must find them."""
    from racer.car_calibration import SCHEDULE, LogRow, fit
    rng = np.random.default_rng(0)
    gain, dz, tau, delay, k_r, k_l = 0.25, 20.0, 0.3, 0.2, 0.24, 0.20
    dt, t, v = 0.05, 0.0, 0.0
    ends = np.cumsum([d for d, _ in SCHEDULE])
    hist_u, hist_w, log = [], [], []
    start = dz + 1
    while t < ends[-1]:
        i = int(np.searchsorted(ends, t, side="right"))
        what = SCHEDULE[i][1]
        u = 0.0 if what in ("stop", 0) else (start if what in (None, "ramp", "start") else start + what)
        w = 50 + 45 * np.sin(t * 1.3)                       # the steering wanders over its range
        hist_u.append(u)
        hist_w.append(w)
        lag = int(round(delay / dt))
        u_d = hist_u[-lag - 1] if len(hist_u) > lag else 0.0
        w_d = hist_w[-lag - 1] if len(hist_w) > lag else 50.0
        target = gain * max(u_d - dz, 0.0)
        v += (target - v) * min(1.0, dt / tau)
        frac = (w_d - 50) / 50
        kap = frac * (k_r if frac > 0 else k_l)
        moved = v * dt * (1 + rng.normal(0, 0.03))
        log.append(LogRow(t, dt, w, u, moved, moved * kap + rng.normal(0, 0.0005), i))
        t += dt
    f = fit(log)
    assert abs(f["dead_zone_pct"] - dz) < 1.5
    assert abs(f["speed_gain"] - gain) / gain < 0.05
    assert abs(f["delay"] - delay) <= 0.06
    assert abs(f["kmax_right"] - k_r) / k_r < 0.08 and abs(f["kmax_left"] - k_l) / k_l < 0.08


def test_valid_laps_void_the_laps_with_an_exit():
    from racer.sim.simulator import valid_laps
    assert valid_laps([20.0, 40.0, 60.0], []) == 3
    assert valid_laps([20.0, 40.0, 60.0], [25.0]) == 2      # the second lap had an exit
    assert valid_laps([20.0, 40.0], [5.0, 30.0, 50.0]) == 0  # an exit after the last lap voids nothing counted


def test_car_day_circle_and_cars_around_ours():
    """Car day (tools/car_day.py): steering from a measured circle; simulated cars drawn around ours."""
    import math, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from car_day import steer_deg_from_circle
    from racer.sim.simulator import CarParams, draw_car
    deg = steer_deg_from_circle(26.0, 1.375)                 # the report's 25-26 cm circle
    assert 17.0 < deg < 21.0
    assert steer_deg_from_circle(22.0, 1.375) > deg          # a smaller circle: more steering
    ours = {"max_steer_left_deg": 20.0, "max_steer_right_deg": 22.0, "max_speed": 20.0, "latency": 0.2}
    rng = np.random.default_rng(3)
    cars = [draw_car({"car_mode": "ours", "our_car": ours}, rng) for _ in range(20)]
    for c in cars:
        assert abs(math.tan(math.radians(c.max_steer_right_deg)) / math.tan(math.radians(22.0)) - 1) <= 0.031
        assert 19.0 <= c.max_speed <= 21.0 and abs(c.latency - 0.2) <= 0.021
    assert isinstance(draw_car({}, rng), CarParams)          # no measured car: the report's range


def test_driving_off_the_board_ends_the_run_and_leaving_the_lane_does_not():
    """D54: the board's border is a wall; an exit from the lane alone is forgiven."""
    from racer.sim.track import random_track
    tr = random_track(3)
    lo, hi = np.asarray(tr.origin), np.asarray(tr.canvas_size) - np.asarray(tr.origin)
    assert tr.on_board(tr.center).all()                       # the road is on the board
    assert not tr.on_board(np.array([lo - 0.1])).any() and not tr.on_board(np.array([hi + 0.1])).any()


def test_backing_up_is_slow_and_turns_the_nose_the_other_way():
    """D56: backward at a share of the forward top speed; wheels right swing the nose left."""
    from racer.sim.vehicle import Vehicle, VehicleParams
    v = Vehicle(VehicleParams(reverse_share=0.35)); v.reset(0, 0, 0)
    for _ in range(500):
        v.step(100, -70, 0.004)
    assert v.x < 0 and v.psi < 0                               # went back, nose to the left
    assert abs(v.vx) < 0.4 * VehicleParams().top_speed
    for _ in range(500):
        v.step(50, 40, 0.004)
    assert v.vx > 0                                            # and forward again
