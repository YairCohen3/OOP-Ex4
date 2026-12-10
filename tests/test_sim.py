import numpy as np
import pytest

from helpers import make_camera
from racer.sim.simulator import CarParams, Effects, Simulator
from racer.sim.track import draw_board, random_track


def make_sim(seed=3, **car):
    """A simulator on random track `seed`, with the measured car (or `car` overrides)."""
    return Simulator(random_track(seed), make_camera(), CarParams(**car), Effects.none(), seed=seed)


@pytest.mark.parametrize("seed", range(6))
def test_tracks_are_valid(seed):
    tr = random_track(seed)
    assert tr.length > 10
    assert tr.style in ("light", "dark", "random")
    img = draw_board(tr)
    assert img.shape[0] > 100 and img.shape[1] > 100
    # dashes are longer than wide, gaps never thinner than the line (realistic, D19 ranges)
    assert tr.dash_len >= 2.5 * tr.line_width - 1e-9
    assert tr.gap_len >= 2.0 * tr.line_width - 1e-9


def test_same_seed_same_track():
    a, b = random_track(42), random_track(42)
    assert np.allclose(a.center, b.center) and a.style == b.style


def test_true_center_is_ahead_at_start():
    sim = make_sim()
    truth = sim.true_center()
    assert abs(truth[0, 0]) < 0.05 and abs(truth[0, 1]) < 0.1   # the car starts on the line
    assert truth[10, 1] > 0.3                                      # and the line goes forward


def test_driving_straight_leaves_the_track():
    sim = make_sim()
    sim.send(50, 60)
    for _ in range(25 * 20):
        sim.advance(0.04)
        if sim.exited:
            break
    assert sim.exited                   # tracks are loops: going straight must exit (D10)


def test_stopped_car_stays_on_track():
    sim = make_sim()
    sim.send(50, 0)
    for _ in range(50):
        sim.advance(0.04)
    assert not sim.exited and sim.v == 0


def test_following_the_line_counts_laps():
    """An ideal driver that steers along the true line completes laps without exits.
    (A car that can turn sharply: this checks lap counting, not whether the real car can follow the line.)"""
    sim = make_sim(max_speed=8.0, max_steer_left_deg=40.0, max_steer_right_deg=40.0)
    for _ in range(25 * 60):
        truth = sim.true_center()
        target = truth[min(40, len(truth) - 1)]                # 2 camera heights ahead
        tx, ty = target[0], target[1] + sim.car.camera_ahead   # from the rear axle
        steer = np.arctan2(2 * sim.car.wheelbase * np.sin(np.arctan2(tx, ty)), np.hypot(tx, ty))
        side = sim.car.max_steer_right_deg if steer >= 0 else sim.car.max_steer_left_deg
        wheel = 50 + 50 * np.clip(steer / np.radians(side), -1, 1)
        sim.send(wheel, 60)
        sim.advance(0.04)
        if sim.laps >= 1 or sim.exited:
            break
    assert not sim.exited
    assert sim.laps >= 1


def test_latency_delays_frames():
    sim = make_sim(latency=0.2)
    sim.send(50, 80)
    first = sim.read()[1]
    for _ in range(3):                  # 0.12 s later the delivered frame is still the first one
        sim.advance(0.04)
    assert np.array_equal(sim.read()[1], first)
    for _ in range(5):                  # after 0.2 s it has changed
        sim.advance(0.04)
    assert not np.array_equal(sim.read()[1], first)


def test_real_board1_track_loads_and_renders():
    from pathlib import Path
    from racer.sim.real_mat import load_track
    path = Path(__file__).resolve().parent.parent / "tracks" / "board1.yaml"
    tr = load_track(path)
    assert tr.image is not None and tr.length > 50
    sim = Simulator(tr, make_camera(), CarParams(), Effects.none())
    frame = sim.read()[1]
    assert frame.shape == (360, 640, 3)
    # the center line runs along the dashes: about dash / (dash + gap) of it is on dark paint
    px = (tr.center * 30).astype(int)
    dark = (tr.image[px[:, 1], px[:, 0]].mean(axis=1) < 110).mean()
    expected = tr.dash_len / (tr.dash_len + tr.gap_len)
    assert abs(dark - expected) < 0.2
