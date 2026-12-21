"""Turns tighter than the car's own (D64): the line from the edge lines, the floor on the way
round, and the controller's early turn-in and turn hold."""
from types import SimpleNamespace

import numpy as np

from helpers import make_camera
from racer.control import ControlParams, Controller
from racer.perception.edge_extend import extend_with_edges
from racer.perception.markings import floor_on_arc


def _right_turn_edges(half=1.6, r_center=2.5, y_turn=4.0):
    """A road going straight ahead, then turning right: its center line and its two edge lines
    (as clouds of pixels a few points thick, like the perception's edge blobs)."""
    def line(offset):
        r = r_center - offset                          # offset > 0: right of the center line
        pts = [[offset, y] for y in np.arange(1.0, y_turn, 0.05)]
        for t in np.linspace(0, np.pi / 2, 80)[1:]:
            pts.append([r_center - r * np.cos(t), y_turn + r * np.sin(t)])
        end = pts[-1]
        pts += [[end[0] + d, end[1]] for d in np.arange(0.05, 3.0, 0.05)]
        p = np.array(pts)
        return np.vstack([p + [0, 0], p + [0.03, 0.03], p - [0.03, 0.03]])
    center = np.array([[0.0, y] for y in np.arange(1.0, 3.6, 0.1)])   # the dashes seen: straight
    return center, [line(-half), line(half)]


def test_edge_extension_sees_the_turn_past_the_last_dash():
    center, edges = _right_turn_edges()
    out, added = extend_with_edges(center, edges, road_width=3.2)
    assert added > 2.0
    assert out[-1, 0] > 1.0                  # the added part bends right, like the road
    assert abs(out[len(center) - 1, 0]) < 1e-6 and np.allclose(out[0], center[0])


def test_edge_extension_ignores_a_line_far_away():
    center, _ = _right_turn_edges()
    far = np.array([[6.0, y] for y in np.arange(1.0, 9.0, 0.05)])      # another part of the board
    out, added = extend_with_edges(center, [far], road_width=3.2)
    assert added == 0.0 and out is center


def test_floor_on_arc_follows_the_turn():
    cam = make_camera()
    b = cam.bev
    W, H = b.size
    cols, rows = np.meshgrid(np.arange(W), np.arange(H))
    X, Y = b.to_floor(cols, rows)
    floor = ((Y > 2.5) & (X < 0.8)).astype(np.uint8)    # the border straight ahead, the board goes on to the right
    valid = np.ones((H, W), np.uint8)
    straight = floor_on_arc(floor, valid, b, 0.0, length=2.5, half=0.65)
    right = floor_on_arc(floor, valid, b, 0.3, length=2.5, half=0.65)
    assert straight > 0.2 and right < straight / 2


def _view(center, source="dashes", visible=None, turn=0):
    return SimpleNamespace(center=np.asarray(center, float), confidence=1.0, source=source, road_width=3.2,
                           moved=None, turned=None, still=False, floor=None, turn=turn, edge_ahead=None,
                           edge_way=0, lane_switch=False,
                           visible_length=visible if visible is not None else 9.0)


def _corner(pre, r=2.0, post=4.0):
    pts = [[0.0, y] for y in np.arange(1.0, pre, 0.1)]
    pts += [[r * (1 - np.cos(t)), pre + r * np.sin(t)] for t in np.linspace(0, np.pi / 2, 30)[1:]]
    end = pts[-1]
    pts += [[end[0] + d, end[1]] for d in np.arange(0.1, post, 0.1)]
    return np.array(pts)


def test_pursuit_floor_turns_in_before_the_corner():
    base = dict(steering="mpc", mpc_n=21, latency=0.0, wheel_tau=0.0, wheel_rate=1000.0, speed_open_loop=True,
                throttle_table=[[8, 0], [17, 2.0], [24, 4.5]], max_speed=2.0, min_speed=1.5, lookahead_base=3.5)
    plain = Controller(ControlParams.from_dict(base))
    early = Controller(ControlParams.from_dict({**base, "pursuit_floor": True}))
    for c in (plain, early):
        c.speed = 17.0
    view = _view(_corner(2.0))
    w_plain = plain.step(view, 0.05).wheel
    w_early = early.step(view, 0.05).wheel
    assert w_early > w_plain + 5 and w_early > 55          # right, and harder


def test_turn_hold_keeps_a_hard_turn_when_the_line_goes_short():
    p = ControlParams.from_dict(dict(turn_hold=True, hold_from=30, latency=0.0, wheel_tau=0.0,
                                     wheel_rate=1000.0, steering="pursuit"))
    c = Controller(p)
    c.wheel, c.speed = 90.0, 15.0
    # a short piece of line straight ahead, starting far off: not to be trusted
    short = _view([[0.0, 3.0], [0.0, 4.0]], source="memory", visible=4.0, turn=1)
    cmd = c.step(short, 0.05)
    assert cmd.wheel >= 89 and cmd.limit == "turn hold"
    # a well seen line that asks for less ends the hold
    good = _view(np.array([[0.0, y] for y in np.arange(1.0, 9.0, 0.2)]))
    for _ in range(5):
        cmd = c.step(good, 0.05)
    assert cmd.limit != "turn hold" and cmd.wheel < 80


def test_turn_hold_does_not_hold_a_swing_against_the_road():
    """D65: a swing right before a left turn (or a correction on a straight) is not held."""
    p = ControlParams.from_dict(dict(turn_hold=True, hold_from=30, latency=0.0, wheel_tau=0.0,
                                     wheel_rate=1000.0, steering="pursuit"))
    c = Controller(p)
    c.wheel, c.speed = 90.0, 15.0
    for turn in (0, -1):
        c.hold_dir = 0
        cmd = c.step(_view([[0.0, 3.0], [0.0, 4.0]], source="memory", visible=4.0, turn=turn), 0.05)
        assert cmd.limit != "turn hold"


def test_motion_hint_follows_the_commands_of_the_picture():
    """21 Dec. 2026 (loop, cycle 8): hint_delay - the motion between two pictures under the commands acting then."""
    from racer.control import Controller, ControlParams
    table = [[10.0, 0.0], [13.5, 1.21], [16.5, 5.8]]
    c = Controller(ControlParams(speed_open_loop=True, throttle_table=table, hint_delay=0.3))
    for _ in range(40):                        # a long time straight at 16.5%
        c.cmd_log.append((0.1, 50.0, 16.5)); c.motion_hint(0.1)
    d, th = c.motion_hint(0.1)
    assert abs(d - 0.58) < 0.03 and abs(th) < 1e-6
    c.cmd_log.append((0.1, 100.0, 0.0))        # throttle off, full lock: not seen in the pictures yet
    d, th = c.motion_hint(0.1)
    assert d > 0.5 and abs(th) < 1e-6
    for _ in range(40):                        # full lock at 13.5%: slower than straight (the wheels scrub)
        c.cmd_log.append((0.1, 100.0, 13.5)); c.motion_hint(0.1)
    d, th = c.motion_hint(0.1)
    assert 0.07 < d < 0.09 and th > 0
