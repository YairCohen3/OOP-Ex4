"""The corridor between the edge lines (D67): strokes found in the picture, walls kept, steering
that keeps the car's body off them."""
import cv2
import numpy as np

from helpers import make_camera
from racer.control import ControlParams, Controller
from racer.control.controller import point_at_distance
from racer.perception.corridor import Corridor, detect_lines


def _bev_image(cam, dashed_middle=True):
    """A pink board seen from above: solid edge lines at x = -1.7 and +1.7, a dashed middle line."""
    b = cam.bev
    W, H = b.size
    img = np.full((H, W, 3), (175, 125, 235), np.uint8)

    def line(x, dashed):
        ys = np.arange(b.y_near, b.y_far, 0.02)
        for y0 in ys:
            if dashed and (y0 % 1.56) > 1.25:
                continue
            c, r = b.to_px(x, y0)
            cv2.circle(img, (int(c), int(r)), 2, (20, 20, 20), -1)
    line(-1.7, False)
    line(1.7, False)
    if dashed_middle:
        line(0.0, True)
    return img, np.ones((H, W), np.uint8)


def test_detect_lines_finds_the_edges_not_the_dashes():
    cam = make_camera()
    img, valid = _bev_image(cam)
    curves = detect_lines(img, valid, cam.bev, max_y=9.0)
    xs = sorted(round(float(np.median(c[:, 0])), 1) for c in curves)
    assert len(curves) == 2 and xs[0] < -1.4 and xs[1] > 1.4


def test_corridor_walls_and_middle():
    left = np.column_stack([np.full(40, -1.7), np.linspace(1.0, 8.0, 40)])
    right = np.column_stack([np.full(40, 1.7), np.linspace(1.0, 8.0, 40)])
    cor = Corridor()
    l, r = cor.update([left, right])
    assert l is left and r is right
    assert abs(cor.width - 3.4) < 0.1
    mid = cor.center()
    assert np.all(np.abs(mid[:, 0]) < 0.1)
    # one wall lost for a frame: the one known is kept, moved with the car
    l, r = cor.update([right], motion=(0.1, 0.0))
    assert l is not None and abs(np.median(l[:, 0]) + 1.7) < 0.05


def _ctl(**over):
    p = dict(steering="corridor", latency=0.0, wheel_tau=0.0, wheel_rate=1000.0, goal_effort=2.0,
             fear_base=2.5, fear_time=1.2, fear_soft=0.7, fear_hard=0.25, corridor_change=2.0)
    p.update(over)
    return Controller(ControlParams.from_dict(p))


def test_corridor_steering_calm_in_the_middle_and_away_from_a_near_wall():
    c = _ctl()
    walls = [np.column_stack([np.full(60, x), np.linspace(-1, 8, 60)]) for x in (-1.7, 1.7)]
    mid = np.column_stack([np.zeros(60), np.linspace(0, 8, 60)])
    k, clear = c._corridor_steer(walls, mid, point_at_distance(mid, 3.7), 1.5, 0.04)
    assert abs(c._wheel_for(k) - 50) < 3 and clear > 1.0
    # the car near the right wall: it turns left, away from it
    near = [w - [1.1, 0] for w in walls]
    k, clear = c._corridor_steer(near, mid - [1.1, 0], point_at_distance(mid - [1.1, 0], 3.7), 1.5, 0.04)
    assert c._wheel_for(k) < 45


def test_line_behind_another_is_no_wall():
    """21 Dec. 2026 (loop, cycle 8): the next stretch's line, behind the outer line across the road ahead."""
    from racer.perception.corridor import Corridor
    near = np.column_stack([np.linspace(1.2, -5.0, 30), np.linspace(2.2, 3.3, 30)])
    far = np.column_stack([np.linspace(-0.3, -5.8, 30), np.linspace(5.5, 5.7, 30)])
    left = np.column_stack([np.full(20, -1.7), np.linspace(1.6, 2.2, 20)])
    assert Corridor._in_sight([near, far, left], [0, -1, 0]) == [True, False, True]
    # the nearer line is the road's left edge and lies on the car's right: the car is outside, the road beyond it
    nl = np.column_stack([np.linspace(0.5, 1.0, 20), np.linspace(1.5, 6.0, 20)])
    beyond = np.column_stack([np.linspace(3.9, 4.4, 20), np.linspace(1.5, 6.0, 20)])
    assert Corridor._in_sight([nl, beyond], [-1, 1]) == [True, True]


def test_road_middle_on_the_floor_flips_the_wall():
    """21 Dec. 2026 (loop, cycle 8): a lone 'right' edge with the road's middle on the floor beyond the board is the
    road's left edge."""
    from racer.perception.corridor import Corridor
    cam = make_camera()
    b = cam.bev
    W, H = b.size
    valid = np.ones((H, W), np.uint8)
    cols, _ = np.meshgrid(np.arange(W), np.arange(H))
    X, _ = b.to_floor(cols + 0.5, np.zeros_like(cols) + 0.5)
    c = Corridor()
    line = np.column_stack([np.full(30, 1.0), np.linspace(2.0, 6.0, 30)])
    c.update([line], (0.0, 0.0))
    assert c.right is not None and c.left is None
    mid = c.flip_off_board(c.center(), X < 0.2, valid, b, 0.4)                 # the floor on the left
    assert c.left is not None and c.right is None and np.median(mid[:, 0]) > 2.0
    c.reset(); c.update([line], (0.0, 0.0))
    mid = c.flip_off_board(c.center(), X < -5.0, valid, b, 0.4)                # all on the board: as it was
    assert c.right is not None and np.median(mid[:, 0]) < 0.0
