import numpy as np
import pytest

from helpers import arc_road, draw_road, straight_road, make_camera
from racer.perception import Perception
from racer.sim.render import FpvRenderer

START = (20.0, 37.0, -np.pi / 2)  # on the road, facing up the board


def see(points, road_width=3.0, frames=3, **style):
    cam = make_camera()
    board, ppu = draw_road(points, road_width, **style)
    frame = FpvRenderer(cam).render(board, ppu, START)
    perception = Perception(cam)
    view = None
    for _ in range(frames):
        view = perception.process(frame)
    return view


@pytest.mark.parametrize("light_road", [True, False])
def test_straight_road_both_color_styles(light_road):
    view = see(straight_road(), light_road=light_road)
    assert view.source == "dashes"
    assert len(view.dashes) >= 5
    assert np.abs(view.center[:, 0]).max() < 0.2      # straight ahead, centered
    assert view.visible_length > 8


@pytest.mark.parametrize("scale", [0.6, 1.0, 1.6])
def test_any_track_scale(scale):
    """Road width and dash length change together; perception must not care (D19)."""
    view = see(straight_road(), road_width=3.0 * scale, dash=0.45 * scale, gap=0.45 * scale,
               line=max(0.08, 0.12 * scale))
    assert view.source == "dashes"
    assert np.abs(view.center[:, 0]).max() < 0.3


@pytest.mark.parametrize("turn", [+1, -1])
def test_turn_direction(turn):
    view = see(arc_road(turn=turn), light_road=(turn > 0))
    assert view.source == "dashes"
    assert np.sign(view.center[-1, 0]) == turn          # the line bends the right way
    assert abs(view.center[-1, 0]) > 2


def test_lookalike_markings_ignored():
    view = see(straight_road(), light_road=False, chevrons=True)
    assert view.source == "dashes"
    assert np.abs(view.center[:, 0]).max() < 0.3


def test_nothing_to_see():
    cam = make_camera()
    blank = np.full((cam.height, cam.width, 3), 200, np.uint8)
    view = Perception(cam).process(blank)
    assert view.source == "none"
    assert view.center is None
