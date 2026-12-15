"""Boards known by their own colors only (D70): the board's color and its marker say what is board;
everything else is "not board", whatever the floor."""
import cv2
import numpy as np

from helpers import make_camera
from racer.perception.corridor import COLOR_CLASSES, board_masks, board_pixels, off_board
from racer.sim.boards import LOOKS, make_color_track


def _lab_patch(L, a, b):
    return np.array([[[L, a, b]]], np.float32)


def test_each_board_color_is_its_own_and_floors_are_not():
    floors = {"wood": (135, 139, 152), "gray tiles": (142, 128, 137), "beige tiles": (125, 129, 131),
              "dark carpet": (60, 128, 128), "green carpet": (110, 112, 140)}
    for color, look in LOOKS.items():
        ref = (look["L"][0], look["a"][0], look["b"][0])
        assert board_pixels(_lab_patch(*ref), {"kind": "color", "color": color})[0, 0]
        for name, lab in floors.items():
            if color == "green" and name == "green carpet":
                continue                           # a floor in the board's own color: no way to tell
            assert not board_pixels(_lab_patch(*lab), {"kind": "color", "color": color}, ref)[0, 0], (color, name)


def test_learned_color_must_be_the_boards_kind():
    assert COLOR_CLASSES["pink"]["accept"](156, 160, 125)
    assert not COLOR_CLASSES["pink"]["accept"](134, 139, 153)      # wood is not pink
    assert COLOR_CLASSES["white"]["accept"](176, 128, 121)
    assert not COLOR_CLASSES["white"]["accept"](134, 139, 153)
    assert COLOR_CLASSES["green"]["accept"](150, 100, 148)


def test_off_board_is_found_whatever_the_floor():
    cam = make_camera()
    b = cam.bev
    W, H = b.size
    for floor in ((40, 80, 120), (200, 200, 200), (90, 90, 95)):       # wood, light, dark gray
        img = np.full((H, W, 3), floor, np.uint8)
        c, r = b.to_px(0.0, b.y_near + 4.0)
        img[int(r):, :] = (175, 125, 235)                                # a pink board near the car
        valid = np.ones((H, W), np.uint8)
        region, marker, border = board_masks(img, valid, b, {"kind": "color", "color": "pink"})
        is_floor = off_board(region, valid, b)
        assert is_floor[: int(r) - 5].mean() > 0.9 and is_floor[int(r) + 5:].mean() < 0.05
        assert len(border) > 0


def test_color_tracks_are_the_board_color_on_another_floor():
    for color in ("pink", "white", "green"):
        tr = make_color_track(color, "pink", 3)
        pad = int(round(tr.origin[0] * 30))
        h, w = tr.image.shape[:2]
        lab = cv2.cvtColor(tr.image, cv2.COLOR_BGR2LAB)
        inside = lab[h // 2 - 20:h // 2 + 20, pad + 40:pad + 80].reshape(-1, 3)
        outside = lab[5:pad - 5, 5:pad - 5].reshape(-1, 3)
        spec = {"kind": "color", "color": color}
        assert board_pixels(inside[None], spec).mean() > 0.6
        assert board_pixels(outside[None], spec).mean() < 0.05
        again = make_color_track(color, "pink", 3)                       # the same name, the same board
        assert np.array_equal(again.image, tr.image)
