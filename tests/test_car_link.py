"""The real car's connection (D44): packets exactly as the course's starting point builds them."""
import socket

import cv2
import numpy as np
import pytest

from racer.car import CarLink, CommandMap, build_packet, parse_packet

# made by the starting point's own build_packet (naomital/my-car-control, beginner_car_control.py)
REFERENCE = {
    (0x80, 0x80): "ca47d500000000006680808000008099",
    (0x40, 0x8A): "ca47d5000000000066408a8000004a99",
    (0xC0, 0xFF): "ca47d5000000000066c0ff800000bf99",
    (0x64, 0x9F): "ca47d5000000000066649f8000007b99",
}


def test_packets_are_the_starting_points():
    for (steer, throttle), hexstr in REFERENCE.items():
        assert build_packet(steer, throttle).hex() == hexstr
        assert parse_packet(bytes.fromhex(hexstr)) == (steer, throttle)


def test_bad_checksum_is_rejected():
    p = bytearray(build_packet(0x80, 0x90))
    p[10] ^= 1
    with pytest.raises(ValueError):
        parse_packet(bytes(p))


def test_wheel_and_speed_map_to_the_bytes():
    m = CommandMap()
    assert m.to_bytes(50, 0) == (0x80, 0x80)
    assert m.to_bytes(0, 100) == (0x40, 0xFF)         # Wheel 0% = left lock ("A" in the starting point)
    assert m.to_bytes(100, 50) == (0xC0, 0xC0)
    flipped = CommandMap({"steer_left": 0xC0, "steer_right": 0x40, "steer_center": 0x84})
    assert flipped.to_bytes(0, 0)[0] == 0xC0 and flipped.to_bytes(50, 0)[0] == 0x84


def test_link_sends_a_heartbeat_and_stops_the_car_on_close():
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    link = CarLink({"ip": "127.0.0.1", "control_port": rx.getsockname()[1], "send_hz": 50}).start()
    link.send(75, 40)
    got = [parse_packet(rx.recv(64)) for _ in range(5)]          # repeated without new commands
    assert all(g == CommandMap().to_bytes(75, 40) for g in got)
    link.close()
    last = None
    try:
        while True:
            last = parse_packet(rx.recv(64))
    except socket.timeout:
        pass
    rx.close()
    assert last == (0x80, 0x80)                                  # stopped and straight


def _sim_video(path, frames=40):
    from racer.camera import CameraModel
    from racer.pipeline import _resolve
    from racer.sim.simulator import CarParams, Effects, Simulator
    from racer.sim.track import random_track
    cam = CameraModel.load(_resolve("profiles/car_1280.yaml"))
    sim = Simulator(random_track(2), cam, CarParams(), Effects.none(), seed=2)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (cam.width, cam.height))
    n = 0
    while n < frames:
        sim.read()
        if sim.frame_is_new:
            _, frame, _ = sim.read()
            out.write(frame)
            n += 1
        sim.send(50, 30)
        sim.advance(0.01)
    out.release()


def test_real_car_loop_runs_on_a_recorded_video_without_the_car(tmp_path):
    from racer.config import load_config
    from racer.pipeline import run_car
    from racer.sources import VideoFileSource
    video = tmp_path / "car.mp4"
    _sim_video(video)
    cfg = load_config()
    link = CarLink(cfg["car"], dry_run=True)
    r = run_car(cfg, "auto", source=VideoFileSource(str(video)), link=link, show=False, record=False, go=True)
    assert r["frames"] >= 35 and r["no_line_pct"] < 50
    assert link.sent >= r["frames"] + 10                         # every frame + the 10 stop packets
    assert parse_packet(link.last_packet) == (int(cfg["car"].get("steer_center", 0x80)), 0x80)   # left stopped, straight


def test_backward_speed_maps_below_the_stop_byte():
    """D56: Speed below 0 drives backward: from throttle_stop toward throttle_reverse_full."""
    from racer.car.link import CommandMap
    m = CommandMap({"throttle_stop": 0x80, "throttle_full": 0xFF, "throttle_reverse_full": 0x00})
    assert m.to_bytes(50, 0)[1] == 0x80 and m.to_bytes(50, -100)[1] == 0x00
    assert 0x00 < m.to_bytes(50, -50)[1] < 0x80
