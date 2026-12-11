"""Commands to the real car (SRS FR-4, decision D44): exactly as the course's starting point sends them.

The starting point (github.com/naomital/my-car-control, beginner_car_control.py):
- the car is at 172.16.11.1 on its own WiFi; video over RTSP, commands as UDP packets to port 23458;
- every command is a fixed 16-byte packet: ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99, where
  byte 9 is the steering (0x80 = straight; 0x40 and 0xC0 full lock, "A" = 0x40 = left),
  byte 10 the throttle (0x80 = stopped, above = forward; 0x8A is "gentle forward"), and
  byte 14 a checksum: the XOR of bytes 9, 10 and 11;
- the current command is sent again 20 times per second (a heartbeat: the car stops by itself
  when it stops hearing from us), and on exit "stop + straight" is sent 10 times over 0.5 s.

Here the same packets carry our Wheel % and Speed %: Wheel 0% / 50% / 100% -> steering byte
left lock / 0x80 / right lock, Speed 0-100% -> throttle byte 0x80 up to a set maximum. Which byte
is left, and the maximum throttle byte, are settings (config.yaml, car:), to be checked on the car.
"""
from __future__ import annotations

import socket
import threading
import time

BASE_PACKET = bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING_BYTE = 9
THROTTLE_BYTE = 10
CHECKSUM_BYTE = 14
CHECKSUM_INPUTS = (9, 10, 11)


def build_packet(steering: int, throttle: int) -> bytes:
    """The starting point's packet: steering and throttle bytes stamped in, then the checksum."""
    p = bytearray(BASE_PACKET)
    p[STEERING_BYTE] = max(0, min(255, int(steering)))
    p[THROTTLE_BYTE] = max(0, min(255, int(throttle)))
    c = 0
    for i in CHECKSUM_INPUTS:
        c ^= p[i]
    p[CHECKSUM_BYTE] = c
    return bytes(p)


def parse_packet(packet: bytes) -> tuple[int, int]:
    """(steering byte, throttle byte) of a packet, checking its checksum (for tests and logs)."""
    c = 0
    for i in CHECKSUM_INPUTS:
        c ^= packet[i]
    if len(packet) != 16 or packet[CHECKSUM_BYTE] != c:
        raise ValueError("not a valid drive packet")
    return packet[STEERING_BYTE], packet[THROTTLE_BYTE]


class CommandMap:
    """Wheel % / Speed % <-> the packet's bytes (settings: config.yaml, car:)."""

    def __init__(self, cfg: dict | None = None):
        c = cfg or {}
        self.center = int(c.get("steer_center", 0x80))       # straight (trim: change this)
        self.left = int(c.get("steer_left", 0x40))           # Wheel 0%
        self.right = int(c.get("steer_right", 0xC0))         # Wheel 100%
        self.stop = int(c.get("throttle_stop", 0x80))
        self.full = int(c.get("throttle_full", 0xFF))        # Speed 100% (0x8A = "gentle")
        self.back = int(c.get("throttle_reverse_full", 0x00))  # Speed -100%: backward (D56; check on car day)

    def to_bytes(self, wheel: float, speed: float) -> tuple[int, int]:
        w = max(0.0, min(100.0, float(wheel)))
        if w >= 50.0:
            steer = self.center + (self.right - self.center) * (w - 50.0) / 50.0
        else:
            steer = self.center + (self.left - self.center) * (50.0 - w) / 50.0
        s = max(-100.0, min(100.0, float(speed)))
        if s >= 0:
            throttle = self.stop + (self.full - self.stop) * s / 100.0
        else:                                               # backward (D56)
            throttle = self.stop + (self.back - self.stop) * (-s) / 100.0
        return int(round(steer)), int(round(throttle))


class CarLink:
    """Sends the latest Wheel/Speed to the car, 20 times per second, from its own thread.

        link = CarLink(cfg["car"]); link.start()
        link.send(wheel, speed)      # any time; the heartbeat keeps repeating it
        link.close()                 # stops the car (10 x "stop + straight") and the thread

    dry_run: build the packets but do not send them (for trying the loop without the car).
    """

    def __init__(self, cfg: dict | None = None, dry_run: bool = False):
        c = cfg or {}
        self.addr = (str(c.get("ip", "172.16.11.1")), int(c.get("control_port", 23458)))
        self.interval = 1.0 / float(c.get("send_hz", 20.0))
        self.map = CommandMap(c)
        self.dry_run = dry_run
        self.sock = None if dry_run else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._lock = threading.Lock()
        self._cmd = (50.0, 0.0)
        self._stop = threading.Event()
        self._thread = None
        self.sent = 0
        self.last_packet = build_packet(*self.map.to_bytes(50.0, 0.0))

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="car-heartbeat", daemon=True)
            self._thread.start()
        return self

    def send(self, wheel: float, speed: float):
        with self._lock:
            self._cmd = (float(wheel), float(speed))
        self._send_now()

    def stop_car(self):
        """Speed 0, Wheel 50% (keeps the heartbeat going)."""
        self.send(50.0, 0.0)

    def _send_now(self):
        with self._lock:
            wheel, speed = self._cmd
        packet = build_packet(*self.map.to_bytes(wheel, speed))
        self.last_packet = packet
        if self.sock is not None:
            try:
                self.sock.sendto(packet, self.addr)
            except OSError:
                pass                     # WiFi hiccup: the next heartbeat tries again
        self.sent += 1

    def _run(self):
        while not self._stop.wait(self.interval):
            self._send_now()

    def close(self):
        """Stop the car the starting point's way: 10 x "stop + straight", 0.05 s apart."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        with self._lock:
            self._cmd = (50.0, 0.0)
        for _ in range(10):
            self._send_now()
            time.sleep(0.05)
        if self.sock is not None:
            self.sock.close()
