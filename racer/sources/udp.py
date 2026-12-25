"""The car's own UDP video stream (25 Dec. 2026): about 0.2 s behind, where RTSP was 0.95 s.

The car (WL Tech FPV CAR, 172.16.11.1) streams its camera over UDP too, the way its phone app gets it:
- we ask for it with a packet to the car's port 23459 (again every second, or it stops), naming our
  port 1234 in its last two bytes (d2 04 = 1234, little-endian); "a88a2100..." stops it;
- the car sends each frame (H.264 or H.265, 1280x720, about 25 a second) cut into pieces of up to
  1440 bytes, each after a 32-byte little-endian header: magic c6 6c a5 5a, frame size, frame number,
  ..., piece count, piece index, offset in the frame, piece size;
- the pieces put together are a plain Annex-B frame, decoded here with PyAV (FFmpeg).
Public descriptions of the protocol: github.com/lcgamboa/WL-Tech-FPV-CAR-6405 (camera_ffplay.py) and
github.com/ADarklyScanner/RC-Controller-wifi.app.rebuild.

Same use as RtspSource: read() -> (ok, frame, t), fps, size, index, is_new, frame_time, alive, close().
A reader thread decodes every frame (a frame needs the ones before it) and keeps only the newest.
"""
from __future__ import annotations

import socket
import struct
import threading
import time

START = bytes.fromhex("a88a200008000000010002000000d204")    # ...d204: video to our port 1234
STOP = bytes.fromhex("a88a210006000000010000000000")
MAGIC = 0x5AA56CC6
HEADER = struct.Struct("<IIIHHIHHII")                           # 32 bytes


def _codec_of(data: bytes) -> str | None:
    """'h264' or 'hevc' from the NAL units of a frame (None: cannot tell yet)."""
    i = data.find(b"\x00\x00\x01")
    while 0 <= i < len(data) - 3:
        b = data[i + 3]
        if (b & 0x1F) in (7, 8, 5) and not (b & 0x80):          # H.264: SPS, PPS, IDR
            if ((b >> 1) & 0x3F) not in (32, 33, 34):
                return "h264"
        if ((b >> 1) & 0x3F) in (32, 33, 34, 19, 20):           # H.265: VPS, SPS, PPS, IDR
            return "hevc"
        i = data.find(b"\x00\x00\x01", i + 3)
    return None


class UdpSource:
    def __init__(self, ip: str = "172.16.11.1", cmd_port: int = 23459, listen_port: int = 1234,
                 open_timeout: float = 5.0, codec: str = "auto"):
        import av                                                # pip install av
        self._av = av
        self.addr = (ip, int(cmd_port))
        self.codec = None if codec == "auto" else codec
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 512 * 1024)
        self.sock.bind(("0.0.0.0", int(listen_port)))
        self.sock.settimeout(0.5)
        self.fps = 25.0
        self.size = (1280, 720)
        self.index = -1
        self.t0 = time.monotonic()
        self.live = True
        self.is_new = False
        self.frame_time = None
        self.last_arrival = None
        self.lost = 0                     # frames that came incomplete (a piece lost on the WiFi)
        self.decoded = 0
        self._latest = None
        self._seq_read = -1
        self._lock = threading.Lock()
        self._running = True
        self._ctx = None
        self._send(STOP)
        self._send(START)
        self._hello_t = time.monotonic()
        self._thread = threading.Thread(target=self._reader, name="udp-video", daemon=True)
        self._thread.start()
        t_end = time.monotonic() + open_timeout
        while self._latest is None and time.monotonic() < t_end and self._running:
            time.sleep(0.01)
        if self._latest is None:
            self.close()
            raise ConnectionError(f"No UDP video from the car within {open_timeout:.0f} s "
                                  f"(asked {ip}:{cmd_port} for it on port {listen_port})")
        h, w = self._latest[1].shape[:2]
        self.size = (w, h)

    def _send(self, pkt: bytes):
        try:
            self.sock.sendto(pkt, self.addr)
        except OSError:
            pass

    def _decoder(self, data: bytes):
        if self._ctx is None:
            name = self.codec or _codec_of(data)
            if name is None:
                return None                                      # wait for a frame that says
            self.codec = name
            ctx = self._av.CodecContext.create(name, "r")
            ctx.thread_count = 1                                 # more threads hold frames back
            ctx.options = {"flags": "low_delay"}
            self._ctx = ctx
        return self._ctx

    def _reader(self):
        buf = bytearray(1 << 20)
        cur, got, size = None, 0, 0
        seq = 0
        while self._running:
            now = time.monotonic()
            if now - self._hello_t >= 1.0:                       # keep asking, or the car stops sending
                self._send(START)
                self._hello_t = now
            try:
                data = self.sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if len(data) < 32:
                continue
            magic, total, fid, _crc, _idx, _typ, _nfrag, _ifrag, off, n = HEADER.unpack_from(data)
            if magic != MAGIC or total > len(buf) or off + n > len(buf):
                continue
            if fid != cur:
                if cur is not None and got < size:
                    self.lost += 1
                cur, got, size = fid, 0, total
            buf[off:off + n] = data[32:32 + n]
            got += n
            if got < size:
                continue
            frame_bytes = bytes(buf[:size])
            got = size + 1                                       # done with this one
            ctx = self._decoder(frame_bytes)
            if ctx is None:
                continue
            try:
                for pkt in ctx.parse(frame_bytes):
                    for fr in ctx.decode(pkt):
                        img = fr.to_ndarray(format="bgr24")
                        arrival = time.monotonic()
                        with self._lock:
                            self._latest = (seq, img, arrival - self.t0, arrival)
                        seq += 1
                        self.decoded += 1
            except Exception:
                continue                                         # a broken frame: the next keyframe mends it

    def read(self):
        with self._lock:
            latest = self._latest
        if latest is None:
            return False, None, None
        seq, frame, t, arrival = latest
        self.is_new = seq != self._seq_read
        if self.is_new:
            self._seq_read = seq
            self.index += 1
            self.frame_time = t
            self.last_arrival = arrival
        return True, frame, t

    @property
    def alive(self) -> bool:
        return self._running

    def close(self):
        self._running = False
        if getattr(self, "_thread", None) is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._send(STOP)
        try:
            self.sock.close()
        except OSError:
            pass
