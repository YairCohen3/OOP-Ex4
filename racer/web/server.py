"""The local web app (web app).

    py run.py web                      # then open http://localhost:8000 on the laptop
    py run.py web --board pink         # the board chosen at the start (can be changed on the page)

The laptop's page drives: pick the board, the mode and the time, START SESSION (connects to the
car, nothing moves), GO / STOP, END. The phone's page (https://<laptop>:8443/phone - the address
is shown on the laptop's page) films the run from above: it starts recording on GO and stops at the
end of the run, then sends the video to the laptop, into the run's folder:
    (sent over the same Wi-Fi in 1 MB pieces with retries; kept on the phone until saved)
    runs/<time>_car_auto/  original.mp4  overlay.mp4  commands.csv  telemetry.jsonl
                           events.jsonl  topdown.webm  topdown.json (when its recording started)

Safety: the car stops when the laptop's page stops answering (1.5 s), on SPACE in the page or the
terminal, and on every stop of the driving program itself.
"""
from __future__ import annotations

import json
import socket
import ssl
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from .hub import Hub

STATIC = Path(__file__).resolve().parent / "static"


def lan_addresses() -> list:
    """The laptop's addresses another device on the same network can reach."""
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    for probe in ("8.8.8.8", "192.168.1.1", "172.16.11.1"):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect((probe, 80))
            ips.add(s.getsockname()[0])
            s.close()
        except OSError:
            pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def self_signed_cert(folder: Path, ips: list):
    """A certificate for https on this laptop (a phone's browser lets a page use the camera only
    over https). Made once with the `cryptography` package; None if it is not installed."""
    folder.mkdir(parents=True, exist_ok=True)
    cert, key = folder / "cert.pem", folder / "key.pem"
    if cert.exists() and key.exists():
        return cert, key
    try:
        import datetime
        import ipaddress

        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError:
        return None
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "amazing-race.local")])
    alt = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips + ["127.0.0.1"]]
    now = datetime.datetime.now(datetime.timezone.utc)
    c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
         .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
         .not_valid_after(now + datetime.timedelta(days=825))
         .add_extension(x509.SubjectAlternativeName(alt), critical=False).sign(k, hashes.SHA256()))
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                    serialization.NoEncryption()))
    cert.write_bytes(c.public_bytes(serialization.Encoding.PEM))
    return cert, key


class Session(threading.Thread):
    """One run of the car (run_car) in the background, driven by the hub's keys."""

    def __init__(self, cfg: dict, hub: Hub, mode: str, duration, dry_run: bool, video=None):
        super().__init__(daemon=True)
        self.cfg, self.hub, self.mode, self.duration = cfg, hub, mode, duration
        self.dry_run, self.video = dry_run, video
        self.result = None
        self.error = None

    def run(self):
        from ..pipeline import run_car
        source = None
        if self.video:
            from ..sources import VideoFileSource
            source = PacedVideo(VideoFileSource(self.video))
        try:
            self.result = run_car(self.cfg, self.mode, source=source, show=False, record=True,
                                  duration=self.duration, go=False, dry_run=self.dry_run or bool(self.video),
                                  ui=self.hub)
            self.hub.event("end", f"session over ({self.result.get('stopped')})")
        except Exception as e:      # noqa: BLE001 - shown on the page
            self.error = f"{type(e).__name__}: {e}"
            self.hub.event("error", self.error)
        finally:
            with self.hub.lock:
                self.hub.telemetry = {**self.hub.telemetry, "state": "idle"}
                self.hub.lock.notify_all()


class PacedVideo:
    """A recorded video played at its own speed (for trying the page without the car)."""

    def __init__(self, src):
        self.src, self.fps, self.size = src, src.fps, src.size
        self.index, self.live, self.t0 = -1, False, None

    def read(self):
        ok, frame, t = self.src.read()
        if not ok:
            return ok, frame, t
        if self.t0 is None:
            self.t0 = time.monotonic() - t
        wait = self.t0 + t - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.index = self.src.index
        return ok, frame, t

    def close(self):
        self.src.close()


def make_app(cfg: dict, board: str | None = None, dry_run: bool = False, video: str | None = None,
             https_port: int = 8443, http_port: int = 8000) -> tuple:
    from ..config import apply_board, list_boards

    app = Flask(__name__, static_folder=None)
    hub = Hub()
    state = {"session": None, "board": board or "pink"}
    ips = lan_addresses()

    @app.after_request
    def no_cache(resp):
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/phone")
    def phone():
        return send_from_directory(STATIC, "phone.html")

    @app.get("/static/<path:name>")
    def static_file(name):
        return send_from_directory(STATIC, name)

    @app.get("/stream.mjpg")
    def stream():
        def frames():
            last = -1
            while True:
                last, jpg = hub.wait_frame(last, timeout=1.0)
                if jpg is None:
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() \
                    + b"\r\n\r\n" + jpg + b"\r\n"
        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/events")
    def events():
        def gen():
            while True:
                snap = hub.snapshot()
                yield f"data: {json.dumps(snap, default=str)}\n\n"
                time.sleep(0.1)
        return Response(gen(), mimetype="text/event-stream")

    @app.get("/api/info")
    def info():
        pc = cfg.get("control", {})
        return jsonify({"boards": [b for b in list_boards()], "board": state["board"],
                        "ips": ips, "http_port": http_port, "https_port": https_port,
                        "dry_run": dry_run, "video": video,
                        "steer_left_deg": pc.get("max_steer_left_deg", 20.0),
                        "steer_right_deg": pc.get("max_steer_right_deg", 20.0),
                        "speed_cap": cfg.get("car", {}).get("speed_cap_pct", 100.0),
                        "server_time": time.time()})

    @app.post("/api/session")
    def start_session():
        s = state["session"]
        if s is not None and s.is_alive():
            return jsonify({"ok": False, "error": "a session is running - END it first"}), 409
        body = request.get_json(force=True, silent=True) or {}
        b = body.get("board") or state["board"]
        mode = body.get("mode", "auto")
        if mode not in ("auto", "manual", "calibrate"):
            return jsonify({"ok": False, "error": "unknown mode"}), 400
        dur = body.get("duration")
        dur = float(dur) if dur not in (None, "", 0, "0") else None
        try:
            run_cfg = apply_board(dict(cfg), b) if b and b != "none" else dict(cfg)
        except SystemExit as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        state["board"] = b
        hub.keys.clear()
        hub.run_folder = None
        hub.session = {"board": b, "mode": mode, "duration": dur, "started": time.time()}
        hub.beat()
        hub.event("session", f"board {b}, {mode}, {dur or 'no'} s limit")
        s = Session(run_cfg, hub, mode, dur, dry_run or bool(body.get("dry_run")), video)
        state["session"] = s
        s.start()
        return jsonify({"ok": True})

    @app.post("/api/key")
    def key():
        body = request.get_json(force=True, silent=True) or {}
        k = str(body.get("key", ""))
        if k:
            hub.push_key(k)
        return jsonify({"ok": True})

    @app.post("/api/heartbeat")
    def heartbeat():
        hub.beat()
        return jsonify({"ok": True, "server_time": time.time()})

    @app.post("/api/phone/state")
    def phone_state():
        body = request.get_json(force=True, silent=True) or {}
        hub.phone_seen = time.monotonic()
        # each phone page says its own state; the page shows the busiest one (two open pages
        # must not make the state flip back and forth)
        hub.phones[str(body.get("id", "?"))] = (str(body.get("state", "ready")), time.monotonic())
        alive = {k: v for k, v in hub.phones.items() if time.monotonic() - v[1] < 3.0}
        hub.phones = alive
        states = [v[0] for v in alive.values()]
        st = next((x for x in ("uploading", "recording", "saved", "ready", "no camera") if x in states), "ready")
        if st != hub.phone_state:
            hub.phone_state = st
            hub.event("phone", st + (f" ({len(alive)} phone pages open)" if len(alive) > 1 else ""))
        return jsonify({"ok": True, "server_time": time.time()})

    def _phone_folder(name):
        """The run folder a phone video goes into: the one the phone named when it started
        filming (a folder right under runs/, also after the program was restarted), else the
        latest run's, else a new phone_only folder."""
        root = Path(cfg.get("recordings_folder", "runs")).resolve()
        if name:
            cand = root / Path(str(name).replace("\\", "/")).name
            if cand.is_dir():
                return cand
        if hub.run_folder:
            return Path(hub.run_folder).resolve()
        return root / time.strftime("%Y%m%d_%H%M%S_phone_only")

    @app.post("/api/phone/chunk")
    def phone_chunk():
        """One piece of a phone video (about 1 MB). The pieces of one upload share an id and are
        written at their offset, so a piece sent twice after a failed answer does no harm."""
        uid = "".join(ch for ch in request.args.get("id", "") if ch.isalnum())[:32]
        offset = int(request.args.get("offset", 0))
        if not uid or offset < 0:
            return jsonify({"ok": False, "error": "bad piece"}), 400
        part = Path(cfg.get("recordings_folder", "runs")) / ".phone_parts" / f"{uid}.part"
        part.parent.mkdir(parents=True, exist_ok=True)
        with open(part, "r+b" if part.exists() else "wb") as f:
            f.seek(offset)
            f.write(request.get_data())
        if hub.phone_state != "uploading":
            hub.phone_state = "uploading"
            hub.event("phone", "sending the video")
        return jsonify({"ok": True, "size": part.stat().st_size})

    @app.post("/api/phone/done")
    def phone_done():
        """The last call of an upload: the pieces become topdown.mp4 / .webm in the run folder."""
        body = request.get_json(force=True, silent=True) or {}
        uid = "".join(ch for ch in str(body.get("id", "")) if ch.isalnum())[:32]
        part = Path(cfg.get("recordings_folder", "runs")) / ".phone_parts" / f"{uid}.part"
        meta = body.get("meta") or {}
        if not uid or not part.exists():
            return jsonify({"ok": False, "error": "no such upload"}), 400
        if part.stat().st_size != int(body.get("size", -1)):
            return jsonify({"ok": False, "error": f"got {part.stat().st_size} of {body.get('size')} bytes"}), 400
        folder = _phone_folder(meta.get("folder"))
        folder.mkdir(parents=True, exist_ok=True)
        ext = ".mp4" if "mp4" in str(meta.get("mime", "")) else ".webm"
        n, name = 1, f"topdown{ext}"
        while (folder / name).exists():
            n += 1
            name = f"topdown_{n}{ext}"
        part.replace(folder / name)
        (folder / (Path(name).stem + ".json")).write_text(json.dumps(meta, indent=1))
        hub.phone_state = "saved"
        hub.event("phone", f"video saved: {folder.name}/{name}")
        return jsonify({"ok": True, "file": f"{folder.name}/{name}"})

    @app.get("/api/runs")
    def runs():
        root = Path(cfg.get("recordings_folder", "runs"))
        out = []
        for d in sorted(root.glob("*_car_*"), reverse=True)[:15]:
            out.append({"name": d.name, "files": sorted(p.name for p in d.iterdir() if p.is_file())})
        return jsonify(out)

    return app, hub, ips


def serve(cfg: dict, board=None, port: int = 8000, https_port: int = 8443, dry_run: bool = False,
          video=None, open_browser: bool = True):
    import logging
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    app, hub, ips = make_app(cfg, board, dry_run, video, https_port, port)
    cert = self_signed_cert(Path(cfg.get("recordings_folder", "runs")) / ".web_cert", ips)
    if cert:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(str(cert[0]), str(cert[1]))
        threading.Thread(target=lambda: app.run(host="0.0.0.0", port=https_port, threaded=True,
                                                ssl_context=ctx, use_reloader=False),
                         daemon=True).start()
    print("\n  Amazing Race - web app")
    print(f"  On this laptop:   http://localhost:{port}")
    for ip in ips:
        print(f"  Phone (top view): https://{ip}:{https_port}/phone" if cert else
              f"  Phone (top view): http://{ip}:{port}/phone  (pip install cryptography for live recording)")
    print("  The phone must be on the same Wi-Fi as the laptop. Ctrl+C here ends everything.\n")
    if open_browser:
        try:
            import webbrowser
            threading.Timer(1.0, lambda: webbrowser.open(f"http://localhost:{port}")).start()
        except Exception:      # noqa: BLE001
            pass
    try:
        app.run(host="0.0.0.0", port=port, threaded=True, use_reloader=False)
    finally:
        hub.push_key("q")      # stop the car if a session is running
        time.sleep(0.3)
