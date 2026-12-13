"""Which of our cars is best? A guided test of each car (about 10 minutes), then a comparison.

    py tools/car_compare.py test car1        the laptop on car1's WiFi first
    py tools/car_compare.py test car2
    py tools/car_compare.py test car3
    py tools/car_compare.py compare          the table, and which car to take

Needs: the car, a tape measure, a floor of square tiles (the lines between tiles are the rulers), a pen
(or any small object) to mark a point. Every step says where to put the car and what to measure.
  1. Video: 10 s of the car's stream, measured by the laptop. Nothing to do.
  2. A slow speed: the car drives 1 s; you say whether it moved.
  3. Four circles at full lock: left and right, each with the starting point's lock byte (0x40 / 0xC0)
     and with the most the byte allows (0x00 / 0xFF). You measure each circle's width on a tile line.
     A smaller circle with 0x00 / 0xFF means the car really turns tighter with it.
  4. Backing up: 2 s at Speed -70%; you measure how far it went.
The answers go to runs/cars/<name>.json (a few camera frames in runs/cars/<name>/). Ctrl+C stops the
car at any time. Running a car's test again and typing s at a step keeps that step's earlier answer.

`compare` ranks the cars by what decides the boards (D49, D52): how much of its full lock the sharpest
turn of each board needs, driving each board the better way; then the video and backing up.
Nothing here changes config.yaml.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from racer.config import load_config  # noqa: E402

OUT = ROOT / "runs" / "cars"
LEFT_STEPS = [0x40, 0x30, 0x20, 0x10, 0x00]
RIGHT_STEPS = [0xC0, 0xD0, 0xE0, 0xF0, 0xFF]


def ask(prompt: str, default: str = "") -> str:
    a = input(f"{prompt} ").strip().lower()
    return a or default


def ask_number(prompt: str) -> float | None:
    while True:
        a = input(f"{prompt} (a number, or Enter to skip): ").strip().replace(",", ".")
        if not a:
            return None
        try:
            return float(a)
        except ValueError:
            print("  a number please")


class Raw:
    """The car's link with raw bytes: steering byte and Speed %, repeated 20 times a second."""

    def __init__(self, cfg: dict, dry_run: bool = False):
        from racer.car.link import CarLink
        self.link = CarLink(cfg, dry_run=dry_run).start()

    def drive(self, steer_byte: int, speed: float, seconds: float):
        m = self.link.map
        m.left = steer_byte if steer_byte < m.center else m.left
        m.right = steer_byte if steer_byte > m.center else m.right
        wheel = 0.0 if steer_byte < m.center else 100.0 if steer_byte > m.center else 50.0
        self.link.send(wheel, speed)
        time.sleep(seconds)
        self.link.send(wheel if speed == 0 else 50.0, 0.0)

    def hold(self, steer_byte: int):
        """Turn the wheels and keep them there (no throttle)."""
        m = self.link.map
        if steer_byte < m.center:
            m.left = steer_byte
            self.link.send(0.0, 0.0)
        elif steer_byte > m.center:
            m.right = steer_byte
            self.link.send(100.0, 0.0)
        else:
            self.link.send(50.0, 0.0)

    def close(self):
        self.link.close()


def video_test(cfg: dict, folder: Path, seconds: float = 10.0) -> dict:
    import cv2
    import numpy as np
    from racer.sources import RtspSource
    print(f"  opening {cfg['video_url']} ...")
    src = RtspSource(cfg["video_url"])
    folder.mkdir(parents=True, exist_ok=True)
    t0, last, gaps, n, saved = time.monotonic(), None, [], 0, 0
    while time.monotonic() - t0 < seconds:
        ok, frame, t = src.read()
        if ok and src.is_new:
            now = time.monotonic()
            if last is not None:
                gaps.append(now - last)
            last, n = now, n + 1
            if n % 40 == 1 and saved < 5:
                cv2.imwrite(str(folder / f"frame_{saved}.jpg"), frame)
                saved += 1
        time.sleep(0.002)
    size, lost = src.size, src.lost
    src.close()
    g = np.array(gaps) if gaps else np.array([0.0])
    out = {"fps": round(n / seconds, 1), "lost": int(lost), "max_gap_ms": round(float(g.max()) * 1000),
           "gaps_over_150ms": int((g > 0.15).sum()), "size": list(size)}
    print(f"  {out['fps']} frames/s, {out['lost']} lost, longest gap {out['max_gap_ms']} ms, "
          f"{out['gaps_over_150ms']} gaps over 150 ms, {size[0]}x{size[1]}")
    return out


CIRCLE_HELP = """
      Put the car like this, on a point where two tile lines cross (+):

                 line A
                   |
                   ^             the car faces up, along line A
         ---------[+]---------   line B
                   |             the MIDDLE of the car (between its axles) right on the +
                   |

      It drives in circles for 6 s. Each time round it crosses line B again, on the {side} side of the +,
      about 20-35 cm away. Put the pen on line B exactly under the MIDDLE of the car where it crosses
      (you can correct the pen on the next time round). Then measure from the + to the pen: that is
      the circle's width.
"""


def moving_speed(raw: Raw) -> float:
    speed = 20.0
    print("  Put the car on the floor with about 1 m free in front of it.")
    while True:
        ask(f"  Enter: it drives 1 s straight at Speed {speed:.0f}%.")
        raw.drive(0x80, speed, 1.0)
        a = ask("  Did it move at least 10 cm? [y/n]", "y")
        if a.startswith("y"):
            return speed
        speed = min(60.0, speed + 5.0)
        print(f"  Trying faster: {speed:.0f}%. Put it back.")


def circle(raw: Raw, side: str, byte: int, speed: float) -> float | None:
    print(f"\n  Circle to the {side.upper()}, steering byte 0x{byte:02X}.")
    print(CIRCLE_HELP.format(side=side))
    if ask("  Enter: go (s = skip this circle).") == "s":
        return None
    raw.drive(byte, speed, 6.0)
    d = ask_number("  Width of the circle: from the + to the pen, cm?")
    if d is not None and not 10 <= d <= 80:
        print("  That is far from the usual 20-35 cm: check it, and type it again (or Enter to keep it).")
        d2 = ask_number("  Width, cm?")
        d = d2 if d2 is not None else d
    return d


def reverse_test(raw: Raw) -> dict:
    print("""
  Put the car on a tile line, facing along it, with about 50 cm free BEHIND it.
  Note where the car's back end is (put the pen there).""")
    if ask("  Enter: it backs up for 2 s at Speed -70% (s = skip).") == "s":
        return {}
    raw.drive(0x80, -70.0, 2.0)
    d = ask_number("  From the pen to the car's back end now, cm (0 if it did not move)?")
    return {} if d is None else {"reverse_cm_2s": d, "reverse_cm_s": round(d / 2.0, 1)}


def test(args):
    cfg = load_config()["car"]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{args.name}.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"name": args.name}
    print(f"Testing {args.name}. The laptop must be on this car's WiFi. Ctrl+C stops the car.\n")
    raw = None
    try:
        print("STEP 1 of 4: video (10 s, nothing to do)")
        if ask("  Enter: start (s = skip).") != "s":
            res["video"] = video_test(cfg, OUT / args.name)
        raw = Raw(cfg, dry_run=args.dry_run)
        print("\nSTEP 2 of 4: a slow speed")
        speed = moving_speed(raw)
        res["moving_speed_pct"] = speed
        print("\nSTEP 3 of 4: four circles at full lock (about 60 x 60 cm free around the +)")
        ci = res.get("circles", {})
        for side, bytes_ in (("left", (0x40, 0x00)), ("right", (0xC0, 0xFF))):
            for b in bytes_:
                d = circle(raw, side, b, speed)
                if d is not None:
                    ci[f"{side}_0x{b:02X}_cm"] = d
        res["circles"] = ci
        print("\nSTEP 4 of 4: backing up")
        res["reverse"] = {**res.get("reverse", {}), **reverse_test(raw)}
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        if raw is not None:
            raw.close()
        res["tested"] = time.strftime("%Y-%m-%d %H:%M")
        f.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"\nSaved {f.relative_to(ROOT)}. Next car: its WiFi, then  py tools/car_compare.py test <name>")


DEG_PER_BYTE = 0.25    # car1's circles (0x40: 47 cm, 0xC0: 23 cm) fit about 0.25 degrees per step of the byte


def straight(args):
    """Find the steering byte that drives straight (D58): drive 2 s, measure the drift, correct, again."""
    cfg = load_config()["car"]
    b = int(args.start, 16) if args.start else int(cfg.get("steer_center", 0x80))
    speed = float(args.speed)
    raw = Raw(cfg, dry_run=args.dry_run)
    wheelbase_cm = 4.4
    print("""Put the car on a tile line, facing exactly along it, with about 1 m free ahead.
After each run, measure how far the MIDDLE of the car's front ended from the line, to the side:
right of the line = +, left = - (in cm), and how far it went along the line.""")
    found = None
    try:
        for _ in range(6):
            if ask(f"\nEnter: drive 2 s with the steering byte at 0x{b:02X} (q = done).") == "q":
                break
            raw.drive(b, speed, 2.0)
            dist = ask_number("  How far along the line, cm?")
            drift = ask_number("  How far to the side, cm (right +, left -)?")
            if not dist or drift is None:
                continue
            if abs(drift) <= 2.0:
                found = b
                print(f"  Straight enough at 0x{b:02X}.")
                break
            # a constant turn: drift = dist^2 * curvature / 2; steering angle = atan(wheelbase * curvature)
            angle = math.degrees(math.atan(wheelbase_cm * 2.0 * drift / dist ** 2))
            b = int(round(b - angle / DEG_PER_BYTE))
            b = max(0x40, min(0xC0, b))
            print(f"  It turned about {angle:+.1f} degrees: next try 0x{b:02X}. Put it back on the line.")
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        raw.close()
    if found is not None:
        print(f"\nSet in config.yaml:  car: steer_center: 0x{found:02X}")


def speeds(args):
    """Speed % -> real speed (D61): drive 3 s straight at several Speed %, measure each distance."""
    cfg = load_config()
    car = cfg["car"]
    tau = float(cfg.get("sim", {}).get("our_car", {}).get("speed_tau", 0.8))
    raw = Raw(car, dry_run=args.dry_run)
    center = int(car.get("steer_center", 0x80))
    table = []
    print(f"""Put the car on a tile line, facing along it, about 1.5 m free ahead. Mark where its FRONT is
(the pen). After each run measure from the pen to the car's front, in cm, then put it back.
It drives 3 s each time (steering byte 0x{center:02X}).""")
    try:
        for pct in [float(x) for x in args.levels.split(",")]:
            if ask(f"\nEnter: Speed {pct:.0f}% for 3 s (s = skip, q = done).") in ("s", "q"):
                continue
            raw.drive(center, pct, 3.0)
            cm = ask_number("  How far did it go, cm?")
            if cm is None:
                continue
            v_cm = cm / max(3.0 - tau * (1 - math.exp(-3.0 / tau)), 0.5)   # less the time to speed up
            table.append([pct, round(v_cm / 3.2, 2)])
            print(f"  -> about {v_cm:.1f} cm/s once at speed ({v_cm / 3.2:.2f} camera heights/s)")
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        raw.close()
    if table:
        OUT.mkdir(parents=True, exist_ok=True)
        f = OUT / f"{args.name}_speeds.json"
        f.write_text(json.dumps({"table": table, "tau": tau, "tested": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
        print(f"\nSaved {f.relative_to(ROOT)}: {table}")


def best_circle(ci: dict, side: str):
    """The tightest circle to one side, and the byte that gave it (the starting point's byte unless the
    extreme one is clearly tighter: 1 cm or more)."""
    std = ci.get(f"{side}_0x{0x40 if side == 'left' else 0xC0:02X}_cm")
    ext = ci.get(f"{side}_0x{0x00 if side == 'left' else 0xFF:02X}_cm")
    if std is None and ext is None:
        return None, None
    if ext is not None and (std is None or ext <= std - 1.0):
        return ext, 0x00 if side == "left" else 0xFF
    return std, 0x40 if side == "left" else 0xC0


def compare(args):
    from car_day import needed_curvature, steer_deg_from_circle, CM_PER_UNIT
    from control_study import get_track
    cfg = load_config()
    L = float(cfg.get("control", {}).get("wheelbase", 1.375))
    cars = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*.json"))]
    if not cars:
        sys.exit("No cars tested yet: py tools/car_compare.py test <name>")
    boards = ("board1", "board1_r", "board2", "board2_r")
    tracks = {b: get_track(b) for b in boards}
    rows = []
    for c in cars:
        ci = c.get("circles", {})
        dl, bl = best_circle(ci, "left")
        dr, br = best_circle(ci, "right")
        row = {"name": c["name"], "d_left": dl, "d_right": dr,
               "bytes": "-" if bl is None or br is None else f"0x{bl:02X}/0x{br:02X}"}
        if dl and dr:
            k = {"left": math.tan(math.radians(steer_deg_from_circle(dl, L))) / L,
                 "right": math.tan(math.radians(steer_deg_from_circle(dr, L))) / L}
            need = {}
            for b, tr in tracks.items():
                n, _ = needed_curvature(tr, k)
                need[b] = max(n["left"] / k["left"], n["right"] / k["right"])
            row["board1"] = min(need["board1"], need["board1_r"])
            row["board1_way"] = "as drawn" if need["board1"] <= need["board1_r"] else "reversed"
            row["board2"] = min(need["board2"], need["board2_r"])
            row["board2_way"] = "as drawn" if need["board2"] <= need["board2_r"] else "reversed"
            row["worst"] = max(row["board1"], row["board2"])
        v = c.get("video", {})
        row["fps"], row["lost"], row["gaps"] = v.get("fps"), v.get("lost"), v.get("gaps_over_150ms")
        row["reverse"] = c.get("reverse", {}).get("reverse_cm_s")
        rows.append(row)

    def fmt(x, f="{:.0f}"):
        return "-" if x is None else f.format(x)
    print(f"{'car':8s} {'circle L/R cm':>13s} {'board 1':>16s} {'board 2':>16s} {'video fps':>9s} "
          f"{'lost':>5s} {'stutters':>8s} {'back cm/s':>9s}  lock bytes (left/right)")
    for r in rows:
        b1 = f"{100 * r['board1']:.0f}% {r['board1_way']}" if "board1" in r else "-"
        b2 = f"{100 * r['board2']:.0f}% {r['board2_way']}" if "board2" in r else "-"
        print(f"{r['name']:8s} {fmt(r['d_left'])+'/'+fmt(r['d_right']):>13s} {b1:>16s} {b2:>16s} "
              f"{fmt(r['fps'], '{:.1f}'):>9s} {fmt(r['lost']):>5s} {fmt(r['gaps']):>8s} "
              f"{fmt(r['reverse'], '{:.1f}'):>9s}  {r['bytes']}")
    print("\nboard %: how much of the car's full lock the sharpest turn needs, driving that board the better way"
          "\n(above 100%: no path inside the lane at that turn). Lower is better.")
    ranked = [r for r in rows if "worst" in r]
    if ranked:
        def key(r):
            video_bad = r["fps"] is not None and (r["fps"] < 15 or (r["gaps"] or 0) > 5)
            return (video_bad, round(r["worst"], 2), -(r["reverse"] or 0))
        best = min(ranked, key=key)
        print(f"\nBest: {best['name']} (the sharpest board turn needs {100 * best['worst']:.0f}% of its lock"
              + (", video weak!" if key(best)[0] else "") + ").")
        print("Then: put its lock bytes in config.yaml (car: steer_left / steer_right), and go on with "
              "docs/car_day.md.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("test", help="the guided test of one car")
    t.add_argument("name")
    t.add_argument("--dry-run", action="store_true", help="send nothing (to try the steps without a car)")
    sub.add_parser("compare", help="compare the tested cars")
    sp = sub.add_parser("speeds", help="Speed % -> real speed, measured")
    sp.add_argument("name", nargs="?", default="car1")
    sp.add_argument("--levels", default="10,12,14,17,20,24")
    sp.add_argument("--dry-run", action="store_true")
    st = sub.add_parser("straight", help="find the steering byte that drives straight")
    st.add_argument("--start", help="first byte to try, e.g. 0x6B (default: car: steer_center)")
    st.add_argument("--speed", default=25.0, help="Speed %% (car1 moves from 25%%)")
    st.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    {"test": test, "compare": compare, "straight": straight, "speeds": speeds}[args.what](args)


if __name__ == "__main__":
    main()
