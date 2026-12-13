"""Which of our cars is best? A guided test of each car (about 10 minutes), then a comparison.

    py tools/car_compare.py test car1        connect the laptop to car1's WiFi first
    py tools/car_compare.py test car2
    py tools/car_compare.py test car3
    py tools/car_compare.py compare          the table, and which car to take

`test` walks through, asking at each step (Enter = go on, s = skip the step):
  1. Video: 10 s of the car's stream: frames per second, frames lost, the longest gap.
  2. Steering range (car lifted, wheels in the air): the steering byte past the starting point's
     0x40 / 0xC0 full lock, step by step, until the wheels stop turning further.
  3. Driving straight (car on the floor): which way it drifts at Wheel 50%.
  4. Full-lock circles each way (car on the floor, about 60 x 60 cm free): you measure the diameter
     drawn by the middle of the car.
  5. Backing up: 2 s at Speed -70%; you measure how far it went.
The answers go to runs/cars/<name>.json, with a few camera frames in runs/cars/<name>/.

`compare` ranks the cars by what decides the boards (D49, D52): how much of its full lock the sharpest
turn of each board asks for, driving each board the better way; then the video and backing up.
Nothing here changes config.yaml: after choosing, put the chosen car's steering bytes there and go on
with docs/car_day.md (calibration drive, tools/car_day.py measure / boards / tune).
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


def steering_test(raw: Raw) -> dict:
    print("  Lift the car: wheels in the air. Watch the front wheels.")
    ask("  Enter when lifted:")
    raw.hold(0x40)
    side = ask("  Wheel byte 0x40 now. Did the wheels turn LEFT? [y/n]", "y")
    swapped = side.startswith("n")
    if swapped:
        print("  -> left and right are swapped on this car (config: swap steer_left / steer_right).")
    out = {"swapped": swapped}
    for name, steps in (("left", LEFT_STEPS), ("right", RIGHT_STEPS)):
        raw.hold(0x80)
        time.sleep(0.8)
        limit = steps[0]
        raw.hold(steps[0])
        time.sleep(1.0)
        for b in steps[1:]:
            raw.hold(b)
            time.sleep(1.0)
            a = ask(f"  byte 0x{b:02X}: did the wheels turn further than at 0x{limit:02X}? "
                    f"[y/n, b = the servo buzzes/strains]", "n")
            if a.startswith("y"):
                limit = b
            else:
                break
        out[f"{name}_byte"] = limit
        print(f"  full lock byte, byte-{name} side: 0x{limit:02X}")
    raw.hold(0x80)
    return out


def straight_test(raw: Raw, speed: float) -> dict:
    print("  Car on the floor, a straight line of about 1 m ahead of it.")
    if ask("  Enter to drive 2 s straight (s = skip):") == "s":
        return {}
    raw.drive(0x80, speed, 2.0)
    dist = ask_number("  How far did it go, cm?")
    drift = ask_number("  How far to the side did it end, cm (right +, left -)?")
    out = {"straight_cm": dist, "drift_cm": drift, "speed_pct": speed}
    if dist and drift is not None and dist > 5:
        out["drift_deg"] = round(math.degrees(math.atan2(2 * drift, dist)), 1)   # a constant turn ~ 2x the angle
        print(f"  it turns {out['drift_deg']:+.1f} degrees over the run ({'right' if drift > 0 else 'left'})")
    return out


def moving_speed(raw: Raw) -> float:
    speed = 20.0
    print("  Finding a slow Speed % that moves the car steadily (car on the floor, room ahead).")
    while True:
        if ask(f"  Enter to try Speed {speed:.0f}% for 1 s (s = keep {speed:.0f}%):") == "s":
            return speed
        raw.drive(0x80, speed, 1.0)
        a = ask("  Did it move steadily? [y / m = needs more / l = too fast]", "y")
        if a.startswith("m"):
            speed = min(60.0, speed + 5.0)
        elif a.startswith("l"):
            speed = max(5.0, speed - 5.0)
        else:
            return speed


def circle_test(raw: Raw, steer: dict, speed: float) -> dict:
    out = {}
    swapped = steer.get("swapped", False)
    for name in ("left", "right"):                   # the car's real left and right
        byte_side = {"left": "right", "right": "left"}[name] if swapped else name
        b = steer.get(f"{byte_side}_byte", 0x40 if byte_side == "left" else 0xC0)
        print(f"  Full lock {name} (byte 0x{b:02X}), Speed {speed:.0f}%, 6 s: about 60 x 60 cm free.")
        if ask("  Enter to go (s = skip):") == "s":
            continue
        raw.drive(b, speed, 6.0)
        d = ask_number(f"  Diameter of the circle drawn by the MIDDLE of the car, {name}, cm?")
        if d is not None:
            out[f"{name}_diameter_cm"] = d
    return out


def reverse_test(raw: Raw) -> dict:
    print("  Backing up: 2 s at Speed -70%, straight. About 50 cm free behind the car.")
    if ask("  Enter to go (s = skip):") == "s":
        return {}
    raw.drive(0x80, -70.0, 2.0)
    d = ask_number("  How far did it back up, cm (0 if it did not move)?")
    return {"reverse_cm_2s": d, "reverse_cm_s": None if d is None else round(d / 2.0, 1)}


def test(args):
    cfg = load_config()["car"]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{args.name}.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"name": args.name}
    print(f"Testing {args.name}. The laptop must be on this car's WiFi. Ctrl+C stops the car and quits.\n")
    raw = None
    try:
        print("1. Video")
        if ask("  Enter to start (s = skip):") != "s":
            res["video"] = video_test(cfg, OUT / args.name)
        raw = Raw(cfg, dry_run=args.dry_run)
        print("\n2. Steering range")
        if ask("  Enter to start (s = skip):") != "s":
            res["steering"] = steering_test(raw)
        print("\n3. Driving straight")
        speed = moving_speed(raw)
        res["moving_speed_pct"] = speed
        # a step skipped now keeps what an earlier test of this car found (to redo one step only)
        res["straight"] = {**res.get("straight", {}), **straight_test(raw, speed)}
        print("\n4. Full-lock circles")
        res["circles"] = {**res.get("circles", {}), **circle_test(raw, res.get("steering", {}), speed)}
        print("\n5. Backing up")
        res["reverse"] = {**res.get("reverse", {}), **reverse_test(raw)}
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        if raw is not None:
            raw.close()
        res["tested"] = time.strftime("%Y-%m-%d %H:%M")
        f.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"\nSaved {f.relative_to(ROOT)}")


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
        dl, dr = ci.get("left_diameter_cm"), ci.get("right_diameter_cm")
        row = {"name": c["name"], "d_left": dl, "d_right": dr}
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
        row["drift"] = c.get("straight", {}).get("drift_deg")
        row["reverse"] = c.get("reverse", {}).get("reverse_cm_s")
        st = c.get("steering", {})
        row["bytes"] = (f"0x{st['left_byte']:02X}/0x{st['right_byte']:02X}" if "left_byte" in st else "-")
        rows.append(row)

    def fmt(x, f="{:.0f}"):
        return "-" if x is None else f.format(x)
    print(f"{'car':8s} {'circle L/R cm':>13s} {'board 1':>16s} {'board 2':>16s} {'video fps':>9s} "
          f"{'lost':>5s} {'stutters':>8s} {'drift':>6s} {'back cm/s':>9s}  lock bytes")
    for r in rows:
        b1 = f"{100 * r['board1']:.0f}% {r['board1_way']}" if "board1" in r else "-"
        b2 = f"{100 * r['board2']:.0f}% {r['board2_way']}" if "board2" in r else "-"
        print(f"{r['name']:8s} {fmt(r['d_left'])+'/'+fmt(r['d_right']):>13s} {b1:>16s} {b2:>16s} "
              f"{fmt(r['fps'], '{:.1f}'):>9s} {fmt(r['lost']):>5s} {fmt(r['gaps']):>8s} "
              f"{fmt(r['drift'], '{:+.1f}'):>6s} {fmt(r['reverse'], '{:.1f}'):>9s}  {r['bytes']}")
    print("\nboard %: how much of the car's full lock the sharpest turn needs, driving that board the better way"
          "\n(above 100%: no path inside the lane at that turn). Lower is better.")
    ranked = [r for r in rows if "worst" in r]
    if ranked:
        def key(r):
            video_bad = (r["fps"] or 0) < 15 or (r["gaps"] or 0) > 5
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
    args = ap.parse_args()
    {"test": test, "compare": compare}[args.what](args)


if __name__ == "__main__":
    main()
