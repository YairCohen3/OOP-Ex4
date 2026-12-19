"""Is the camera's tilt (pitch) right? (19 Dec. 2026)

The road's two edge lines are parallel, so on a straight stretch the road is equally wide near and
far. If the camera profile's pitch is off, the bird's-eye view is not: a pitch set too far down makes
the road narrow with distance (19 Dec.: 3.57 camera heights wide at 2 ahead, 3.08 at 7 - every
distance ahead 15% short, bends seen nearer and tighter than they are). This tool replays a recorded
drive, keeps the frames where both edges are seen and straight, and finds the pitch at which the
road's width does not change with distance.

    python tools/check_pitch.py runs/<run>/ [first_frame] [last_frame] [--write]

--write puts the pitch found into the camera profile used for that video.
"""
import contextlib, io, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import yaml
from racer.config import load_config, apply_board, load_profile, ROOT
from racer.perception import Perception
from racer.sources import VideoFileSource

YS = np.array([2.5, 3.0, 4.0, 5.0, 6.0, 7.0])


def straight(w):
    w = w[(w[:, 1] > 1.5) & (w[:, 1] < 7.5)]
    if len(w) < 10 or np.ptp(w[:, 1]) < 4.0:
        return False
    return abs(np.polyfit(w[:, 1], w[:, 0], 2)[0]) < 0.01


def widths(cam, pix_l, pix_r):
    """The road's width at YS ahead, the edge lines' pixels put on the floor with this camera."""
    out = []
    for pl, pr in zip(pix_l, pix_r):
        xl, yl, ok_l = cam.image_to_ground(pl[:, 0], pl[:, 1])
        xr, yr, ok_r = cam.image_to_ground(pr[:, 0], pr[:, 1])
        if ok_l.sum() < 5 or ok_r.sum() < 5:
            continue
        ol, orr = np.argsort(yl[ok_l]), np.argsort(yr[ok_r])
        a = np.interp(YS, yl[ok_l][ol], xl[ok_l][ol], left=np.nan, right=np.nan)
        b = np.interp(YS, yr[ok_r][orr], xr[ok_r][orr], left=np.nan, right=np.nan)
        out.append(b - a)
    return np.array(out)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run = args[0]
    first = int(args[1]) if len(args) > 1 else 0
    last = int(args[2]) if len(args) > 2 else 10 ** 9
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = apply_board(load_config(None), "pink_race")
    path = os.path.join(run, "original.mp4")
    src = VideoFileSource(path)
    cam = load_profile("auto", *src.size)
    per = Perception(cam, cfg["perception"])
    pix_l, pix_r = [], []
    i = -1
    while True:
        ok, f, _ = src.read()
        i += 1
        if not ok or i > last:
            break
        v = per.process(f, 0.1)
        if i < first or v.left_wall is None or v.right_wall is None:
            continue
        if not all(getattr(v, "wall_fresh", (False, False))) or getattr(v, "inferred", []):
            continue
        L, R = np.asarray(v.left_wall, float)[:, :2], np.asarray(v.right_wall, float)[:, :2]
        if not (straight(L) and straight(R)):
            continue
        for w, store in ((L, pix_l), (R, pix_r)):
            u, vv, okk = cam.ground_to_image(w[:, 0], w[:, 1])
            store.append(np.column_stack([u[okk], vv[okk]]))
    n = min(len(pix_l), len(pix_r))
    if n < 5:
        print(f"Only {n} frames with both edges straight and seen: drive along a straight stretch and try again.")
        return
    base = cam.pitch_deg
    best = None
    for p in np.arange(base - 4.0, base + 4.01, 0.1):
        cam.pitch_deg = float(p)
        W = widths(cam, pix_l, pix_r)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            med = np.nanmedian(W, axis=0)
        use = ~np.isnan(med)
        if use.sum() < 4:
            continue
        slope = np.polyfit(YS[use], med[use], 1)[0]       # width change per camera height ahead
        if best is None or abs(slope) < abs(best[1]):
            best = (float(p), float(slope), med)
    cam.pitch_deg = base
    with __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        W0 = np.nanmedian(widths(cam, pix_l, pix_r), axis=0)
    if best is None:
        print("Could not measure the road's width far enough ahead.")
        return
    print(f"{n} frames with both edges straight")
    print("distance ahead:        " + "  ".join(f"{y:5.1f}" for y in YS))
    print(f"width, pitch {base:5.1f}:   " + "  ".join(f"{w:5.2f}" for w in W0))
    print(f"width, pitch {best[0]:5.1f}:   " + "  ".join(f"{w:5.2f}" for w in best[2]))
    print(f"Pitch now {base:.1f}, best {best[0]:.1f} (the road's width changes {best[1]:+.3f} per camera height).")
    if "--write" in sys.argv:
        prof = None
        for p in sorted((ROOT / "profiles").glob("*.yaml")):
            d = yaml.safe_load(open(p))
            if (d.get("width"), d.get("height")) == src.size:
                prof = p
        if prof is None:
            print("No profile file for this video size; nothing written.")
            return
        text = open(prof).read().splitlines()
        text = [f"pitch_deg: {best[0]:.1f}" if t.startswith("pitch_deg:") else t for t in text]
        open(prof, "w").write("\n".join(text) + "\n")
        print(f"Written to {prof}.")


if __name__ == "__main__":
    main()
