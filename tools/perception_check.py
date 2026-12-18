"""Perception check on a recorded run (18 Dec. 2026): per-frame numbers and a contact sheet of the
bird's-eye view with what was found - the edge lines (left blue, right red), every other line
(grey), one dot per dash (green) and the road's middle (yellow).

    python tools/perception_check.py runs/<run>/ [board] [every] [out.jpg]
"""
import contextlib, io, json, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import cv2
import numpy as np
from racer.config import load_config, apply_board, load_profile
from racer.perception import Perception
from racer.sources import VideoFileSource


def between(blob, lw, rw):
    """1 if this dash is between the two walls at its own distance ahead, 0 if both walls are
    there at its distance but it is not, None if they are not both there."""
    def x_at(w, y):
        w = np.asarray(w, float)
        k = int(np.argmin(np.abs(w[:, 1] - y)))
        return w[k, 0] if abs(w[k, 1] - y) < 0.4 else None
    a, b = x_at(lw, blob.cy), x_at(rw, blob.cy)
    if a is None or b is None:
        return None
    return int(a < blob.cx < b)


def draw(view, bev):
    img = view.bev.copy()
    def poly(c, col, t=2):
        c = np.asarray(c, float)
        if len(c) < 2:
            return
        x, y = bev.to_px(c[:, 0], c[:, 1])
        cv2.polylines(img, [np.column_stack([x, y]).astype(np.int32)], False, col, t, cv2.LINE_AA)
    for c in view.lines:
        poly(c, (150, 150, 150), 1)
    inf = getattr(view, "inferred", [])
    if view.left_wall is not None:
        poly(view.left_wall, (255, 200, 150) if "left" in inf else (255, 80, 0), 1 if "left" in inf else 2)
    if view.right_wall is not None:
        poly(view.right_wall, (160, 160, 255) if "right" in inf else (0, 0, 255), 1 if "right" in inf else 2)
    if view.center is not None:
        poly(view.center, (0, 230, 255), 1)
    for b in getattr(view, "dash_blobs", []):
        x, y = bev.to_px(b.cx, b.cy)
        cv2.circle(img, (int(x), int(y)), 4, (0, 200, 0), -1, cv2.LINE_AA)
    return img


def main():
    D = sys.argv[1].rstrip("/") + "/"
    board = sys.argv[2] if len(sys.argv) > 2 else "pink_race"
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    out = sys.argv[4] if len(sys.argv) > 4 else None
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = apply_board(load_config(None), board)
    cfg["perception"].update(json.loads(__import__("os").environ.get("PERO", "{}")))
    last = int(__import__("os").environ.get("LAST", "100000"))
    src = VideoFileSource(D + "original.mp4")
    cam = load_profile("auto", *src.size)
    per = Perception(cam, cfg["perception"])
    rows, tiles, i = [], [], -1
    while True:
        ok, f, _ = src.read()
        i += 1
        if not ok or i > last:
            break
        v = per.process(f, 0.1)
        inf = getattr(v, "inferred", [])
        lf = v.left_wall is not None and per.corridor.left_age == 0 and "left" not in inf
        rf = v.right_wall is not None and per.corridor.right_age == 0 and "right" not in inf
        lg = v.left_wall is not None and per.corridor.left_age == 0
        rg = v.right_wall is not None and per.corridor.right_age == 0
        nb = len(v.dash_blobs)
        bw = [between(b, v.left_wall, v.right_wall) for b in v.dash_blobs] \
            if (v.left_wall is not None and v.right_wall is not None) else []
        bw = [x for x in bw if x is not None]
        inside = sum(bw) if len(bw) >= 2 else None
        sd = getattr(per.corridor, "sides", None) or []
        rows.append(dict(i=i, both_now=bool(lg and rg), guessed=len(inf), flagged=bool(getattr(v, "fake_lane", False)), sides=sum(1 for x in sd if x),  lines=len(v.lines), left=lf, right=rf, dashes=nb, inside=inside,
                         width=None if v.corridor_width is None else round(v.corridor_width, 2), src=v.source))
        pick = __import__("os").environ.get("ONLY")
        want = (i % every == 0 and i >= int(__import__("os").environ.get("FROM", "0"))) if not pick else (pick == "fake" and inside == 0 and len(tiles) < 40)
        if out and want:
            t = draw(v, per.bev)
            cv2.putText(t, str(i), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            tiles.append(cv2.resize(t, (t.shape[1] * 200 // t.shape[0], 200)))
    n = len(rows)
    both = sum(r["left"] and r["right"] for r in rows)
    fake = sum(1 for r in rows if r["inside"] == 0 and r["dashes"] >= 2)
    print(json.dumps(dict(frames=n, both_edges=round(both / n, 3), both_with_guess=round(sum(r["both_now"] for r in rows) / n, 3),
                          guessed_frames=sum(r["guessed"] > 0 for r in rows), any_edge=round(sum(r["left"] or r["right"] for r in rows) / n, 3),
                          with_dashes=round(sum(r["dashes"] > 0 for r in rows) / n, 3),
                          mean_dashes=round(np.mean([r["dashes"] for r in rows]), 2),
                          no_dash_between=fake, flagged_fake=sum(r["flagged"] for r in rows), line_sides_known=round(sum(r["sides"] for r in rows) / max(1, sum(r["lines"] for r in rows)), 3))))
    if out and tiles:
        w = max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
        per_row = 10
        while len(tiles) % per_row:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(out, np.vstack([np.hstack(tiles[j:j + per_row]) for j in range(0, len(tiles), per_row)]))
    json.dump(rows, open((out or "/tmp/pc") + ".json", "w"), default=int)


if __name__ == "__main__":
    main()
