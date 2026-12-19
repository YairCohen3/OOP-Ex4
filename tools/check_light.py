"""Does the light here suit the camera? (19 Dec. 2026)

Run it on a short recorded drive (or a few seconds pushed by hand) in a new place, before driving
there for real: different lamps, daylight from a window, glare on the board all change what the camera
sees. It replays the drive through the perception and reports, per frame and in total:

  board      share of the picture that is the board
  contrast   how much darker the black lines are than the board (needs to be well over 40)
  glare      share of the board that shines white (lamp reflections: lines vanish there)
  edges      frames with both edge lines seen now (not remembered or guessed)
  dashes     frames with at least 3 dashes of the middle line

    python tools/check_light.py runs/<run>/ [first_frame] [last_frame]
"""
import contextlib, io, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from racer.config import load_config, apply_board, load_profile
from racer.perception import Perception
import racer.perception.perception as PP
from racer.sources import VideoFileSource


def main():
    run = sys.argv[1]
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    last = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = apply_board(load_config(None), "pink_race")
    src = VideoFileSource(os.path.join(run, "original.mp4"))
    per = Perception(load_profile("auto", *src.size), cfg["perception"])
    seen = {}
    orig = PP.board_masks

    def spy(bev, valid, bevspec, spec):
        out = orig(bev, valid, bevspec, spec)
        region, marker, _ = out
        lab = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0].astype(np.float32)
        a, b = lab[:, :, 1].astype(np.float32), lab[:, :, 2].astype(np.float32)
        ok = valid > 0
        reg = (region > 0) & ok
        seen["board"] = float(reg.sum()) / max(float(ok.sum()), 1.0)
        if reg.any():
            ref = float(np.median(L[reg & ~(marker > 0)])) if (reg & ~(marker > 0)).any() else float(np.median(L[reg]))
            ln = L[(marker > 0) & reg]
            seen["contrast"] = ref - float(np.median(ln)) if len(ln) > 50 else None
            gl = reg & (L > ref + spec.get("glare_dl", 45)) & (np.hypot(a - 128, b - 128) < spec.get("glare_chroma", 18))
            seen["glare"] = float(gl.sum()) / max(float(reg.sum()), 1.0)
        return out

    PP.board_masks = spy
    rows = []
    i = -1
    while True:
        ok, f, _ = src.read()
        i += 1
        if not ok or i > last:
            break
        seen.clear()
        v = per.process(f, 0.1)
        if i < first:
            continue
        fr = getattr(v, "wall_fresh", (False, False))
        both = v.left_wall is not None and v.right_wall is not None and fr[0] and fr[1] and not getattr(v, "inferred", [])
        rows.append((seen.get("board", 0.0), seen.get("contrast"), seen.get("glare", 0.0), both,
                     len(getattr(v, "dash_blobs", []) or []) >= 3))
    if not rows:
        print("No frames.")
        return
    board = np.array([r[0] for r in rows])
    con = np.array([r[1] for r in rows if r[1] is not None])
    glare = np.array([r[2] for r in rows])
    edges = np.mean([r[3] for r in rows])
    dashes = np.mean([r[4] for r in rows])
    print(f"{len(rows)} frames")
    print(f"board in the picture   {np.median(board):.0%}")
    print(f"line contrast          {np.median(con):.0f} (lowest tenth {np.percentile(con, 10):.0f})" if len(con) else "line contrast          -")
    print(f"glare on the board     {np.median(glare):.1%} (worst tenth {np.percentile(glare, 90):.1%})")
    print(f"both edges seen        {edges:.0%} of frames")
    print(f"3+ dashes seen         {dashes:.0%} of frames")
    bad = []
    if len(con) and np.percentile(con, 10) < 40:
        bad.append("the lines are faint in places (contrast under 40): more light, or light from another side")
    if np.percentile(glare, 90) > 0.03:
        bad.append("glare: a lamp reflects on the board - move or dim it, or turn the board")
    if edges < 0.35:
        bad.append("both edge lines are seen in fewer than a third of the frames")
    print("OK for driving." if not bad else "Check: " + "; ".join(bad) + ".")


if __name__ == "__main__":
    main()
