"""Track the car on the board in a top-down video (18 Dec. 2026): its position in board millimetres
per frame, the board straightened by its four corners (100 x 70 cm). Used to calibrate the simulated car.

    python tools/topdown_track.py video.mp4 out.json [every_nth_frame]
"""
import sys, json, cv2, numpy as np
vid, out, step = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2
cap = cv2.VideoCapture(vid); fps = cap.get(cv2.CAP_PROP_FPS) or 60
W, H = 1000, 700                       # mm
def corners(im):
    a = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 1]
    pink = cv2.morphologyEx(((a > 150) * 255).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cs, _ = cv2.findContours(pink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2).astype(np.float32)
    if len(ap) != 4: return None
    # order: by angle around the centre, then rotate so the long sides are horizontal
    m = ap.mean(0); ang = np.arctan2(ap[:, 1] - m[1], ap[:, 0] - m[0]); ap = ap[np.argsort(ang)]   # tl? sorted from -pi
    # start at the corner with smallest x+y (top-left)
    k = int(np.argmin(ap.sum(1))); ap = np.roll(ap, -k, 0)          # tl, tr, br, bl (clockwise in image)
    if np.linalg.norm(ap[1] - ap[0]) < np.linalg.norm(ap[3] - ap[0]):  # portrait: rotate so long side is x
        ap = np.roll(ap, -1, 0)
    return ap
rows, prev, n, Hm = [], None, -1, None
while True:
    ok, im = cap.read(); n += 1
    if not ok: break
    if n % step: continue
    c = corners(im)
    if c is not None:
        Hm = cv2.getPerspectiveTransform(c, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    if Hm is None: continue
    w = cv2.warpPerspective(im, Hm, (W, H))
    lab = cv2.cvtColor(w, cv2.COLOR_BGR2LAB); a = lab[:, :, 1].astype(int)
    notpink = ((a < 145) * 255).astype(np.uint8)
    notpink[:15] = notpink[-15:] = 0; notpink[:, :15] = notpink[:, -15:] = 0
    blob = cv2.morphologyEx(notpink, cv2.MORPH_OPEN, np.ones((17, 17), np.uint8))
    k, lab_, st, cen = cv2.connectedComponentsWithStats(blob)
    cand = [(cen[i], st[i, 4]) for i in range(1, k) if 400 < st[i, 4] < 6000]
    pos = None
    if cand:
        if prev is None:
            pos = max(cand, key=lambda c: c[1])[0]
        else:
            d = [np.linalg.norm(c[0] - prev) for c in cand]
            j = int(np.argmin(d))
            if d[j] < 60: pos = cand[j][0]
    if pos is not None: prev = pos
    rows.append({"t": n / fps, "x": None if pos is None else float(pos[0]), "y": None if pos is None else float(pos[1]),
                 "cands": [[float(c[0][0]), float(c[0][1]), int(c[1])] for c in cand]})
json.dump(rows, open(out, "w"))
print(len(rows), "frames", sum(r["x"] is not None for r in rows), "tracked")
