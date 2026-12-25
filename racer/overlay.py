"""Overlay (SRS FR-5): the center line in yellow and the Wheel / Speed commands on the video."""
from __future__ import annotations

import cv2
import numpy as np

from .camera import CameraModel

YELLOW = (0, 230, 255)
ORANGE = (0, 140, 255)
GREEN = (60, 220, 60)
WHITE = (255, 255, 255)
RED = (40, 40, 230)


def _to_image(cam: CameraModel, pts: np.ndarray, frame_shape) -> np.ndarray | None:
    u, v, ok = cam.ground_to_image(pts[:, 0], pts[:, 1])
    if not ok.any():
        return None
    sx = frame_shape[1] / cam.width
    sy = frame_shape[0] / cam.height
    return np.column_stack([u[ok] * sx, v[ok] * sy])


def _text(img, text, org, scale, color, thick):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, cam: CameraModel, view, cmd, debug: bool = False,
                 extra: str | None = None) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    scale = h / 480.0
    thick = max(2, int(round(3 * scale)))

    # the center line in yellow (FR-5.1), glued to the dashes found in THIS frame:
    # a line through the centers of the dashes, nothing drawn when nothing was found
    if view is not None and view.source == "dashes" and len(view.dashes) >= 2:
        pts = np.array([[d.cx, d.cy] for d in view.dashes])
        img_pts = _to_image(cam, pts, out.shape)
        if img_pts is not None and len(img_pts) >= 2:
            cv2.polylines(out, [img_pts.astype(np.int32)], False, YELLOW, thick + 1, cv2.LINE_AA)
            for x, y in img_pts:
                cv2.circle(out, (int(x), int(y)), thick + 1, YELLOW, -1, cv2.LINE_AA)
    if view is not None and view.center is not None and len(view.center) >= 2 and \
            view.source in ("dashes", "memory") and len(view.center) - view.n_seen >= 2:
        # remembered line (D39): seen in earlier frames, out of sight now - thin orange
        rest = view.center[max(view.n_seen - 1, 0):]
        img_pts = _to_image(cam, rest, out.shape)
        if img_pts is not None and len(img_pts) >= 2:
            cv2.polylines(out, [img_pts.astype(np.int32)], False, ORANGE, max(1, thick - 1), cv2.LINE_AA)
    if view is not None and view.source == "outer edge" and view.center is not None and len(view.center) >= 2:
        # center line taken from the outer edge in a tight turn (D47): cyan, thin
        img_pts = _to_image(cam, view.center[view.center[:, 1] > 0.5] if (view.center[:, 1] > 0.5).sum() >= 2
                            else view.center, out.shape)
        if img_pts is not None and len(img_pts) >= 2:
            cv2.polylines(out, [img_pts.astype(np.int32)], False, (255, 220, 0), max(1, thick - 1), cv2.LINE_AA)
    if view is not None and view.source == "edges" and view.center is not None and len(view.center) >= 2:
        img_pts = _to_image(cam, view.center, out.shape)   # backup line (edges), if enabled
        if img_pts is not None and len(img_pts) >= 2:
            cv2.polylines(out, [img_pts.astype(np.int32)], False, YELLOW, thick, cv2.LINE_AA)
    # the road's short map (19 Dec.): lines seen lately, out of view now or not, moved with the car - grey dots
    lm = getattr(view, "line_map", None) if view is not None else None
    if lm is not None and len(lm):
        lm = np.asarray(lm, float)[:, :2]
        lm = lm[(lm[:, 1] > 0.3)][::2]
        img_pts = _to_image(cam, lm, out.shape) if len(lm) else None
        if img_pts is not None:
            for x, y in img_pts:
                cv2.circle(out, (int(x), int(y)), max(1, thick // 2), (170, 170, 170), -1, cv2.LINE_AA)
    # the corridor (D67): its walls - the edge lines the car keeps away from - in red, its middle in yellow
    if view is not None and getattr(view, "walls", None):
        inf = getattr(view, "inferred", [])
        guesses = [w for side, w in (("left", view.left_wall), ("right", view.right_wall)) if side in inf and w is not None]
        for wall in view.walls:
            pts = wall[wall[:, 1] > 0.3] if (wall[:, 1] > 0.3).sum() >= 2 else None
            img_pts = _to_image(cam, pts, out.shape) if pts is not None else None
            if img_pts is not None and len(img_pts) >= 2:
                if any(wall is g for g in guesses):
                    # an edge guessed from the other edge and the dashes: thin, in dots
                    for x, y in img_pts[::2]:
                        cv2.circle(out, (int(x), int(y)), max(1, thick // 2), (130, 130, 255), -1, cv2.LINE_AA)
                else:
                    cv2.polylines(out, [img_pts.astype(np.int32)], False, (0, 0, 255), thick + 1, cv2.LINE_AA)
    # the safety margin (19 Dec., as Yair drew it): a blue line where the car's middle may go at most -
    # each edge line moved in by half the car and the planner's margin - and the forbidden strip between
    # it and the edge line hatched in blue
    keep = getattr(cmd, "keep_off", None) if cmd is not None else None
    if keep and view is not None:
        blue = (255, 150, 30)
        for wall, sgn in ((getattr(view, "left_wall", None), 1.0), (getattr(view, "right_wall", None), -1.0)):
            if wall is None or len(wall) < 3:
                continue
            wl = np.asarray(wall, float)[:, :2]
            t = np.gradient(wl, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
            # (walls run from their end nearest the car: round a U-turn's tip the line comes back
            # towards the car, and the road stays on the same side of it all the way)
            inner = wl + sgn * keep * np.stack([t[:, 1], -t[:, 0]], axis=1)
            ok = (inner[:, 1] > 0.3) & (wl[:, 1] > 0.3)
            if ok.sum() < 2:
                continue
            wl, inner = wl[ok], inner[ok]
            ip = _to_image(cam, inner, out.shape)
            wp = _to_image(cam, wl, out.shape)
            if ip is None or wp is None or len(ip) < 2 or len(ip) != len(wp):
                continue
            ip, wp = ip.astype(np.int32), wp.astype(np.int32)
            cv2.polylines(out, [ip], False, blue, thick + 1, cv2.LINE_AA)
            # hatching: a stroke every half camera height, from the line slanting forward to the edge line
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(inner, axis=0), axis=1))])
            nxt = 0.0
            for k in range(len(ip)):
                if arc[k] < nxt:
                    continue
                nxt = arc[k] + 0.5
                j = int(min(np.searchsorted(arc, arc[k] + 0.35), len(wp) - 1))
                cv2.line(out, tuple(ip[k]), tuple(wp[j]), blue, max(1, thick - 1), cv2.LINE_AA)
    # the road by rules (24 Dec.): each edge marked L or R where it starts, the middle in yellow
    if view is not None and str(getattr(view, "source", "")).startswith("lanes"):
        for wall, tag in ((getattr(view, "left_wall", None), "L"), (getattr(view, "right_wall", None), "R")):
            if wall is None or len(wall) < 2:
                continue
            pts = wall[wall[:, 1] > 0.3] if (wall[:, 1] > 0.3).sum() >= 2 else wall
            ip = _to_image(cam, pts, out.shape)
            if ip is not None and len(ip):
                x, y = ip[0]
                _text(out, tag, (int(x) + 6, int(y) - 6), 0.9 * scale, (0, 0, 255), max(1, int(2 * scale)))
        safe_ = float(getattr(view, "edge_safe", 0.0) or 0.0)
        if safe_ > 0:
            # the safety margin: a narrow hatched blue strip just inside each edge, where the car's side does not go
            # (25 Dec. 22:37, Yair's drawing)
            for wall, side in ((getattr(view, "left_wall", None), 1.0), (getattr(view, "right_wall", None), -1.0)):
                if wall is None or len(wall) < 3:
                    continue
                wl = np.asarray(wall, float)
                t = np.gradient(wl, axis=0)
                t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
                inner = wl + side * safe_ * np.stack([t[:, 1], -t[:, 0]], axis=1)
                keep = (wl[:, 1] > 0.3) & (inner[:, 1] > 0.3)
                if keep.sum() < 2:
                    continue
                a_ = _to_image(cam, wl[keep], out.shape)
                b_ = _to_image(cam, inner[keep], out.shape)
                if a_ is None or b_ is None:
                    continue
                ok_ = np.isfinite(a_).all(axis=1) & np.isfinite(b_).all(axis=1)
                a_, b_ = a_[ok_], b_[ok_]
                if len(a_) < 2:
                    continue
                BLUE = (255, 60, 40)
                cv2.polylines(out, [b_.astype(np.int32)], False, BLUE, max(1, thick), cv2.LINE_AA)
                step = max(1, len(a_) // 12)
                for k in range(0, len(a_), step):                    # the hatching across the strip
                    cv2.line(out, tuple(a_[k].astype(int)), tuple(b_[k].astype(int)), BLUE, max(1, thick - 1), cv2.LINE_AA)
        if view.center is not None and len(view.center) >= 2:
            c = view.center[view.center[:, 1] > 0.3] if (view.center[:, 1] > 0.3).sum() >= 2 else view.center
            ip = _to_image(cam, c, out.shape)
            ip = ip[np.isfinite(ip).all(axis=1)] if ip is not None else None
            if ip is not None and len(ip) >= 2:
                cv2.polylines(out, [ip.astype(np.int32)], False, YELLOW, thick + 1, cv2.LINE_AA)
    # one dot on every dash of the middle line found in this frame (18 Dec.)
    blobs = getattr(view, "dash_blobs", None) if view is not None else None
    if blobs:
        img_pts = _to_image(cam, np.array([[d.cx, d.cy] for d in blobs]), out.shape)
        if img_pts is not None:
            for x, y in img_pts:
                cv2.circle(out, (int(x), int(y)), thick + 2, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(out, (int(x), int(y)), thick + 1, GREEN, -1, cv2.LINE_AA)
    if view is not None and getattr(view, "fake_lane", False):
        _text(out, "NOT A LANE", (int(10 * scale), int(h - 25 * scale)), 0.8 * scale, RED, max(1, int(2 * scale)))
    if view is not None and view.source == "corridor" and view.center is not None and len(view.center) >= 2:
        mid = view.center[view.center[:, 1] > 0.3]
        img_pts = _to_image(cam, mid, out.shape) if len(mid) >= 2 else None
        if img_pts is not None and len(img_pts) >= 2:
            cv2.polylines(out, [img_pts.astype(np.int32)], False, YELLOW, thick, cv2.LINE_AA)
    # the commands (FR-5.2), like the example in the assignment
    if cmd is not None:
        x0 = int(w - 230 * scale)
        _text(out, f"Wheel: {cmd.wheel:.0f}%", (x0, int(h - 60 * scale)), 0.8 * scale, GREEN,
              max(1, int(2 * scale)))
        _text(out, f"Speed: {cmd.speed:.0f}%", (x0, int(h - 25 * scale)), 0.8 * scale, GREEN,
              max(1, int(2 * scale)))

    if debug and cmd is not None:
        path = getattr(cmd, "path", None)
        if path is not None and len(path) >= 2:          # the planned path in the lane (D38)
            pp = _to_image(cam, path[path[:, 1] > 0.5], out.shape) if (path[:, 1] > 0.5).sum() >= 2 else None
            if pp is not None and len(pp) >= 2:
                cv2.polylines(out, [pp.astype(np.int32)], False, GREEN, 1, cv2.LINE_AA)
        if cmd.target is not None:
            tp = _to_image(cam, np.array([cmd.target]), out.shape)
            if tp is not None and len(tp):
                cv2.circle(out, tuple(int(c) for c in tp[0]), thick * 2, GREEN, -1, cv2.LINE_AA)
        # steering bar: centre = straight
        x0 = int(w - 230 * scale)
        bx, by, bw = x0, int(h - 95 * scale), int(200 * scale)
        cv2.rectangle(out, (bx, by), (bx + bw, by + int(8 * scale)), WHITE, 1)
        cx = bx + int(bw * cmd.wheel / 100.0)
        cv2.rectangle(out, (cx - 3, by - 3), (cx + 3, by + int(8 * scale) + 3), GREEN, -1)

    if debug and view is not None:
        status = f"{view.source}  conf {view.confidence:.2f}  see {view.visible_length:.1f}"
        if view.road_width:
            status += f"  road {view.road_width:.1f}"
        if cmd is not None:
            status += f"  [{cmd.limit}]"
            if getattr(cmd, "speed_measured", None) is not None:
                status += f"  speed {cmd.speed_measured:.1f}/{cmd.speed_target:.1f}"
        fl = getattr(view, "floor", None)
        if fl is not None and fl[0] > 0.05:                  # the floor beyond the board, ahead (D54)
            status += f"  FLOOR {fl[0]:.2f}"
        _text(out, status, (int(10 * scale), int(25 * scale)), 0.55 * scale, WHITE, 1)
        if extra:
            _text(out, extra, (int(10 * scale), int(50 * scale)), 0.55 * scale, WHITE, 1)
        if view.bev is not None:
            out = _inset(out, cam, view, cmd)
    return out


def _inset(out, cam, view, cmd):
    """Small bird's-eye view in the top-right corner: markings, rays to the dashes, line, target."""
    bev = cam.bev
    if view.mask is None:
        return out
    m = np.zeros((*view.mask.shape, 3), np.uint8)
    m[view.mask > 0] = (90, 90, 90)
    car = tuple(int(v) for v in bev.to_px(0.0, bev.y_near))
    for d in view.dashes:  # a ray from the car to each dash it follows
        c, r = bev.to_px(d.cx, d.cy)
        cv2.line(m, car, (int(c), int(r)), (120, 90, 40), 1, cv2.LINE_AA)
    for d in view.dashes:
        c, r = bev.to_px(d.cx, d.cy)
        cv2.circle(m, (int(c), int(r)), 3, RED, -1)
    for d in getattr(view, "dash_blobs", None) or []:
        c, r = bev.to_px(d.cx, d.cy)
        cv2.circle(m, (int(c), int(r)), 3, GREEN, -1)
    if view.center is not None and len(view.center) >= 2:
        c, r = bev.to_px(view.center[:, 0], view.center[:, 1])
        cv2.polylines(m, [np.column_stack([c, r]).astype(np.int32)], False, YELLOW, 2)
    if cmd is not None and cmd.target is not None:
        c, r = bev.to_px(*cmd.target)
        cv2.circle(m, (int(c), int(r)), 4, GREEN, -1)
    car_c, car_r = bev.to_px(0.0, bev.y_near)
    cv2.circle(m, (int(car_c), int(car_r) - 2), 5, WHITE, -1)
    h, w = out.shape[:2]
    target_h = int(h * 0.42)
    k = target_h / m.shape[0]
    m = cv2.resize(m, (int(m.shape[1] * k), target_h), interpolation=cv2.INTER_NEAREST)
    out[5:5 + m.shape[0], w - m.shape[1] - 5:w - 5] = m
    cv2.rectangle(out, (w - m.shape[1] - 5, 5), (w - 5, 5 + m.shape[0]), WHITE, 1)
    return out
