"""The road by rules (24 Dec. 2026, Yair's rules for the image and the overlay):

1. The edge lines come first: everything else is read from them.
2. At every moment each edge line seen is either the LEFT edge or the RIGHT edge - decided, not guessed
   per line on its own: by the car's own side of it, the dashes beside it, the floor beyond it, and which
   edge it was a moment ago.
3. Only up to a set distance ahead (`reach`): nothing farther is worked out or drawn.
4. Nothing lies left of the left edge or right of the right edge: not the middle, not a dash.
5. The dashed line is between the left and the right edge; a mark outside is not a dash.

The road's middle: halfway between the two edges when both are seen; else the dashes between them; else
one edge moved half a road towards the road's side.
"""
from __future__ import annotations

import numpy as np

from .memory import move_points


def _prep(c, reach):
    """A line from its end nearest the car, cut at `reach` (straight-line distance), resampled every 0.1."""
    c = np.asarray(c, float)[:, :2]
    if len(c) < 2:
        return None
    if np.hypot(*c[-1]) < np.hypot(*c[0]):
        c = c[::-1]
    keep = np.hypot(c[:, 0], c[:, 1]) <= reach
    if keep.sum() < 2:
        return None
    # the part within reach, from the near end (a line can leave and come back: stop at the first exit)
    first_out = np.argmax(~keep) if (~keep).any() else len(c)
    c = c[:max(first_out, 2)] if keep[0] else c[keep]
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return None
    t = np.arange(0.0, s[-1] + 1e-9, 0.1)
    return np.stack([np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])], axis=1)


def _smooth(c, k=7):
    """A moving average along the line (k points, 0.1 apart): the tracer's small wiggles, multiplied by
    half a road when the line is moved sideways, made a jagged middle (24 Dec.: bends of 2000 degrees)."""
    if len(c) < k:
        return c
    pad = k // 2
    e = np.vstack([np.repeat(c[:1], pad, 0), c, np.repeat(c[-1:], pad, 0)])
    w = np.ones(k) / k
    return np.stack([np.convolve(e[:, 0], w, "valid"), np.convolve(e[:, 1], w, "valid")], axis=1)


def _even(c, step=0.2):
    """Evenly spaced along the line, points closer than 0.05 dropped first: a tight curl moved half a road
    inward folds over itself into a knot of near-identical points (24 Dec.: bends of 1000 degrees)."""
    c = np.asarray(c, float)
    if len(c) < 2:
        return c
    keep = [0]
    for i in range(1, len(c)):
        if np.linalg.norm(c[i] - c[keep[-1]]) >= 0.05:
            keep.append(i)
    c = c[keep]
    if len(c) < 2:
        return c
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    t = np.arange(0.0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])], axis=1)


def _chain(P, start=None, max_turn=0.0, init_dir=None):
    """Dashes in order along the line: from the one nearest the car (or `start`), each time the nearest not yet taken.
    max_turn > 0 (degrees): the next dash may not turn the line more than this (a dashed line bends smoothly)."""
    P = np.asarray(P, float)
    left = list(range(len(P)))
    k = int(np.argmin(np.hypot(P[:, 0], P[:, 1]))) if start is None else int(start)
    out = [k]
    left.remove(k)
    while left:
        d = np.array([np.linalg.norm(P[j] - P[out[-1]]) for j in left])
        if max_turn > 0 and (len(out) >= 2 or init_dir is not None):
            # 25 Dec. 13:16, Yair: the yellow line went on to a dash back off to the side - another stretch.
            # The first step too, when the line's way is known (27 Dec.: a step straight across the road)
            u_ = P[out[-1]] - P[out[-2]] if len(out) >= 2 else np.asarray(init_dir, float)
            v_ = np.array([P[j] - P[out[-1]] for j in left])
            cos_ = (v_ @ u_) / np.maximum(np.linalg.norm(v_, axis=1) * np.linalg.norm(u_), 1e-9)
            d = np.where(cos_ >= np.cos(np.radians(max_turn)), d, np.inf)
        if not np.isfinite(d).any():
            break
        j = left[int(np.argmin(d))]
        if d.min() > 2.5:
            break
        out.append(j)
        left.remove(j)
    return P[out]


def _frame(c):
    """Unit direction (near -> far) and right-hand normal at each point."""
    t = np.gradient(c, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return t, np.stack([t[:, 1], -t[:, 0]], axis=1)


def _side(c, t, pts):
    """For each point: + if it lies right of the line (seen along it, near -> far), - if left; and its
    distance from the line."""
    d = np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=2)
    j = np.argmin(d, axis=1)
    v = pts - c[j]
    cross = t[j, 0] * v[:, 1] - t[j, 1] * v[:, 0]       # > 0: left of the direction
    return -np.sign(cross), d[np.arange(len(pts)), j]


class Lanes:
    def __init__(self, p: dict, bev):
        self.bev = bev
        self.reach = float(p.get("lane_reach", 4.0))          # rule 3: camera heights ahead at most
        # which lines are the edges, and which is which, is decided only from what is this near (the picture
        # is sure there); a chosen edge is then followed up to `reach` - the same line, no new ones - so the
        # car has the road ahead of where it will be when a command acts (0.95 s late: Yair, 24 Dec. 20:24)
        self.pick = float(p.get("lane_pick", self.reach))
        self.half = float(p.get("lane_half", 1.8))            # half a road, until measured
        self.min_len = float(p.get("lane_min_len", 0.8))      # an edge line seen at least this long
        self.across = float(p.get("lane_across", 1.0))        # ends this close in distance: a line across the view
        self.floor_probe = float(p.get("lane_floor_probe", 0.5))
        self.smooth_dashes = bool(p.get("lane_smooth_dashes", False))
        self.dash_side = float(p.get("lane_dash_side", 99.0))        # the dashed line may start at most this far to the side
        self.dash_follow = float(p.get("lane_dash_follow", 99.0))    # ...and this near the middle of a moment ago
        self.no_floor_mid = bool(p.get("lane_no_floor_mid", False))   # rule 6: the middle never on the floor
        self.dash_turn = float(p.get("lane_dash_turn", 0.0))          # the dashed line turns at most this much from dash to dash
        self.dashes_first = bool(p.get("lane_dashes_first", False))  # the dashed line leads, the edges only without it
        # dashes this near the dashed line of a moment ago are kept even if an edge says no: in a tight turn the
        # outer edge's side test fails and the dashes were thrown away (27 Dec., white board). 0 = off
        self.dash_trust = float(p.get("lane_dash_trust", 0.0))
        # follow the dashed line from dash to dash, starting at a dash the edges agree with: round a tight
        # U-turn the next dashes are farther from the outer edge than half a road allows (27 Dec., white board)
        self.dash_chain = bool(p.get("lane_dash_chain", False))
        # the dashes gone for a moment (one dash only, blur, the near dash too close to see): keep the dashed line
        # as last seen, moved with the car, for this many frames - not a jump to a middle made from one edge
        self.dash_hold = int(p.get("lane_dash_hold", 0))
        # a dash of the middle line is about half a road from each edge: one this near an edge line (as a share of
        # half a road) is a mark beside the line, not a dash (27 Dec., white board: such a mark and a real dash made a
        # "line" across the road, and the car turned hard left on a straight). 0 = off
        self.dash_edge_gap = float(p.get("lane_dash_edge_gap", 0.0))
        self.dash_min_len = float(p.get("lane_dash_min_len", 1.0))   # ...when at least this long
        self.prev_mid = None
        self.last_dash = None                                 # the dashed line last seen (moved with the car)...
        self.dash_age = 99                                    # ...this many frames ago
        self.left = None                                      # the edges a moment ago (moved with the car)
        self.right = None
        self.age = [99, 99]

    def reset(self):
        self.left = self.right = None
        self.age = [99, 99]

    def _floor_share(self, pts, is_floor):
        """Share of these floor points that lie on the floor (off the board) in the picture."""
        pts = np.asarray(pts, float)
        col, row = self.bev.to_px(pts[:, 0], pts[:, 1])
        ok = (row >= 0) & (row < is_floor.shape[0]) & (col >= 0) & (col < is_floor.shape[1])
        if ok.sum() < 3:
            return 0.0
        return float(np.mean(is_floor[row[ok].astype(int), col[ok].astype(int)]))

    def _floor_side(self, c, n, is_floor):
        """+1: floor just beyond the line's right side, -1: its left side, 0: neither or both."""
        if is_floor is None:
            return 0
        votes = []
        for sgn in (1, -1):
            q = c + sgn * self.floor_probe * n
            col, row = self.bev.to_px(q[:, 0], q[:, 1])
            ok = (row >= 0) & (row < is_floor.shape[0]) & (col >= 0) & (col < is_floor.shape[1])
            votes.append(float(np.mean(is_floor[row[ok].astype(int), col[ok].astype(int)])) if ok.sum() >= 3 else 0.0)
        if max(votes) > 0.5 and min(votes) < 0.2:
            return 1 if votes[0] > votes[1] else -1
        return 0

    @staticmethod
    def _match(c, old):
        if old is None or len(old) < 2:
            return 99.0
        d = np.min(np.linalg.norm(c[:, None, :] - old[None, :, :], axis=2), axis=1)
        return float(np.median(d))

    def _keep_direction(self, c):
        # only for a line with both ends about as near (across the view): one that runs away from the car is
        # read from its near end, whatever came before (24 Dec. 22:30: after a U-turn the remembered right
        # edge, moved by a wrong estimate of the motion, landed on the left line - it became R, full left 6 s)
        if abs(np.hypot(*c[0]) - np.hypot(*c[-1])) > self.across:
            return c
        best = None
        for old in (self.left, self.right):
            if old is None or len(old) < 2:
                continue
            d = np.linalg.norm(c[:, None, :] - old[None, :, :], axis=2)
            m = float(np.median(np.min(d, axis=1)))
            if m < 0.5 and (best is None or m < best[0]):
                best = (m, old, np.argmin(d, axis=1))
        if best is None:
            return c
        _, old, j = best
        tc, _ = _frame(c)
        to, _ = _frame(old)
        return c[::-1].copy() if float(np.mean(np.sum(tc * to[j], axis=1))) < 0 else c

    def _dash_line(self, P_):
        """The dashed line through the dashes kept: it starts by the middle of a moment ago (moved with the car)
        and not off to the side beyond half a road (25 Dec. 01:01: with the near dash missing for a frame, the
        line started at a far dash 2 to the side - another stretch of the line, or the next road's)."""
        ok_ = np.abs(P_[:, 0]) <= self.dash_side
        if self.prev_mid is not None and len(self.prev_mid) >= 2:
            dprev_ = np.min(np.linalg.norm(P_[:, None, :] - self.prev_mid[None, :, :], axis=2), axis=1)
            ok_ &= dprev_ < self.dash_follow
        if not ok_.any():
            return None
        cand_ = np.nonzero(ok_)[0]
        start_ = cand_[int(np.argmin(np.hypot(P_[cand_, 0], P_[cand_, 1])))]
        return _chain(P_, start_, self.dash_turn)

    def update(self, curves, dashes, is_floor, motion):
        """curves: the solid lines found (floor coordinates); dashes: dash blobs (cx, cy).
        Returns dict: left, right, center, dashes (the ones kept), source."""
        for k, name in enumerate(("left", "right")):
            old = getattr(self, name)
            if old is not None and motion is not None:
                old = move_points(old, motion[0], motion[1], 0.0)
                setattr(self, name, old if np.any(old[:, 1] > 0) else None)
            self.age[k] += 1
        if self.prev_mid is not None and motion is not None:
            self.prev_mid = move_points(self.prev_mid, motion[0], motion[1], 0.0)
        if self.last_dash is not None and motion is not None:
            self.last_dash = move_points(self.last_dash, motion[0], motion[1], 0.0)
        self.dash_age += 1
        D = np.array([[d.cx, d.cy] for d in dashes], float) if dashes else np.zeros((0, 2))
        D_in = D[np.hypot(D[:, 0], D[:, 1]) <= self.reach] if len(D) else D
        cands = []
        for c0 in curves or []:
            full = _prep(c0, self.reach)
            if full is None or np.hypot(*full[0]) > self.pick:
                continue
            full = _smooth(full)
            # a line the same as an edge of a moment ago keeps that edge's direction: a line across the
            # view (the outer line round a U-turn's tip) has both ends about as near, its "near end" jumps
            # from side to side, and with it left and right (24 Dec. 20:36: the outer line became R, the
            # middle was drawn beyond it, in the last U-turn)
            full = self._keep_direction(full)
            near_ = np.hypot(full[:, 0], full[:, 1]) <= self.pick
            if near_.sum() < 2:
                continue
            c = full[near_]
            if len(c) * 0.1 < self.min_len:
                continue
            t, n = _frame(c)
            score = 0.0
            # the car is on the road: the road is on the car's side of an edge line
            car_side, car_d = _side(c, t, np.zeros((1, 2)))
            # ...weighed by how clearly: the sine of the angle between the line and the way to the car (24 Dec.
            # 23:31: the outer line pointing away to the side, the sign flipped frame by frame, memory made it R)
            j_ = int(np.argmin(np.hypot(c[:, 0], c[:, 1])))
            v_ = -c[j_] / max(np.hypot(*c[j_]), 1e-6)
            clear_ = abs(t[j_, 0] * v_[1] - t[j_, 1] * v_[0])
            score += 2.0 * clear_ * car_side[0]        # car to the right of the line: it is the LEFT edge (the surest cue
                                                        # while the car is on the road; 24 Dec. 20:36: one stray dash and the
                                                        # memory outweighed it, the outer line became R in the last U-turn)
            # where it starts: well to the left of the car, a left edge; well to the right, a right edge
            score += 1.5 * float(np.clip(-c[j_, 0] / 1.5, -1.0, 1.0))
            # the dashes beside it, half a road off, are on the road's side
            if len(D_in):
                sd, dd = _side(c, t, D_in)
                near = (dd > 0.6) & (dd < 2.8)
                if near.any():
                    score += float(np.clip(1.0 * np.sum(sd[near]), -2.0, 2.0))
            # floor beyond it: the road is on the other side
            tf, nf = _frame(full)
            fs = self._floor_side(full, nf, is_floor)      # along the whole line: its near part may not reach the border
            score += -2.5 * fs                          # floor on its right: the road is on its left - the RIGHT edge
            # which edge it was a moment ago
            ml, mr = self._match(c, self.left), self._match(c, self.right)
            if min(ml, mr) < 0.5:
                score += 1.5 if ml < mr else -1.5
            cands.append({"c": full, "t": tf, "n": nf, "score": score, "dist": float(car_d[0])})
        lefts = sorted([x for x in cands if x["score"] > 0], key=lambda x: x["dist"])
        rights = sorted([x for x in cands if x["score"] < 0], key=lambda x: x["dist"])
        L = lefts[0] if lefts else None
        R = rights[0] if rights else None
        if L is not None and R is not None:
            # a road is 2.5-5.5 wide and its left edge is left of its right edge: else keep the surer one
            sd, dd = _side(L["c"], L["t"], R["c"])
            w = float(np.median(dd))
            if not (2.5 <= w <= 5.5) or np.mean(sd > 0) < 0.7:
                if abs(L["score"]) >= abs(R["score"]):
                    R = None
                else:
                    L = None
            else:
                self.half = 0.9 * self.half + 0.1 * (w / 2)
        # rule 5: the dashes between the edges (left edge: on its right; right edge: on its left)
        keep = np.ones(len(D_in), bool)
        if len(D_in):
            if L is not None:
                sd, dd = _side(L["c"], L["t"], D_in)
                keep &= (sd > 0) & (dd < 2 * self.half + 0.5)
            if R is not None:
                sd, dd = _side(R["c"], R["t"], D_in)
                keep &= (sd < 0) & (dd < 2 * self.half + 0.5)
        if self.dash_edge_gap > 0 and len(D_in):
            for E_ in (L, R):
                if E_ is not None:
                    _, dd_ = _side(E_["c"], E_["t"], D_in)
                    keep &= dd_ >= self.dash_edge_gap * self.half
        tref_ = self.last_dash if (self.last_dash is not None and self.dash_age <= 25) else None
        if self.dash_trust > 0 and len(D_in) and tref_ is not None and len(tref_) >= 2:
            dprev = np.min(np.linalg.norm(D_in[:, None, :] - tref_[None, :, :], axis=2), axis=1)
            near_edge_ = np.zeros(len(D_in), bool)
            if self.dash_edge_gap > 0:
                for E_ in (L, R):
                    if E_ is not None:
                        _, dd_ = _side(E_["c"], E_["t"], D_in)
                        near_edge_ |= dd_ < self.dash_edge_gap * self.half
            keep |= (dprev < self.dash_trust) & ~near_edge_
        kept_idx = np.nonzero(keep)[0] if len(D_in) else np.zeros(0, int)
        # the road's middle
        center, source = None, "lanes: none"
        mids = []
        if L is not None:
            mids.append(L["c"] + self.half * L["n"])
        if R is not None:
            mids.append(R["c"] - self.half * R["n"])
        chain_said_no = False
        if self.dashes_first and self.dash_chain and len(kept_idx) >= 1:
            ok_ = np.zeros(len(D_in), bool)
            ok_[kept_idx] = True
            # near the dashed line as last seen (up to about a second ago), not a middle made from one edge;
            # following it, the line may go off to the side (a tight turn), else it starts near the car
            recent_ = self.last_dash is not None and self.dash_age <= 25
            if not recent_:
                ok_ &= np.abs(D_in[:, 0]) <= self.dash_side
            ref_ = self.last_dash if recent_ else self.prev_mid
            if ref_ is not None and len(ref_) >= 2:
                dprev_ = np.min(np.linalg.norm(D_in[:, None, :] - ref_[None, :, :], axis=2), axis=1)
                ok_ &= dprev_ < self.dash_follow
            if ok_.any():
                c_ = np.nonzero(ok_)[0]
                start_ = c_[int(np.argmin(np.hypot(D_in[c_, 0], D_in[c_, 1])))]
                dir_ = None
                if recent_ and len(self.last_dash) >= 2:
                    # the way the dashed line ran a moment ago, where it is nearest to the first dash
                    j_ = int(np.argmin(np.hypot(*(self.last_dash - D_in[start_]).T)))
                    j_ = min(j_, len(self.last_dash) - 2)
                    dir_ = self.last_dash[j_ + 1] - self.last_dash[j_]
                dc_ = _chain(D_in, start_, self.dash_turn, init_dir=dir_)
                if recent_ and len(self.last_dash) >= 2 and len(dc_) >= 2:
                    # the dashed line goes on smoothly from where it was a moment ago: stop at the first dash
                    # far off that line (it ran on straight 2 beyond its far end) - a mark, not the next dash
                    ld_ = self.last_dash
                    u_ = ld_[-1] - ld_[-2]
                    u_ = u_ / max(np.linalg.norm(u_), 1e-6)
                    ext_ = np.vstack([ld_, ld_[-1] + np.outer(np.arange(0.25, 2.01, 0.25), u_)])
                    off_ = np.min(np.linalg.norm(dc_[:, None, :] - ext_[None, :, :], axis=2), axis=1)
                    bad_ = np.nonzero(off_ > max(self.dash_follow, 1.0))[0]
                    if len(bad_):
                        dc_ = dc_[: bad_[0]]
                        chain_said_no = len(dc_) < 2
                if len(dc_) >= 2 and float(np.sum(np.hypot(*np.diff(dc_, axis=0).T))) >= self.dash_min_len:
                    center, source = dc_, "lanes: dashes"
                    taken = [int(np.argmin(np.hypot(*(D_in - q).T))) for q in dc_]
                    kept_idx = np.array(sorted(set(taken)), int)
        if center is None and self.dashes_first and len(kept_idx) >= 2 and not chain_said_no:
            # 25 Dec. 13:00, Yair: keep to the dashed line. Halfway between the edges came out 0.3-0.7 right of
            # the dashes on the straight before the first bend; the car kept right of the dashed line, turned
            # a little right, then - the dashes now seen on its left - steered sharply left just before the bend
            dc_ = self._dash_line(D_in[kept_idx])
            if dc_ is not None and len(dc_) >= 2 and \
                    float(np.sum(np.hypot(*np.diff(dc_, axis=0).T))) >= self.dash_min_len:
                center, source = dc_, "lanes: dashes"
        if center is None and self.dash_hold > 0 and self.last_dash is not None and 0 < self.dash_age <= self.dash_hold:
            ahead_ = self.last_dash[self.last_dash[:, 1] > 0.2]
            if len(ahead_) >= 2:
                center, source = ahead_, "lanes: dash memory"
        if center is not None:
            pass
        elif len(mids) == 2:
            a, b = mids
            d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
            center = 0.5 * (a + b[np.argmin(d, axis=1)])
            source = "lanes: both edges"
        elif len(kept_idx) >= 2 and not chain_said_no:
            center = self._dash_line(D_in[kept_idx])
            if center is not None and self.smooth_dashes and len(center) >= 3:
                from .centerline import smooth_curve
                center = smooth_curve(center)
            source = "lanes: dashes"
            if center is None and mids:          # no dashes that fit: one edge, not a jump to other dashes
                center = mids[0]
                source = "lanes: left edge" if L is not None else "lanes: right edge"
        elif mids:
            center = mids[0]
            source = "lanes: left edge" if L is not None else "lanes: right edge"
        elif len(kept_idx) == 1:
            center = None
        if self.no_floor_mid and center is not None and len(center) >= 2 and is_floor is not None:
            # rule 6: the road's middle is on the board, never on the floor (25 Dec. 18:35, Yair: off the board after a
            # corner, the board's outer line was taken for R and the middle drawn on the floor beside it). A middle
            # from one edge that falls on the floor was put on the wrong side: the edge is the other one
            if self._floor_share(center, is_floor) > 0.5:
                if source in ("lanes: left edge", "lanes: right edge"):
                    e_ = L if L is not None else R
                    flip_ = e_["c"] - self.half * e_["n"] if L is not None else e_["c"] + self.half * e_["n"]
                    if self._floor_share(flip_, is_floor) < 0.5:
                        center = flip_
                        if L is not None:
                            L, R, source = None, e_, "lanes: right edge"
                        else:
                            L, R, source = e_, None, "lanes: left edge"
                    else:
                        center, source = None, "lanes: none"
                else:
                    center, source = None, "lanes: none"
        if center is not None and len(center) >= 2:
            center = _even(center)
        if center is not None and len(center) >= 2:
            # the middle starts at its point nearest the car and runs on the way the road goes: the part
            # behind is dropped (a line kept in its direction may start beside or behind the car - 24 Dec.:
            # round a U-turn's tip the middle began behind on the left, and the car was steered left)
            j0 = int(np.argmin(np.hypot(center[:, 0], center[:, 1])))
            center = center[j0:]
            if len(center) < 2:
                center = None
        if center is not None:
            # rule 4: nothing left of the left edge or right of the right edge (and within reach)
            ok = np.hypot(center[:, 0], center[:, 1]) <= self.reach
            if L is not None:
                ok &= _side(L["c"], L["t"], center)[0] > 0
            if R is not None:
                ok &= _side(R["c"], R["t"], center)[0] < 0
            center = center[ok]
            if len(center) < 2:
                center, source = None, "lanes: none"
        self.prev_mid = None if center is None else np.asarray(center, float)
        if source == "lanes: dashes" and center is not None:
            self.last_dash, self.dash_age = np.asarray(center, float), 0
        if L is not None:
            self.left, self.age[0] = L["c"], 0
        elif self.age[0] > 5:
            self.left = None
        if R is not None:
            self.right, self.age[1] = R["c"], 0
        elif self.age[1] > 5:
            self.right = None
        return {"left": None if L is None else L["c"], "right": None if R is None else R["c"],
                "center": center, "dash_idx": kept_idx, "dashes_in": D_in, "source": source}
