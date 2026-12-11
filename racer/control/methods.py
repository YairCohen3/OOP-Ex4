"""Steering and speed methods compared in the control study (decision D40).

All work on the line ahead in the camera's floor coordinates (camera heights; X right,
Y forward), already moved to where the car will be when the command acts (latency), and
return a curvature (1 / radius, + = right) or a target speed (camera heights per second).
The car turns about its rear axle, `rear_axle` behind the camera.

Steering
- pursuit:  Pure Pursuit. Aim at the point of the line L ahead; the arc through it.
- stanley:  Stanley (Stanford, DARPA Grand Challenge 2005). Heading error plus
            atan(k x cross-track error / (soft + speed)), at the front axle.
- feedback: lane-keeping state feedback. Curvature of the line (feedforward) plus gains on
            the sideways offset and heading error near the car; the gains are set by a
            "settling distance" so they do not depend on speed (ℓ: k_e = 1/ℓ², k_ψ = 2ζ/ℓ).
- mpc:      sampling model-predictive control. Try a fan of steering plans (two curvatures
            in sequence, within the car's limits), drive each in a model of the car (with its
            steering lag) for a short horizon, score how far from the line it ends up and how
            well it is aligned, and take the first step of the best plan. Repeated every frame.

Speed
- limits:   the smallest of max speed, a visibility limit and a turn limit (D34).
- profile:  a speed profile along the line ahead: in every point the speed of the turn limit
            sqrt(lat_accel / curvature), a crawl where the line bends more than the car can,
            and, past the end of what is seen, as slow as the car's own tightest turn allows
            (the line may turn as sharply as that there). Then a backward pass: from each point,
            the speed from which the car can slow down to all the later ones in time
            (v² <= v_next² + 2 x decel x distance). The target is the profile at the car.
"""
from __future__ import annotations

import numpy as np


def resample(path: np.ndarray, spacing: float = 0.25) -> np.ndarray:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < spacing:
        return path
    t = np.arange(0.0, s[-1] + 1e-9, spacing)
    return np.column_stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])])


def signed_curvature(path: np.ndarray, window: int = 3) -> np.ndarray:
    """Per point of an evenly spaced path; + = turning right."""
    n = len(path)
    k = np.zeros(n)
    if n < 2 * window + 2:
        return k
    seg = np.diff(path, axis=0)
    heading = np.unwrap(np.arctan2(seg[:, 0], seg[:, 1]))
    length = np.linalg.norm(seg, axis=1)
    for i in range(window, len(seg) - window):
        k[i] = (heading[i + window] - heading[i - window]) / max(length[i - window:i + window].sum(), 1e-6)
    k[:window] = k[window]
    k[len(seg) - window:] = k[len(seg) - window - 1]
    return k


def local_fit(path: np.ndarray, at_y: float, fit_len: float = 4.0):
    """Offset x, heading (rad, + = line heads right) and curvature of the line, at the point of
    the car's axis `at_y` ahead of the camera, from a parabola x(y) through the near part.
    (The camera does not see right under the car; the near line is extended to it.)"""
    pts = path[1:] if len(path) > 2 and np.allclose(path[0], 0) else path
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    near = pts[d <= fit_len]
    if len(near) < 3:
        near = pts[:3]
    if len(near) < 2:
        return 0.0, 0.0, 0.0
    deg = 2 if len(near) >= 4 and np.ptp(near[:, 1]) > 1.0 else 1
    if np.ptp(near[:, 1]) < 0.2:                 # line going sideways: no x(y) fit
        return float(near[0, 0]), float(np.sign(near[-1, 0] - near[0, 0]) * np.pi / 2), 0.0
    c = np.polyfit(near[:, 1], near[:, 0], deg)
    x = np.polyval(c, at_y)
    dx = np.polyval(np.polyder(c), at_y)
    ddx = np.polyval(np.polyder(c, 2), at_y) if deg == 2 else 0.0
    kappa = ddx / (1 + dx * dx) ** 1.5
    return float(x), float(np.arctan(dx)), float(kappa)


# ------------------------------------------------------------------ steering
def steer_pursuit(path, v, p, target):
    tx, ty = float(target[0]), float(target[1]) + p.rear_axle
    ld = max(np.hypot(tx, ty), 1e-3)
    return 2 * np.sin(np.arctan2(tx, ty)) / ld


def steer_stanley(path, v, p):
    front = p.wheelbase - p.rear_axle                  # front axle, ahead of the camera
    e, psi, _ = local_fit(path, front)
    delta = psi + np.arctan2(p.stanley_k * e, p.stanley_soft + (v or 0.0))
    delta = float(np.clip(delta, -1.2, 1.2))
    return np.tan(delta) / p.wheelbase


def steer_feedback(path, v, p):
    e, psi, _ = local_fit(path, p.fb_at)              # near the car (the line is not seen under it)
    # feedforward: the line's curvature a little ahead (where the car will be soon)
    ahead = p.fb_preview + p.lookahead_time * (v or 0.0)
    _, _, k_ff = local_fit(path, ahead)
    ell = max(p.fb_len, 0.3)
    return k_ff + e / ell ** 2 + 2 * p.fb_zeta * np.tan(psi) / ell


class SamplingMPC:
    """A fan of two-step steering plans, scored by driving them in a model of the car."""

    def __init__(self, n: int = 11):
        self.n = n

    def __call__(self, path, v, p, kmax_left, kmax_right, kappa_now):
        ks = np.linspace(-kmax_left, kmax_right, self.n)
        k1, k2 = np.meshgrid(ks, ks, indexing="ij")
        k1, k2 = k1.ravel(), k2.ravel()
        v = max(v or 0.0, 1.0)
        dt = 0.05
        steps = max(4, int(round(p.mpc_horizon / dt)))
        switch = max(1, int(round(p.mpc_switch / dt)))
        line = resample(path, 0.25)
        if len(line) < 3:
            return None
        # model: rear axle at (0, -rear_axle) heading +Y; the curvature follows the plan with a lag
        x = np.zeros(len(k1))
        y = np.full(len(k1), -p.rear_axle)
        h = np.zeros(len(k1))
        k = np.full(len(k1), kappa_now)
        cost = np.zeros(len(k1))
        j = np.zeros(len(k1), int)
        a = min(1.0, dt / max(p.mpc_lag, 1e-3))
        lane_free = max(p.default_lane_width / 2 - p.car_half_width, 0.3)
        line_len = len(line) * 0.25
        for i in range(steps):
            goal = k1 if i < switch else k2
            k = k + (goal - k) * a
            x = x + v * dt * np.sin(h)
            y = y + v * dt * np.cos(h)
            h = h + v * dt * k
            cx, cy = x + p.rear_axle * np.sin(h), y + p.rear_axle * np.cos(h)   # camera point
            if v * dt * (i + 1) > line_len:      # beyond the known line: nothing to score
                break
            d2 = (cx[:, None] - line[None, :, 0]) ** 2 + (cy[:, None] - line[None, :, 1]) ** 2
            j = np.argmin(d2, axis=1)
            dist = np.sqrt(d2[np.arange(len(j)), j])
            cost += dist ** 2 + 50.0 * np.maximum(dist - lane_free, 0.0) ** 2
        # end: heading along the line there
        tang = line[np.minimum(j + 1, len(line) - 1)] - line[np.maximum(j - 1, 0)]
        lh = np.arctan2(tang[:, 0], tang[:, 1])
        dh = (h - lh + np.pi) % (2 * np.pi) - np.pi
        cost += p.mpc_heading * dh ** 2 * steps
        cost += p.mpc_change * ((k1 - kappa_now) / max(kmax_right, kmax_left)) ** 2 * steps
        return float(k1[int(np.argmin(cost))])


# ------------------------------------------------------------------ speed
def speed_profile(path, v, p, kmax_left, kmax_right):
    line = resample(path, 0.25)
    if len(line) < 4:
        return p.min_speed, "short line"
    k = signed_curvature(line)
    kabs = np.abs(k) + 1e-6
    v_lat = np.minimum(np.sqrt(p.lat_accel / kabs), p.max_speed)
    limit_k = np.where(k >= 0, kmax_right, kmax_left)
    v_lat = np.where(kabs > limit_k, p.min_speed, v_lat)              # sharper than the car can turn
    # past the end of what is seen the line may turn as sharply as the car can
    v_end = min(p.max_speed, np.sqrt(p.lat_accel / max(kmax_left, kmax_right)) * p.unknown_factor)
    vv = np.empty(len(line))
    nxt = v_end
    ds = 0.25
    for i in range(len(line) - 1, -1, -1):
        nxt = min(v_lat[i], np.sqrt(nxt * nxt + 2 * p.decel_rate * ds))
        vv[i] = nxt
    # the speed at the car (the first point is the car's position after the delay)
    target = float(max(vv[0], p.min_speed))
    reason = "clear" if target >= p.max_speed - 1e-6 else ("too sharp" if (kabs > limit_k).any() and target <= p.min_speed + 1e-6
                                                         else "profile")
    return target, reason
