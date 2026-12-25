"""Controller: road description -> Wheel % and Speed % (decisions D13, D34; SRS FR-3).

Everything is in real units (camera heights and seconds), so the same settings suit any
car, fast or slow; the car's own speed is measured from the camera (odometry, D34).

Path:     where in the lane to drive (planner.py, D38): the center line wherever the car can
          follow it, the wide line through turns that are too tight for it - within the lane
          minus the car's half width and a margin.
Steering: Pure Pursuit toward a point on the path, L ahead; the curvature it asks for becomes
          Wheel % through the car's tightest curvature to each side (left and right may differ).
          Those two limits are corrected while driving, from the curvature the car really drove
          (odometry: turn / distance) - so an uncalibrated or lopsided car is learned on the way.
          L = lookahead_base + lookahead_time x (measured speed): look further ahead when faster.
Delay:    the picture is a moment old (latency), and the car has been driving meanwhile, by the
          commands already sent. So the path is first moved to where the car will be when this
          command acts (replaying those commands), and steering is planned from there.
Speed:    a target speed (camera heights per second), the smallest of
          - max_speed;
          - visibility: do not reach the end of the visible line sooner than `react_time` seconds;
          - turn: sqrt(lat_accel x radius) for the tightest bend of the planned path within the
            planning distance (lookahead + plan_time x speed) - slower before tighter turns;
            and a crawl if the path needs a sharper turn than the car can make.
          A regulator turns the target into Speed %, from the measured speed. Without a speed
          measurement it holds its last output.
Lost line (FR-7.2, D29): keep going for `lost_timeout`, then crawl toward where the line was
          last seen for up to `recovery_time`, then stop.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields

import cv2
import numpy as np

from ..perception.memory import move_points
from .methods import (SamplingMPC, corner_setup, speed_profile, steer_feedback, steer_pursuit,
                      steer_stanley, resample, signed_curvature)
from .planner import curvature, plan_outer, plan_path, plan_race, plan_wide


@dataclass
class ControlParams:
    # the car (camera heights; 1 = 3.2 cm). Measured in the hardware report (D36);
    # replace with our own car's calibration (FR-13.2)
    wheelbase: float = 1.375        # 4.4 cm
    rear_axle: float = 1.125        # rear axle distance behind the camera (3.6 cm)
    max_steer_left_deg: float = 19.0    # steering angle at Wheel 0%
    max_steer_right_deg: float = 19.0   # steering angle at Wheel 100%
    car_half_width: float = 0.47    # half the car's width (1.5 cm)
    # path in the lane (D38)
    use_planner: bool = False       # measured: no better than the center line yet (D38)
    planner: str = "points"         # "points" (D38) or "wide": smooth sideways shifts (D64)
    lap_map: bool = False           # D72: lap 1 maps the road, then the race line worked out on the map
    map_steering: str = "pursuit"   # ...how the race line is followed
    map_max_speed: float = 4.5      # ...speeds on it (camera heights/s)
    map_min_speed: float = 2.5
    map_lookahead: float = 1.2
    map_lookahead_time: float = 0.25
    map_min_lap: float = 30.0       # ...no lap is shorter than this (camera heights)
    map_delay: float = 0.19         # ...the video's delay: the middle seen belongs to where the car was then
    map_step_xy: float = 0.15       # ...the most one picture may move the pose on the map (ch)
    map_step_h: float = 0.04        # ...and turn it (rad)
    map_path: str = "hybrid"         # ...racing: 'map' (the race line by the pose) or 'hybrid' (laid on the middle seen)
    map_live: float = 2.0           # ...hybrid: how far the middle seen is used (ch)
    map_recover_after: float = 1.0  # ...racing stopped this long (s): the usual controller takes over
    map_recover_drive: float = 1.5  # ...until it has driven on this long (s)
    map_latency: float = 0.05       # ...racing: the pose is already brought to now; only the wheel's own lag is left
    map_margin: float = 0.12        # ...race line: kept from the edge lines, besides half the car
    map_aim: float = 0.6            # ...share of the car's tightest turn used freely
    map_correct: float = 0.5        # ...how much of the fit of the middle seen onto the map is taken, per frame
    map_fit_ok: float = 0.6         # ...a fit worse than this (camera heights, rms) is not taken
    map_seen: float = 3.0           # ...the middle seen this far ahead is laid onto the map
    map_horizon: float = 8.0        # ...race line handed to the follower this far ahead
    outer_margin: float = 0.2       # outer planner (D71): kept from the outside edge line, besides half the car
    outer_turn: float = 0.25        # ...a turn of at least this (radians) within outer_look picks the side
    outer_look: float = 4.0
    race_margin: float = 0.15       # race planner (D71): camera heights kept from the edge lines (besides half the car)
    race_horizon: float = 8.0       # ...camera heights of the line planned
    race_aim: float = 0.6           # ...share of the car's tightest turn the plan uses freely
    race_end: float = 0.3           # ...pull of the plan's far end toward the middle (the road beyond is unknown)
    race_nfev: int = 60             # ...work per plan
    race_extend: float = 4.0        # ...camera heights the road is taken to go on turning beyond what is seen
    race_center: float = 0.05       # ...pull toward the middle where the turn does not need the room (straights)
    race_border: bool = True        # ...the board's own edge bounds the lane too (D68)
    race_unseen: float = 0.75       # ...where no edge line is seen beside the middle: this share of half a lane
    race_outside: float = 0.0       # ...pull to the outside where the middle bends more than race_outside_k (U-turns)
    race_outside_k: float = 0.25
    race_outside_k1: float = 0.0
    race_feasible: float = 0.0      # > 0: how far out each bend needs the car, from its turning circle
    race_feas_margin: float = 0.3   # ...the car's circle plus this (camera heights)
    race_feas_lead: float = 2.5     # ...out from this far before the bend    # > race_outside_k: the pull grows from 0 there to full here
    race_worst: bool = False        # ...a turn running out of the picture goes on round to a U-turn at its sharpest bend
    speed_on_path: bool = False     # speed from the planned line (D71), not the middle line
    race_speed: bool = False        # speed from the race line's need (D71): max_speed below...
    race_fast_below: float = 0.4    # ...this share of the car's tightest turn,
    race_slow_above: float = 0.85   # ...min_speed above this
    plan_from: float = 0.0          # steering "plan" (D71): the plan's bend from here along it...
    plan_len: float = 1.0           # ...over this far (camera heights)
    plan_gain: float = 0.5          # ...and this share of Pure Pursuit to its end (back onto the plan)
    wide_bend: float = 2.0          # wide planner: weight of bending at all (higher: wider through turns)
    wide_knot: float = 1.0          # wide planner: camera heights between the spline's knots
    wide_horizon: float = 14.0      # wide planner: camera heights of the line planned
    corner_setup: bool = False      # move to the outside of a sharp turn before it (D46)
    setup_share: float = 0.6        # a turn is "sharp" beyond this share of the car's tightest turn
    setup_ramp: float = 3.0         # camera heights before the turn over which to move out
    setup_release: float = 3.0      # camera heights into the turn over which to come back
    setup_side: float = 1.0         # +1 set up on the outside; negative: on the inside (D54)
    lane_margin: float = 0.3        # keep this much more away from the edge lines
    turn_reserve: float = 0.85      # plan for at most this share of the car's tightest turn
    center_weight: float = 0.5      # how strongly the path keeps to the middle where it need not leave it
    default_lane_width: float = 3.2 # when the lane width is not measured yet (~10 cm)
    # methods (D40): steering "pursuit" | "stanley" | "feedback" | "mpc"; speed "limits" | "profile"
    steering: str = "pursuit"
    speed_mode: str = "limits"
    stanley_k: float = 1.0          # Stanley: gain on the cross-track error
    stanley_soft: float = 1.0       # Stanley: softening speed (camera heights / s)
    fb_len: float = 2.5             # feedback: settling distance (camera heights)
    fb_zeta: float = 0.8            # feedback: damping
    fb_preview: float = 2.0         # feedback: where the line's curvature is read (camera heights ahead)
    fb_at: float = 1.5              # feedback: where offset and heading are read (camera heights ahead)
    mpc_horizon: float = 1.0        # MPC: seconds driven in the model
    mpc_switch: float = 0.45        # MPC: seconds of the first curvature of a plan
    mpc_lag: float = 0.09           # MPC: the steering's response time in the model
    mpc_heading: float = 2.0        # MPC: weight of ending aligned with the line
    mpc_change: float = 0.4         # MPC: weight of changing the steering
    decel_rate: float = 8.0         # profile: how fast the car slows down (camera heights / s²)
    unknown_factor: float = 1.0     # profile: speed past the end of the seen line, x the tightest-turn speed
    # steering (Pure Pursuit)
    lookahead_base: float = 2.0     # L when stopped (camera heights)
    lookahead_cross_min: float = 0.0  # > 0: the middle across the car's way - L shrinks to this (camera heights)
    lookahead_cross_deg: float = 40.0 # ...from this angle between the car and the middle (all of it at 20 more)
    lookahead_off_min: float = 0.0   # > 0: the car far beside the middle - L shrinks to this (camera heights)
    lookahead_off_from: float = 0.6  # ...from this far beside it (all of it at 0.8 more)
    bend_hold_share: float = 0.0     # > 0: a bend sharper than this share of the car's tightest turn - aim
    bend_hold_wheel: float = 35.0    # ...only while the wheel is within this of straight (% off centre)
    bend_wide: float = 0.0           # ...and aim this far toward its outside meanwhile (camera heights)
    bend_hold_near: float = 0.8      # ...no further than its start, until it is this near (camera heights)
    lookahead_time: float = 0.35    # extra L per (camera height per second) of speed: seconds
    turn_memory: bool = False       # remember the turns' order; slow before a hard turn known to be next
    mem_speed: float = 1.3          # ...to this (camera heights/s)
    mem_hard_s: float = 1.4         # ...a turn this long (s) at the wheel is a hard one (a U-turn)
    edge_safe: float = 0.0          # > 0: the band never takes the car's side nearer than this to an edge (camera heights)
    band_half_fast: float = 0.0     # > 0: the band's half width at max_speed (band_half at min_speed, between by speed)
    band_half: float = 0.0          # > 0: the road's middle as a band this wide each side: within it, only line up with it
    steer_tol_deg: float = 0.0      # > 0: the tolerance only where the road's middle turns less than this (degrees)
    steer_tol: float = 0.0          # > 0: no correction while the aim point is this near straight ahead (camera heights)
    steer_kd: float = 0.0           # > 0: damping, Wheel % per (degree/s) the aim point moves across the view
    steer_kd_max: float = 15.0      # ...at most this many Wheel %
    fast_gain: float = 1.0          # < 1: at max_speed the wheel's first fast_band % off centre counts this much
    fast_band: float = 20.0         # ...(a straight's corrections; between the bends' speed and max_speed by speed)
    wheel_rate_fast: float = 0.0     # > 0: the wheel's rate at max_speed (Wheel %/s): faster, gentler (between: by speed)
    wheel_rate: float = 400.0       # max change of Wheel %, per second
    latency: float = 0.18           # seconds from a frame being taken to its command acting (video delay)
    steer_learn: float = 0.03       # how fast the steering limits follow what the car really does
    steer_delay: float = 0.25       # seconds from a steering command to its effect in the video
    # speed targets, camera heights per second
    max_speed: float = 6.0
    min_speed: float = 2.0          # never plan slower than this while the line is seen
    react_time: float = 0.6         # seconds to reach the end of the visible line, at least
    vis_margin: float = 1.0         # ... minus this safety distance
    lat_accel: float = 8.0          # turn limit: speed^2 / radius stays below this
    plan_time: float = 1.2          # look for bends this many seconds of travel ahead (plus the lookahead)
    # speed regulator: target speed -> Speed %
    # (the measured speed is always a little late - video delay - so the regulator is gentle and
    # the throttle rises slowly; otherwise the car races ahead of its own measurement)
    speed_kp: float = 2.0           # Speed % per (camera height / s) of error
    speed_ki: float = 3.0           # Speed % per (camera height / s) per second
    slow_down_gain: float = 3.0     # when too fast, react this many times harder (the car only coasts)
    start_output: float = 30.0      # Speed % to start from before the speed is known
    accel: float = 40.0             # max increase of Speed %, per second
    accel_rate: float = 0.0         # > 0: the target speed rises at most this fast (camera heights / s^2):
                                    # speeding up gradually - out of a turn, after slowing for a bend (20 Dec.:
                                    # 40%/s took the throttle from min to max in 0.1 s when easing out ended)
    decel: float = 400.0            # max decrease of Speed %, per second
    # safety
    min_confidence: float = 0.2
    lost_timeout: float = 0.5       # seconds without a line before recovering or stopping
    recovery_time: float = 1.5      # seconds of turning back toward the line (0 = just stop)
    recovery_speed: float = 25.0    # Speed % while turning back
    recovery_margin: float = 8.0    # ... at least this much above the learned dead zone
    keep_rolling_margin: float = 3.0  # Speed % below the learned rolling level still allowed
    boost_step: float = 0.5         # recovery, car standing still: add this much Speed % per frame ...
    boost_max: float = 30.0         # ... up to this much; and halve it as soon as the car moves
    edge_guard: bool = True         # an edge line straight ahead: steer to run along it (D47)
    guard_far: float = 4.0          # from this distance (camera heights) the guard starts...
    guard_near: float = 1.5         # ...and at this one it holds full lock
    guard_speed: bool = False       # and slows down to min_speed while it holds more than half
    floor_guard: bool = True        # the floor beyond the board ahead: turn away, then stop (D54)
    floor_slow: float = 0.15        # share of floor straight ahead from which to turn away and crawl
    floor_trust_walls: bool = False # corridor: a car keeping off the walls is stopped only by floor right in front (D67)
    floor_steer: bool = True        # near the floor: turn away at full lock (off with the corridor, D67: its walls do that)
    floor_frames: int = 1           # frames in a row the floor must be seen at floor_stop before stopping (D64)
    floor_stop_any: float = 0.0     # > 0: stop for floor right in front (floor_near) or this much along the turn
    floor_gas: float = 0.0          # > 0: turning away from the floor, throttle this much above min_speed (%), not a crawl
    floor_stop: float = 0.6         # ...and at which to stop: driving off the board ends everything
    speed_open_loop: bool = False   # Speed % straight from the calibrated motor model, no regulator (D60)
    throttle_table: list = None     # [[Speed %, camera heights/s], ...] measured on the car (D61); None: ff model
    corridor_n: int = 31            # corridor steering (D67): turns tried now, from full left to full right
    corridor_goal: str = "progress" # ..."progress": get as far round the corridor as possible; "pursuit": aim at its middle
    goal_progress: float = 1.0      # ...weight of the distance got round the corridor
    goal_offset: float = 0.3        # ...of ending away from its middle
    goal_heading: float = 1.0       # ...of ending not along it
    goal_effort: float = 1.0        # ...of turning at all (calm on straights)
    fear_max: float = 5.0
    fear_memory: bool = False       # ...and the lines seen lately, out of view now (perception line_map_keep)
    fear_all_lines: bool = False    # the corridor steering fears every line seen, not only the walls           # the longest plan the corridor steering tries (camera heights)
    u_one_wall: bool = False        # a U-turn may start with only its outer edge line in view
    u_lock: bool = False            # a sharp turn: ready (out wide), then the wheel locked until inside a
                                    # straight road again (see the corridor steering, 19 Dec.)
    u_lock_at: float = 0.6          # ...locked once the bend starts this near ahead (camera heights)
    u_lock_start: float = 60.0      # ...or the road right ahead already turns this much its way (deg)
    u_lock_look: float = 1.8        # ...getting ready: aiming this far ahead along the outside edge line
    u_lock_margin: float = 0.3      # ...this far from it besides half the car (camera heights)
    u_lock_straight: float = 15.0   # ...let go once the road ahead runs within this of straight on (deg)
    u_lock_dashes: int = 2          # ...and this many dashes are seen ahead between the two edge lines
    u_lock_min: float = 1.0         # ...but not before this long (s)
    u_lock_ratio: float = 1.3       # ...only in a bend whose middle line's radius is under this times the car's
    u_lock_outer: float = 10.0      # ...the outside edge line's bend starts where it has turned this much its way (deg)
    u_lock_near: tuple = (1.5, 6.0) # ...looked for over this stretch ahead (camera heights)
    u_prep_turn: float = 0.3        # ...getting ready without the outside edge in view: turn in at most this share
    u_lock_inner: float = 0.1       # ...let go early if the inner edge line comes this near the body
    u_lock_timeout: float = 12.0    # ...and never longer (s)
    u_lock_release: str = "road"    # "road": let go only inside a road running straight on (_road_ahead_ok);
                                    # "aligned": that only if the car went out over the turn's outer line
                                    # (its turning circle too wide); else as soon as the road ahead runs
                                    # straight on from the car, or bends against the turn (turned too far)
    u_lock_over: float = 20.0       # ("aligned") the road ahead bends this many degrees against the turn: let go
    u_prep_from: float = 0.0        # > 0: getting ready for a sharp turn goes out to the outside edge only
                                    # this close to the bend (camera heights); before that, the usual way
    u_prep_fear: float = 0.0        # > 0: getting ready, the car slows for a near line only nearer than this
    u_lock_turn_max: float = 0.0    # > 0: the lock is let go when it has turned the car this far (degrees),
    u_lock_count_scale: float = 1.0 # ...counted from wheel and throttle by the car's model, times this
    u_lock_turn_min: float = 0.0    # > 0: and never before it has turned the car this far (same count)
    slow_turn_deg: float = 0.0      # > 0: the road's middle turning this much (degrees) within slow_turn_look
    slow_turn_look: float = 3.0     # ...camera heights ahead: min_speed; less turn, proportionally faster
    slow_decel: float = 0.0         # > 0: look further for bends at speed - the delay's way plus braking at this (h/s²)
    slow_turn_from: float = 0.0     # ...from this many degrees on (less: a straight road, full speed)
    bend_commit: float = 0.0        # > 0: a bend of this many degrees seen ahead: never steer the other way
    outside_return: bool = False    # out over an edge line: full lock back towards the road, slowly
    hint_learn: bool = False        # the model's motion (for remembering the road unseen) scaled by the camera's measure
    slow_turn_wall_look: float = 0.0  # > 0: the edge lines' bend within this far counts for slowing too
    bend_coast: float = 0.0         # > 0: a sharp bend coming into view while fast: throttle off this long (s)
    bend_coast_pct: float = 0.0     # ...the throttle then (Speed %)
    bend_coast_above: float = 2.0   # ..."fast": this many Speed % above min_speed's
    u_togo_keep: bool = False       # the outside line bending from its first point seen: keep counting down
    u_togo_scale: float = 1.0       # the distance counted down: the model's speed times this
    u_hug_decide: bool = False      # getting ready: out only as far as the bend needs (its radius against the car's)
    u_hug_extra: float = 0.3        # ...plus this (camera heights)
    u_hug_max: float = 0.0          # > 0: getting ready, never more than this far out from the road's middle
                                    # (camera heights) - the radius fitted to the bend's middle comes out short
                                    # (it bends inside, 0.2-0.4), and the hug was always nearly the whole half road
    u_exit_time: float = 0.0        # > 0: after the lock is let go, this long easing out: the road's middle
    u_exit_look: float = 1.5        # ...this far ahead (camera heights) followed, slowly (min_speed),
    u_exit_wheel: float = 30.0      # ...the wheel at most this far from straight (%)
    u_hold_near: float = 0.0        # deg: ...and only while the road 0.3-2.8 ahead runs at least this
                                    # far the U-turn's way from the car's heading (0 = off)
    u_hold_end: float = 0.0         # ...full lock until this many degrees (0 = u_angle)
    u_hold_calm: float = 0.6        # ...but not once the road ahead has been straight this long (s)
                                    # with the car between its two lines: a corner, not a U-turn
    u_mid_walls: float = 0.0        # the middle is cut where it comes this close to an edge line (0 = off)
    u_outer_bend: float = 0.0       # deg: a U-turn starts only if its outer edge line, seen over
    u_outer_len: float = 3.0        # ...at least this length, bends its way this much (0 = off)
    u_rest: float = 0.0             # s after a U-turn before another may start
    u_hold_lock: float = 0.0        # deg: once the car has turned this far in a U-turn, full lock its
                                    # way until u_angle (0 = off)
    u_cross: bool = False           # U-turn mode (18 Dec.): its outer edge line may be crossed
    u_k: float = 0.5                # ...the middle bending sharper than this (1/camera heights)
    u_len: float = 0.6              # ...over at least this long
    u_look: float = 6.0             # ...within this far ahead
    u_hold: float = 1.0             # ...off after this long straighter, back between the lines
    u_cross_cost: float = 3.0
    u_script: bool = False          # ...as a fixed manoeuvre: out wide, then full lock
    u_gap: float = 0.25             # ...out wide until the outside edge line is this close to the body
    u_turn_at: float = 0.6          # ...or the bend is this near (camera heights)
    u_setup: float = 0.5
    u_border: float = 1.5
    u_min_bend: float = 0.0         # ...and only where the road in view turns at least this much (deg)
    u_angle: float = 150.0          # ...on until the car has turned this far (degrees)
    u_timeout: float = 15.0         # ...or this long (seconds)           # ...never out wide with the board's border this near on that side            # ...steering out at this share of full lock       # ...the cost of crossing its outer line (the border: never)
    free_weight: float = 4.0        # "free" steering: cost per camera height of road free ahead
    free_dir: float = 0.0           # +1 clockwise board (prefer right), -1 counter-clockwise, 0 none
    free_dir_weight: float = 0.3
    free_beyond: float = 0.0        # ...and how far a third, steady turn is tried after each plan
    free_stop: float = 0.6          # ...less free road than this whichever way: stop    # ...how much: a tie-breaker, never more than a little free road
    corridor_grid: float = 0.04         # distance map step for the corridor's clearances (0: exact, slow)
    corridor_n2: int = 11           # ...and turns tried after them
    fear_first: float = 0.4         # ...the share of the distance driven with the first turn
    fear_base: float = 1.0          # ...each driven this far (camera heights)
    fear_time: float = 0.8          # ...plus this many seconds of driving
    fear_soft: float = 0.5          # ...the car's side nearer a wall than this costs
    fear_hard: float = 0.15         # ...nearer than this (a wheel on the line) is ruled out if anything else is possible
    fear_weight: float = 40.0
    wall_cross: float = 1000.0      # ...the cost of a plan that crosses an edge line (D69: finite - a hairpin may need it)
    brake_time: float = 0.0         # on a border/floor stop: this long backward at brake_pct (0: off; D69)
    brake_pct: float = 30.0
    active_brake: float = 0.0       # brake (backward pulses) when this much faster than the target, camera heights/s (D70; 0: off)
    active_brake_pct: float = 40.0  # ...Speed % backward while braking
    brake_decel: float = 6.0        # ...how fast that slows the car (camera heights/s^2), for the speed estimate
    motor_tau: float = 0.8          # s: how fast the car's speed follows the throttle (car1: 0.8)
    border_stop_hard: float = 0.0   # > 0: no turn keeps off the border within border_stop - turn hard away and stop
                                    # only if it is within this (camera heights)
    border_gas: float = 0.0         # ...the hard turn's throttle above min_speed (%)
    border_stop: float = 0.0        # stop when a known board's border is this near straight ahead (0: off; D69)
    border_hard: float = 0.25       # ...nearer the board's border than this is ruled out
    border_any_arc: bool = True     # stop only if no turn (current, full left, full right) keeps off the border (D70)
    corridor_change: float = 0.05   # ...a cost for changing the steering (calm, no back and forth)
    progress_reach: float = 1.2     # ...progress counted only this far along the road, x the distance driven (D70; 0: off)
    fear_slow: float = 0.0          # ...below this clearance (0: fear_soft)
    fear_speed: bool = True         # ...and the car slows to min_speed while the chosen turn is near a wall
    car_front: float = 0.25         # the car's front, ahead of the camera (camera heights)
    pursuit_floor: bool = False     # with the MPC: turn at least as hard as Pure Pursuit asks (D64)
    pursuit_floor_margin: float = 1.0
    mpc_track: bool = False         # MPC: also keep up with the line, point by point in time (D64)
    mpc_track_w: float = 1.0        # ...and the weight of that
    mpc_center: float = 1.0         # MPC: weight of keeping to the line inside the lane (D64)
    mpc_n: int = 11                 # MPC: steering choices per step (D61: finer steps, less twitching)
    steer_median: int = 0           # > 1: the wheel goal is the median of the last this many (one-frame spikes out)
    lock_boost_side: str = "both"   # "right"/"left": the extra throttle only turning that way - the board's U-turns
                                    # (clockwise: right; the car's tight circle, where full lock all but stops it)
    lock_boost_other: float = 0.0   # ...and this much turning the other way (25 Dec. 15:24: the left bend after
                                    # the first U-turn, near full lock left, all but stopped the car)
    lock_boost_from: float = 30.0   # the extra throttle from this far off centre (Wheel %), all of it 20 further
    lock_boost_other_from: float = 30.0  # ...the same, turning the other way (25 Dec. 15:48: the left bends after the
                                    # first U-turn, taken at wheel 10-44 in the second lap, got none of it and crawled)
    lock_boost: float = 0.0         # Speed % added at full lock (from 30% of the wheel on), against drag
    wheel_deadband: float = 0.0     # Wheel % changes smaller than this are not made (0 = off)
    wheel_tau: float = 0.0          # s: smooth the steering goal (D61: 0 = off)
    slow_wheel_free: float = 0.0    # this share of the wheel's range off centre does not slow the car (a straight's corrections)
    slow_by_wheel: bool = False     # also slow down as the steering turns: in a turn, min_speed (D60)
    fixed_speed_pct: float = 0.0    # > 0: drive at this Speed % throughout, no speed regulator (D59: first real drives)
    wheel_limit: float = 50.0       # Wheel % never further than this from 50 (D59: 50 = full lock allowed)
    floor_latch: bool = True        # a floor stop holds until G is pressed again (D59)
    reverse_escape: bool = False    # stopped before the board's border: back up, then drive away (D56; measured, off)
    reverse_pct: float = 70.0       # Speed % backward (the car backs up slowly)
    reverse_time: float = 1.5       # s backing up, at most
    escape_out_time: float = 1.5    # s driving away at full lock, at a crawl, after backing up
    escape_tries: int = 4           # then it stays stopped
    line_escape: bool = False       # D73: three-point turn before an edge line no turn avoids
    line_stop_clear: float = 0.12   # ...the chosen turn's clearance (ch) that stops the car
    line_back_time: float = 0.7     # ...s backing up with the wheel the other way
    line_out_min: float = 0.5       # ...s at full lock after it, at least
    turn_latch: bool = False        # in a turn, only a steady seen line may steer the other way (D50: measured, worse)
    turn_hold: bool = False         # keep a hard turn while the line is not well seen (D64)
    hold_from: float = 30.0         # Wheel % away from straight that counts as a hard turn
    hold_seen: float = 4.0          # a line seen at least this long (camera heights) ends the hold
    hold_time: float = 1.5          # seconds at most
    hold_near: float = 2.5          # ...and the line must start this near the car (camera heights)
    latch_frames: int = 4           # frames in a row the dashes must ask for the other way
    latch_margin: float = 5.0       # Wheel % past straight that counts as the other way
    slow_off_dashes: bool = False   # 24 Dec.: min_speed whenever the road's middle is not the dashed line itself
    memory_crawl: bool = True       # crawl (min_speed) while only a remembered line is known (D40)
    crawl_below: float = 1.0        # ...and only while its confidence is below this (1: always; D49)
    feedforward: bool = True        # Speed % from a learned model of the motor, the regulator only trims (D41)
    ff_top_speed: float = 26.0      # first guess: camera heights / s at Speed 100% (0.83 m/s, fast mode)
    ff_dead_zone: float = 12.0      # first guess: Speed % below which the car does not move
    ff_learn: float = 0.03          # how fast the motor model follows what is measured
    stall_time: float = 0.8         # seconds with no motion while wanting to move: the motor's dead zone
    stall_step: float = 1.0         # then raise the lowest Speed % used by this much, every frame
    stall_decay: float = 3.0        # Speed % per second the lowest Speed % comes down while moving

    @classmethod
    def from_dict(cls, d: dict | None) -> "ControlParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass
class Command:
    wheel: float = 50.0             # 0..100, 50 = straight, > 50 = right
    speed: float = 0.0              # 0..100, forward only
    # explanation, for the overlay and the logs
    target: tuple | None = None
    path: np.ndarray | None = None  # planned path in the lane (camera floor coordinates)
    race_need: float = 0.0          # share of the car's tightest turn the corner-hugging line needs (D71)
    setup: int = 0                  # setting up wide for a turn ahead: +1 right, -1 left (D46)
    free_blocked: bool = False      # free steering: no turn gets anywhere
    clearance: float | None = None  # corridor steering (D67): how near the chosen turn comes to a wall
    keep_off: float | None = None   # how far from an edge line the car's middle is planned to stay (overlay)
    turn_deg: float = 0.0
    limit: str = "stopped"
    speed_target: float = 0.0       # camera heights per second
    speed_measured: float | None = None


def plan_kappa(path: np.ndarray, start: float, length: float, rear_axle: float, gain: float) -> float:
    """The curvature to steer to follow a planned path (D71): the path's own bend between `start`
    and `start + length` along it from the point nearest the car, plus a pull toward it (Pure Pursuit
    on a point `length` ahead, weighted by `gain`) that brings the car back if beside it."""
    path = np.asarray(path, float)
    if len(path) < 3:
        return 0.0
    i0 = int(np.argmin(np.hypot(path[:, 0], path[:, 1])))
    q = path[i0:]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    if s[-1] < start + 0.3:
        return 0.0
    a, b = np.searchsorted(s, start), np.searchsorted(s, min(start + length, s[-1]))
    b = max(b, a + 2)
    b = min(b, len(q) - 1)
    a = min(a, b - 1)
    h1 = np.arctan2(*(q[a + 1] - q[a]))
    h2 = np.arctan2(*(q[b] - q[b - 1]))
    dh = (h2 - h1 + np.pi) % (2 * np.pi) - np.pi
    k_ff = dh / max(s[b] - s[a], 1e-3)                      # + = right
    tx, ty = q[b][0], q[b][1] + rear_axle
    ld = max(np.hypot(tx, ty), 1e-3)
    k_pp = 2 * np.sin(np.arctan2(tx, ty)) / ld
    return float(k_ff + gain * (k_pp - k_ff))


def point_at_distance(curve: np.ndarray, dist: float) -> np.ndarray:
    """First point of the curve at least `dist` from the car; the last point if none."""
    d = np.hypot(curve[:, 0], curve[:, 1])
    idx = np.nonzero(d >= dist)[0]
    return curve[idx[0]] if len(idx) else curve[-1]


def tightest_radius(curve: np.ndarray, dist: float, window: int = 5) -> float:
    """Radius of the tightest bend of the line within `dist` of the car (inf if straight).
    Curvature = change of direction per distance along the line, over `window` points."""
    near = curve[np.hypot(curve[:, 0], curve[:, 1]) <= dist]
    if len(near) < window + 2:
        near = curve[: window + 2]
    if len(near) < window + 2:
        return float("inf")
    seg = np.diff(near, axis=0)
    heading = np.unwrap(np.arctan2(seg[:, 0], seg[:, 1]))
    length = np.linalg.norm(seg, axis=1)
    dh = np.abs(heading[window:] - heading[:-window])
    ds = np.convolve(length, np.ones(window), "valid")[: len(dh)]
    k = dh / np.maximum(ds, 1e-6)
    return float(1.0 / max(k.max(), 1e-6))


def turn_ahead_deg(curve: np.ndarray, dist: float) -> float:
    """How much the line turns, relative to the car's heading, within `dist` ahead."""
    d = np.hypot(curve[:, 0], curve[:, 1])
    upto = curve[d <= dist] if (d <= dist).sum() >= 2 else curve[: max(2, min(len(curve), 5))]
    if len(upto) < 2:
        return 0.0
    tail = upto[-1] - upto[max(0, len(upto) - 4)]
    return float(abs(np.degrees(np.arctan2(tail[0], tail[1]))))


class SpeedMeter:
    """Speed from odometry: median of the last few steps, then smoothed."""

    def __init__(self, n: int = 3, smooth: float = 0.5):
        self.steps = deque(maxlen=n)
        self.smooth = smooth
        self.value: float | None = None

    def update(self, moved: float | None, dt: float) -> float | None:
        if moved is not None and dt > 0:
            self.steps.append(moved / dt)
            med = float(np.median(self.steps))
            self.value = med if self.value is None else (1 - self.smooth) * self.value + self.smooth * med
        return self.value


def _path_sane(path, mid, lane) -> bool:
    """A planned line goes on along the middle line (never back along it) and stays on the road."""
    if path is None or mid is None or len(path) < 3 or len(mid) < 2:
        return path is not None
    P, M = np.asarray(path, float)[:, :2], np.asarray(mid, float)[:, :2]
    seg = np.linalg.norm(np.diff(M, axis=0), axis=1)
    s_m = np.concatenate([[0.0], np.cumsum(seg)])
    d = np.linalg.norm(P[:, None, :] - M[None, :, :], axis=2)
    j = np.argmin(d, axis=1)
    off = d[np.arange(len(P)), j]
    along = s_m[j]
    inside = P[:, 1] > M[0, 1]                         # beyond the middle line's near end
    half = (lane or 3.7) / 2
    if np.any(off[inside] > half):                     # off the road
        return False
    a = along[inside]
    return not (len(a) > 1 and np.any(np.maximum.accumulate(a) - a > 0.6))   # back along the road


_GRID_X = (-7.0, 7.0)
_GRID_Y = (-2.5, 10.0)


def _grid_clearance(q: np.ndarray, BX: np.ndarray, BY: np.ndarray, res: float) -> np.ndarray:
    """Distance from each point (BX, BY) to the nearest of the points q, read from a distance map
    with cells of `res` camera heights. inf where there are no points q."""
    if len(q) == 0:
        return np.full(BX.shape, np.inf)
    w = int(round((_GRID_X[1] - _GRID_X[0]) / res)) + 1
    h = int(round((_GRID_Y[1] - _GRID_Y[0]) / res)) + 1
    grid = np.full((h, w), 255, np.uint8)
    qx = np.round((q[:, 0] - _GRID_X[0]) / res).astype(int)
    qy = np.round((q[:, 1] - _GRID_Y[0]) / res).astype(int)
    inside = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
    if not inside.any():
        far = np.full(BX.shape, np.inf)
        for x, y in q:                                   # all outside the map: measure directly
            far = np.minimum(far, np.hypot(BX - x, BY - y))
        return far
    grid[qy[inside], qx[inside]] = 0
    dist = cv2.distanceTransform(grid, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
    fx = (BX - _GRID_X[0]) / res
    fy = (BY - _GRID_Y[0]) / res
    ix = np.clip(np.round(fx).astype(int), 0, w - 1)
    iy = np.clip(np.round(fy).astype(int), 0, h - 1)
    out = dist[iy, ix]
    # a body point outside the map: at least as far as the map's edge, plus the way beyond it
    beyond = np.hypot(np.maximum(np.abs(fx - ix), 0), np.maximum(np.abs(fy - iy), 0)) * res
    return out + beyond


class Controller:
    def __init__(self, params: ControlParams | None = None):
        self.p = params or ControlParams()
        self.reset()

    def reset(self):
        self.other_frames = 0
        self.hold_dir, self.hold_t, self.hold_wheel = 0.0, 0.0, 50.0   # turn hold (D64)
        self.floor_frames = 0
        self.border_frames = 0
        self._v_now = None
        self._mem = None
        self._e_prev = None
        self._de = 0.0
        self.brake_left, self._was_stopped = 0.0, False
        self.escape = None                # the reverse maneuver in progress (D56)
        self.floor_stopped = False        # a floor stop, held until G (D59)
        self.escapes = 0
        self.escapes_line = 0
        self.normal_time = 0.0
        self.wheel = 50.0
        self.race_w = None                # the corner-hugging plan's last weights (D71)
        self.race_sh = None               # ...and the share of the car's turn it needs along it
        self.outer_side = 0               # the wall followed by the "outer" planner (D71)
        self.speed = 0.0                  # Speed % sent
        self._wheel_goals = deque(maxlen=9)
        self.v_ramp = None                # the target speed last used (accel_rate)
        self.v_est = 0.0                  # the car's speed, from what was sent (D70, active braking)
        self.integral = 0.0 if self.p.feedforward else self.p.start_output
        self.lost_time = 0.0
        self.last_side = 0.0
        self.meter = SpeedMeter()
        self.mpc = SamplingMPC(int(self.p.mpc_n))
        self.floor = 0.0                  # lowest Speed % that moves the car (learned)
        self.free_ahead = 9.0
        self.u_dir = 0                    # U-turn mode: +1 right, -1 left, 0 off
        self.u_kmax = 0.0
        self.u_between = False
        self.u_lock_phase = None          # the sharp turn's lock (u_lock): None, "prepare", "turn"
        self.u_lock_out = False           # ...the car went out over the turn's outer line while locked
        self.u_exit_t = 0.0               # ...easing out of it: time left (u_exit_time)
        self.u_hug = 0.0                  # ...how far out from the road's middle getting ready (u_hug_decide)
        self.u_lock_turned = 0.0          # ...degrees the lock has turned the car (by the model)
        self.bend_seen, self.bend_coast_t = False, 0.0   # slowing for a bend (bend_coast)
        self.hint_scale = getattr(self, "hint_scale", 1.0)   # learned: camera's distance / model's (kept over resets)
        self.turn_scale = getattr(self, "turn_scale", 1.0)   # ...and turn per distance
        self._last_hint = None
        self.u_radius = 9.0               # radius of the bend's middle line, fitted (camera heights)
        self.u_outer_turn = None          # how much the outside edge line bends right in front of the car (deg)
        self.u_togo = 9.0                 # distance left to the bend: seen, then counted down as the car drives
        self.u_lock_t = 0.0
        self.u_kpeak = 0.0                # sharpest bend of the road seen in this U-turn
        self.u_outer_bend = None
        self.u_since = 99.0               # s since the last U-turn ended
        self.u_phase = "setup"            # ...out to the outside edge first, then "turn"
        self.u_turned = 0.0               # ...radians turned since it began
        self.u_time = 0.0
        self.u_bend = 9.0                 # ...where the sharp bend starts ahead
        self.u_calm = 0.0             # free steering: road free ahead on the chosen turn
        self.rec_boost = 0.0              # extra Speed % while recovering, if the car stands still
        self.rec_still = 0.0
        self.moving_pct = None            # Speed % that keeps the car rolling slowly (learned, D45)
        # motor model: steady speed = gain x (Speed % - dead zone); both learned while driving
        self.ff_gain = self.p.ff_top_speed / (100.0 - self.p.ff_dead_zone)
        self.ff_zero = self.p.ff_dead_zone
        self.speed_history = deque(maxlen=12)
        self.still_time = 0.0
        # the car's tightest curvature (1 / radius) to each side; corrected while driving
        p = self.p
        self.kmax = {"left": np.tan(np.radians(p.max_steer_left_deg)) / p.wheelbase,
                     "right": np.tan(np.radians(p.max_steer_right_deg)) / p.wheelbase}
        self.kmax_nominal = dict(self.kmax)
        self.wheel_history = deque(maxlen=40)

    def _learn_steering(self, view, dt):
        """Compare the curvature the car drove (from odometry) with what the wheel position
        promised a moment ago, and nudge that side's limit toward the truth."""
        p = self.p
        moved, turned = getattr(view, "moved", None), getattr(view, "turned", None)
        lag = int(round(p.steer_delay / max(dt, 1e-3)))
        if moved is None or turned is None or moved < 0.04 or len(self.wheel_history) <= lag + 3:
            return
        recent = list(self.wheel_history)[-(lag + 4):-lag] if lag > 0 else list(self.wheel_history)[-4:]
        if max(recent) - min(recent) > 6:          # the wheel was still moving: not a clean sample
            return
        frac = (recent[-1] - 50.0) / 50.0
        if abs(frac) < 0.3:                         # too straight to learn from
            return
        side = "right" if frac > 0 else "left"
        expected = abs(frac) * self.kmax[side]
        measured = (turned / moved) * (1 if side == "right" else -1)
        if measured <= 0:
            return
        ratio = float(np.clip(measured / expected, 0.5, 1.5))
        k = self.kmax[side] * (1 + p.steer_learn * (ratio - 1))
        nominal = self.kmax_nominal[side]
        self.kmax[side] = float(np.clip(k, 0.6 * nominal, 1.5 * nominal))

    def _u_turn_update(self, mid, view, dt):
        """U-turn mode (18 Dec.): on when the middle line ahead bends sharper than u_k over at
        least u_len; off once it has been straighter than that for u_hold seconds and the car is
        between the two edge lines again."""
        p = self.p
        k_dir, sharp = 0, False
        if mid is not None and len(mid) >= 4:
            m = resample(np.asarray(mid, float)[:, :2], 0.2)
            m = m[(m[:, 1] > 0.0) & (m[:, 1] < p.u_look)]
            if p.u_mid_walls > 0 and len(m) >= 2:
                # the middle line only as far as it stays off both edge lines (18 Dec. 21:13: past
                # the end of the inner line's straight it ran over that line onto the next stretch's
                # dashes, bent 90 degrees there, and a U-turn was seen where the road went straight on)
                cut = len(m)
                for w in (getattr(view, "left_wall", None), getattr(view, "right_wall", None)):
                    if w is not None and len(w):
                        W = np.asarray(w, float)[:, :2]
                        dd = np.min(np.linalg.norm(m[:, None, :] - W[None, :, :], axis=2), axis=1)
                        hit = np.nonzero((dd < p.u_mid_walls) & (m[:, 1] > 1.0))[0]
                        if len(hit):
                            cut = min(cut, int(hit[0]))
                m = m[:cut]
            if len(m) >= 6:
                d = np.diff(m, axis=0)
                h = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
                k = np.convolve(np.diff(h) / 0.2, np.ones(3) / 3, "same")          # + = right
                over = np.abs(k) > p.u_k
                bend = abs(np.degrees(h[-1] - h[0]))          # how far the road ahead turns, in view
                if over.sum() * 0.2 >= p.u_len and bend >= p.u_min_bend:
                    sharp, k_dir = True, int(np.sign(np.sum(k[over])))
                    self.u_kpeak = float(np.mean(np.abs(k[over])))    # how sharp it bends, on average
                    self.u_bend = float(m[int(np.argmax(over)) + 1, 1])     # how far ahead it starts
                    if self.u_bend >= 1.2 and not getattr(self, "u_togo_outer", False):
                        self.u_togo = self.u_bend    # seen well: the distance left to the bend
                    # how tight the bend is: a circle fitted to the middle line where it bends
                    q = m[1:-1][over] if len(m) - 2 == len(over) else m[:len(over)][over]
                    if len(q) >= 3:
                        A_ = np.column_stack([2 * q[:, 0], 2 * q[:, 1], np.ones(len(q))])
                        b_ = (q ** 2).sum(axis=1)
                        try:
                            cx_, cy_, c_ = np.linalg.lstsq(A_, b_, rcond=None)[0]
                            r_ = float(np.sqrt(max(c_ + cx_ ** 2 + cy_ ** 2, 0.0)))
                            self.u_radius = r_ if np.isfinite(r_) else 9.0
                        except np.linalg.LinAlgError:
                            pass
        if self.u_dir:
            # how far round the car has come since the U-turn began (from its own steering and speed)
            self.u_turned += float(self._v_of(abs(self.speed))) * float(self._kappa_of(self.wheel)) * dt
            self.u_time += dt
        lw0, rw0 = getattr(view, "left_wall", None), getattr(view, "right_wall", None)
        inside = lw0 is not None and rw0 is not None and len(lw0) and len(rw0) \
            and np.asarray(lw0)[0, 0] < 0 < np.asarray(rw0)[0, 0]
        if p.u_one_wall and not inside and sharp and k_dir:
            # only the U-turn's outer edge line in view, on its own side of the car (18 Dec.: at the
            # right U-turn the inner line was out of view and U-turn mode never came on)
            ow, iw = (lw0, rw0) if k_dir > 0 else (rw0, lw0)
            inside = ow is not None and len(ow) and (iw is None or not len(iw)) \
                and -k_dir * np.asarray(ow)[0, 0] > p.car_half_width
        self.u_since += dt
        if not self.u_dir and self.u_since < p.u_rest:
            inside = False                     # just out of a U-turn: not straight into another
        self.u_outer_bend = None
        if not self.u_dir and sharp and k_dir and inside and p.u_outer_bend > 0:
            # a U-turn bends its outer edge line too (18 Dec. 21:13: coming out of a 90-degree
            # corner, the inner line ahead curved away into the next stretch of road while the outer
            # line ran on straight - a "U-turn" was seen, and full lock took the car over the line)
            ow = lw0 if k_dir > 0 else rw0
            if ow is not None and len(ow) >= 4:
                o = resample(np.asarray(ow, float)[:, :2], 0.2)
                o = o[(o[:, 1] > -0.5) & (o[:, 1] < p.u_look)]
                # only where the outer line is seen on past the place the middle starts to bend
                # (a U-turn far ahead: the outer line seen so far is still its straight run-in)
                o = o[o[:, 1] >= self.u_bend - 0.5]
                if len(o) >= 4 and o[-1, 1] >= self.u_bend + p.u_outer_len:
                    d = np.diff(o, axis=0)
                    h = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
                    self.u_outer_bend = float(np.degrees(h[-1] - h[0])) * k_dir
                    if self.u_outer_bend < p.u_outer_bend:
                        inside = False
        if sharp and k_dir and (self.u_dir or inside):
            # a U-turn starts only from inside the road, between its two edge lines (18 Dec.:
            # coming out of one U-turn over a line, a "U-turn" the other way was seen, and with
            # full lock the car drove off across the empty middle of the board)
            if not self.u_dir:
                self.u_dir, self.u_turned, self.u_time = k_dir, 0.0, 0.0
                self.u_kmax = 0.0
            self.u_kmax = max(self.u_kmax, self.u_kpeak)
            self.u_calm, self.u_between = 0.0, False
        elif self.u_dir:
            self.u_calm += dt
            lw, rw = getattr(view, "left_wall", None), getattr(view, "right_wall", None)
            between = lw is not None and rw is not None and len(lw) and len(rw) \
                and np.asarray(lw)[0, 0] < -p.car_half_width and np.asarray(rw)[0, 0] > p.car_half_width
            # off only once round (18 Dec.: it went off half way, on the U-turn's short straight
            # bottom, and the car met its outer line at the second bend)
            round_ = abs(np.degrees(self.u_turned)) >= p.u_angle
            self.u_between = bool(between)
            locked = p.u_lock and self.u_lock_phase == "turn"
            if not locked and ((self.u_calm >= p.u_hold and between and round_) or self.u_time > p.u_timeout):
                self.u_dir, self.u_since = 0, 0.0
                self.u_lock_phase = None
                self.u_phase = "setup"
                self.u_bend = 9.0

    def _free_steer(self, lines, border, v, dt, cloud=None):
        """Steering by free road (17 December 2026), for any board: every edge line seen (and
        remembered) is an obstacle, without asking which is the left one and which the right one,
        and the turn chosen is the one that drives farthest before the car's body comes near any
        line - at a corner the line ahead blocks going straight, and the road goes on where the
        free space does. The middle of the road (left and right wall, as the corridor assumes) is
        not needed: at a 90-degree corner the outer line is seen across the road, and the
        corridor took it for a side wall and turned the wrong way. Ties (a fork, an open board)
        go the way the board is driven (free_dir). Returns (curvature, clearance)."""
        p = self.p
        res = float(p.corridor_grid) if p.corridor_grid > 0 else 0.04
        pts = [resample(np.asarray(w, float)[:, :2], min(0.25, res)) if len(w) >= 2 else np.asarray(w, float)[:, :2]
               for w in lines if len(w)]
        pts = np.vstack(pts) if pts else np.zeros((0, 2))
        if cloud is not None and len(cloud):
            # remembered line points: a set of points (0.1 apart), not a line - never joined up
            pts = np.vstack([pts, np.asarray(cloud, float)[:, :2]])
        bpts = np.asarray(border, float)[:, :2] if border is not None and len(border) else np.zeros((0, 2))
        pts = self._predict(pts, v, dt) if len(pts) else pts
        bpts = self._predict(bpts, v, dt) if len(bpts) else bpts
        kl, kr = self._kplan["left"], self._kplan["right"]
        span = kl + kr
        ks = np.linspace(-kl, kr, p.corridor_n)
        k2s = np.linspace(-kl, kr, p.corridor_n2)
        vv = max(v or 0.0, 0.5)
        S = float(np.clip(p.fear_base + p.fear_time * vv, 1.5, p.fear_max))
        s1 = min(p.fear_first * S, S)
        step = 0.2
        sa = np.arange(step, s1 + 1e-9, step)
        sb = np.arange(step, max(S - s1, step) + 1e-9, step)
        n1, n2 = len(ks), len(k2s)

        def arc(x0, y0, h0, k, s):
            h = h0 + k * s
            small = np.abs(k) < 1e-5
            kc = np.where(small, 1.0, k)
            x = np.where(small, x0 + s * np.sin(h0), x0 + (np.cos(h0) - np.cos(h)) / kc)
            y = np.where(small, y0 + s * np.cos(h0), y0 + (np.sin(h) - np.sin(h0)) / kc)
            return x, y, h

        K1 = ks[:, None]
        xa, ya, ha = arc(0.0, -p.rear_axle, 0.0, K1, sa[None, :])
        xe, ye, he = xa[:, -1:], ya[:, -1:], ha[:, -1:]
        xb, yb, hb = arc(xe[:, :, None], ye[:, :, None], he[:, :, None], k2s[None, :, None], sb[None, None, :])
        X = np.concatenate([np.repeat(xa[:, None, :], n2, axis=1), xb], axis=2)
        Y = np.concatenate([np.repeat(ya[:, None, :], n2, axis=1), yb], axis=2)
        H = np.concatenate([np.repeat(ha[:, None, :], n2, axis=1), hb], axis=2)
        ns = X.shape[2]
        sh, ch = np.sin(H), np.cos(H)
        BX, BY = [], []
        for ahead in (0.3, p.rear_axle + p.car_front):
            fx, fy = X + ahead * sh, Y + ahead * ch
            for side in (-1.0, 1.0):
                BX.append(fx + side * p.car_half_width * ch)
                BY.append(fy - side * p.car_half_width * sh)
        BX = np.stack(BX, axis=-1)                                   # n1 x n2 x ns x 4
        BY = np.stack(BY, axis=-1)
        wall_s = _grid_clearance(pts, BX, BY, res).min(axis=3)       # n1 x n2 x ns
        bord_s = _grid_clearance(bpts, BX, BY, res).min(axis=3)
        blocked = (wall_s < p.fear_hard) | (bord_s < p.border_hard)
        s_all = np.concatenate([sa, s1 + sb])[:ns]
        first = np.where(blocked.any(axis=2), blocked.argmax(axis=2), ns)           # first blocked sample
        free = np.where(first < ns, s_all[np.minimum(first, ns - 1)] - step, S)     # road free ahead
        # beyond the plan: from its end, the farthest any steady turn then gets (a third leg). Two
        # plans can both be free to their end, one in the middle of the road heading into a U-turn
        # tighter than the car can turn from there, the other out wide where full lock gets round;
        # only what comes after tells them apart (the simulator's pink board, 17 December 2026)
        if p.free_beyond > 0:
            sc = np.arange(step, p.free_beyond + 1e-9, step)
            k3s = np.linspace(-kl, kr, 5)
            x3, y3, h3 = arc(X[:, :, -1][..., None, None], Y[:, :, -1][..., None, None], H[:, :, -1][..., None, None],
                             k3s[None, None, :, None], sc[None, None, None, :])            # n1 n2 n3 nc
            s3, c3 = np.sin(h3), np.cos(h3)
            B3X, B3Y = [], []
            for ahead in (0.3, p.rear_axle + p.car_front):
                fx, fy = x3 + ahead * s3, y3 + ahead * c3
                for side in (-1.0, 1.0):
                    B3X.append(fx + side * p.car_half_width * c3)
                    B3Y.append(fy - side * p.car_half_width * s3)
            B3X, B3Y = np.stack(B3X, axis=-1), np.stack(B3Y, axis=-1)
            w3 = _grid_clearance(pts, B3X, B3Y, res).min(axis=4)
            b3 = _grid_clearance(bpts, B3X, B3Y, res).min(axis=4)
            blk3 = (w3 < p.fear_hard) | (b3 < p.border_hard)
            nc = len(sc)
            f3 = np.where(blk3.any(axis=3), blk3.argmax(axis=3), nc)
            free3 = np.where(f3 < nc, sc[np.minimum(f3, nc - 1)] - step, p.free_beyond).max(axis=2)  # n1 n2
            free = free + np.where(first >= ns, free3, 0.0)
        # the nearest line along the free part only (what lies beyond a block is not driven)
        idx = np.arange(ns)[None, None, :]
        clear = np.where(idx < first[..., None], np.minimum(wall_s, bord_s), np.inf).min(axis=2)
        clear = np.where(np.isfinite(clear), clear, 0.0)
        k_now = self._kappa_of(self.wheel)
        cost = -p.free_weight * free + p.fear_weight * np.maximum(p.fear_soft - clear, 0.0) ** 2 \
            + p.goal_effort * ((K1 / span) ** 2 + (k2s[None, :] / span) ** 2) \
            + p.free_dir_weight * np.maximum(-p.free_dir * K1 / span, 0.0)
        best2 = np.argmin(cost, axis=1)
        total = cost[np.arange(n1), best2] + p.corridor_change * ((ks - k_now) / span) ** 2
        i = int(np.argmin(total))
        self.free_ahead = float(free[i, best2[i]])
        return float(ks[i]), float(clear[i, best2[i]])

    def _corridor_steer(self, walls, path, target, v, dt, border=None, outer=None, memory=None):
        """Steering in the corridor (D67): the turn toward the corridor's middle (Pure Pursuit), unless
        that drives the car's body near a wall - then the nearest turn that keeps it off the walls;
        when none does, the one that keeps farthest. Every possible turn is driven, in a model of
        the car, for a second or so; the walls are moved to where the car will be when the command
        acts. Returns (curvature, the clearance of the chosen turn)."""
        p = self.p
        res = float(p.corridor_grid)
        step_w = 0.25 if res <= 0 else min(0.25, res)          # dense enough to draw lines on the grid
        pts = [resample(np.asarray(w, float), step_w) if len(w) >= 2 else np.asarray(w, float) for w in walls]
        pts = np.vstack(pts) if pts else np.zeros((0, 2))
        nb = 0
        if border is not None and len(border):
            nb = len(border)
            pts = np.vstack([pts, np.asarray(border, float)])   # points, not a line: no resampling
        is_border = np.arange(len(pts)) >= len(pts) - nb
        if memory is not None and len(memory):
            # lines seen in the last seconds, out of view now (19 Dec.: the road's short memory) -
            # feared like the lines in view; points, not lines: no resampling
            mem = np.asarray(memory, float)[:, :2]
            if outer is not None and len(outer) >= 2:
                o = resample(np.asarray(outer, float), 0.1)
                mem = mem[np.min(np.linalg.norm(mem[:, None, :] - o[None, :, :2], axis=2), axis=1) > 0.35]
            pts = np.vstack([pts, mem])
            is_border = np.concatenate([is_border, np.zeros(len(mem), bool)])
        pts = self._predict(pts, v, dt)
        keep = (pts[:, 1] > -1.5) & (pts[:, 1] < 8.0)
        pts, is_border = pts[keep], is_border[keep]
        opts = None
        if outer is not None and len(outer) >= 2:
            # a U-turn's outer edge line (18 Dec.): crossing it is allowed, at a small cost
            opts = self._predict(resample(np.asarray(outer, float), step_w), v, dt)
            opts = opts[(opts[:, 1] > -1.5) & (opts[:, 1] < 8.0)]
        k_t = steer_pursuit(path, v, p, target)
        kl, kr = self._kplan["left"], self._kplan["right"]
        k_t = float(np.clip(k_t, -kl, kr))
        if len(pts) < 2:
            return k_t, 9.0
        ks = np.linspace(-kl, kr, p.corridor_n)
        k2s = np.linspace(-kl, kr, p.corridor_n2)
        span = kl + kr
        vv = max(v or 0.0, 0.5)
        S = float(np.clip(p.fear_base + p.fear_time * vv, 1.5, p.fear_max))
        s1 = min(p.fear_first * S, S)
        step = 0.2
        # every turn now (k1) followed by every turn after s1 (k2): a turn that starts a moment
        # later is then possible too (straight on, then full lock into a corner)
        sa = np.arange(step, s1 + 1e-9, step)
        sb = np.arange(step, max(S - s1, step) + 1e-9, step)
        n1, n2 = len(ks), len(k2s)

        def arc(x0, y0, h0, k, s):
            """Rear-axle poses along arcs of curvature k (broadcast) from (x0, y0, h0)."""
            h = h0 + k * s
            small = np.abs(k) < 1e-5
            kc = np.where(small, 1.0, k)
            x = np.where(small, x0 + s * np.sin(h0), x0 + (np.cos(h0) - np.cos(h)) / kc)
            y = np.where(small, y0 + s * np.cos(h0), y0 + (np.sin(h) - np.sin(h0)) / kc)
            return x, y, h

        K1 = ks[:, None]
        xa, ya, ha = arc(0.0, -p.rear_axle, 0.0, K1, sa[None, :])                  # n1 x na
        xe, ye, he = xa[:, -1:], ya[:, -1:], ha[:, -1:]
        xb, yb, hb = arc(xe[:, :, None], ye[:, :, None], he[:, :, None],
                         k2s[None, :, None], sb[None, None, :])                       # n1 x n2 x nb
        X = np.concatenate([np.repeat(xa[:, None, :], n2, axis=1), xb], axis=2)
        Y = np.concatenate([np.repeat(ya[:, None, :], n2, axis=1), yb], axis=2)
        H = np.concatenate([np.repeat(ha[:, None, :], n2, axis=1), hb], axis=2)
        sh, ch = np.sin(H), np.cos(H)
        BX, BY = [], []
        for ahead in (0.3, p.rear_axle + p.car_front):          # middle of the car, and its front
            fx, fy = X + ahead * sh, Y + ahead * ch
            for side in (-1.0, 1.0):
                BX.append(fx + side * p.car_half_width * ch)
                BY.append(fy - side * p.car_half_width * sh)
        BX = np.stack(BX, axis=-1).reshape(n1, n2, -1)
        BY = np.stack(BY, axis=-1).reshape(n1, n2, -1)
        if res > 0:
            # a distance map of the floor around the car, made once per frame, read at every body
            # point of every plan: the same answer as measuring to every point (to within the
            # grid's step), at a small part of the cost - the car's laptop ran at 7 frames a
            # second while driving, with this function the largest part of each frame
            wall_c = _grid_clearance(pts[~is_border], BX, BY, res).min(axis=2)
            bord_c = _grid_clearance(pts[is_border], BX, BY, res).min(axis=2)
        else:
            wall_c = np.full((n1, n2), np.inf)                    # nearest edge line
            bord_c = np.full((n1, n2), np.inf)                    # nearest point of the board's border
            for j in range(0, len(pts), 64):                      # in chunks: n1 x n2 x points x chunk
                q = pts[j:j + 64]
                d = np.sqrt((BX[..., None] - q[None, None, None, :, 0]) ** 2 + (BY[..., None] - q[None, None, None, :, 1]) ** 2)
                dm = d.min(axis=2)                                # n1 x n2 x chunk
                qb = is_border[j:j + 64]
                if (~qb).any():
                    wall_c = np.minimum(wall_c, dm[..., ~qb].min(axis=2))
                if qb.any():
                    bord_c = np.minimum(bord_c, dm[..., qb].min(axis=2))
        clear12 = np.minimum(wall_c, bord_c)
        k_now = self._kappa_of(self.wheel)
        # the edge lines are feared; crossing one costs a lot but is possible (leaving the lane is
        # forgiven if the car comes back) - where no turn of the car stays inside, say a hairpin
        # tighter than its tightest turn. The board's border is never crossed (D69)
        fear12 = p.fear_weight * np.maximum(p.fear_soft - clear12, 0.0) ** 2 \
            + np.where(wall_c < p.fear_hard, p.wall_cross * (1.0 + p.fear_hard - wall_c), 0.0) \
            + np.where(bord_c < p.border_hard, 1000.0 * (p.border_hard - bord_c + 0.01), 0.0)
        if opts is not None and len(opts):
            out_c = _grid_clearance(opts, BX, BY, res if res > 0 else 0.04).min(axis=2)
            fear12 = fear12 + np.where(out_c < p.fear_hard, p.u_cross_cost, 0.0)
        if p.corridor_goal == "progress" and path is not None and len(path) >= 3:
            # how far round the corridor each plan gets (its end, projected on the middle line),
            # how far from the middle it ends and how well it heads along it there: a plan that
            # cuts in early and then cannot turn tightly enough does not get as far as one that
            # keeps out and turns later (D67)
            line = resample(path, 0.2)
            seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
            sl = np.concatenate([[0.0], np.cumsum(seg)])
            ex = X[:, :, -1] + p.rear_axle * np.sin(H[:, :, -1])
            ey = Y[:, :, -1] + p.rear_axle * np.cos(H[:, :, -1])
            d2 = (ex[..., None] - line[None, None, :, 0]) ** 2 + (ey[..., None] - line[None, None, :, 1]) ** 2
            if p.progress_reach > 0:
                # D70: no credit for "progress" the plan did not drive. In a U-turn the road's far leg
                # lies one road width beside the near one; the nearest point of the middle line to a
                # plan that cuts across is on the far leg, far round the road - and cutting across
                # (over the edge lines, into the next lane) looked like the best plan
                reach = float(np.hypot(*line[0])) + p.progress_reach * S + 0.5
                d2 = np.where(sl[None, None, :] <= reach, d2, np.inf)
            j = np.argmin(d2, axis=2)
            off = np.sqrt(np.take_along_axis(d2, j[..., None], axis=2)[..., 0])
            tang = line[np.minimum(j + 1, len(line) - 1)] - line[np.maximum(j - 1, 0)]
            lh = np.arctan2(tang[..., 0], tang[..., 1])
            dh = (H[:, :, -1] - lh + np.pi) % (2 * np.pi) - np.pi
            goal12 = -p.goal_progress * sl[j] + p.goal_offset * off ** 2 + p.goal_heading * dh ** 2 \
                + p.goal_effort * ((K1 / span) ** 2 + (k2s[None, :] / span) ** 2)
            total12 = goal12 + fear12
            best2 = np.argmin(total12, axis=1)
            cost = total12[np.arange(n1), best2] + p.corridor_change * ((ks - k_now) / span) ** 2
            clear = clear12[np.arange(n1), best2]
        else:
            clear = clear12.max(axis=1)                            # with the best turn after it
            cost = ((ks - k_t) / span) ** 2 + p.fear_weight * np.maximum(p.fear_soft - clear, 0.0) ** 2 \
                + 1000.0 * (clear < p.fear_hard) * (p.fear_hard - clear + 0.01) \
                + p.corridor_change * ((ks - k_now) / span) ** 2
        i = int(np.argmin(cost))
        return float(ks[i]), float(clear[i])

    def _predict(self, pts: np.ndarray, v: float | None, dt: float) -> np.ndarray:
        """Floor points as they will be seen from where the car is when the command acts:
        replay the commands sent during the last `latency` seconds."""
        n = int(round(self.p.latency / max(dt, 1e-3)))
        if n <= 0 or not v or not self.wheel_history:
            return pts
        for w in list(self.wheel_history)[-n:]:
            frac = (w - 50.0) / 50.0
            k = frac * self.kmax["right" if frac >= 0 else "left"]
            d = v * dt
            pts = move_points(pts, d, d * k, self.p.rear_axle)
        return pts

    def _feedforward(self, v_target: float, v_meas) -> float:
        """Speed % expected to hold v_target, from the motor model; learn the model from steady
        driving (the same Speed % for a while, and a measured speed)."""
        p = self.p
        hist = self.speed_history
        if v_meas is not None and v_meas > 0.5 and len(hist) == hist.maxlen and np.ptp(hist) < 4.0:
            u = float(np.mean(hist))
            if u > self.ff_zero + 2:
                gain_now = v_meas / (u - self.ff_zero)
                self.ff_gain += p.ff_learn * (np.clip(gain_now, 0.3 * self.ff_gain, 3 * self.ff_gain) - self.ff_gain)
                zero_now = u - v_meas / self.ff_gain
                self.ff_zero += 0.5 * p.ff_learn * (np.clip(zero_now, 0.0, 40.0) - self.ff_zero)
        if v_target <= 0:
            return 0.0
        if p.throttle_table:                             # measured on the car (D61)
            t = np.asarray(p.throttle_table, float)
            return float(np.interp(v_target, t[:, 1], t[:, 0]))
        return float(np.clip(self.ff_zero + v_target / max(self.ff_gain, 1e-3), 0.0, 100.0))

    def _v_of(self, pct: float) -> float:
        """The speed a Speed % gives, by the measured table or the motor model (D61)."""
        p = self.p
        if p.throttle_table:
            t = np.asarray(p.throttle_table, float)
            return float(np.interp(pct, t[:, 0], t[:, 1]))
        return max(0.0, (pct - self.ff_zero) * self.ff_gain)

    def _no_stall(self, speed_goal: float, v_target: float, v_meas, dt: float, still=None) -> float:
        """Below some Speed % the motor does not turn at all (dead zone; more in a full-lock turn).
        If the car stands still while it should move, raise the lowest Speed % used until it moves
        (learned, slowly lowered again while it moves). Standing still is seen from the odometry,
        or, without a line, from the whole picture not changing."""
        p = self.p
        stopped = still if still is not None else (v_meas is None or v_meas < 0.05)
        if v_meas is not None and v_meas >= 0.05:      # moving, however slowly: not stalled
            stopped = False
        if v_target > 0.3 and stopped and speed_goal > 0:
            self.still_time += dt
            if self.still_time > p.stall_time:
                self.floor = min(self.floor + p.stall_step, 70.0)
        else:
            self.still_time = 0.0
            if v_meas is not None and v_meas > 0.5:
                self.floor = max(0.0, self.floor - p.stall_decay * dt)
        return max(speed_goal, self.floor) if v_target > 0.3 else speed_goal

    def _escape(self, fl, dt, turn, cmd):
        """The reverse maneuver (D56), once the car has stopped before the board's border: back up
        with the wheels turned the other way (the nose swings away from the border), then drive off at
        full lock away from it, at a crawl. If the border is close ahead again, it starts over."""
        p, e = self.p, self.escape
        e["t"] += dt
        away = e["away"]
        ahead = fl[0] if fl is not None else 0.0
        if e["phase"] == "stop":
            cmd.limit = "escape: stop"
            if e["t"] > 0.4:
                e["phase"], e["t"] = "back", 0.0
            return self.wheel, 0.0
        if e["phase"] == "back":
            cmd.limit = "escape: back"
            if e["t"] > e.get("back", p.reverse_time) or (not e.get("line") and e["t"] > 0.6 and ahead < p.floor_slow):
                e["phase"], e["t"] = "out", 0.0
                self.speed = 0.0
            return 50.0 - 50.0 * away, -p.reverse_pct
        cmd.limit = "escape: out"                                    # driving away
        if e.get("line"):
            # after a three-point turn's backing up: on at full lock, at a crawl, until the turn
            # chosen ahead keeps off the lines again (the usual steering then takes over)
            if e["t"] > p.line_out_min and (cmd.clearance is None or cmd.clearance > p.line_stop_clear + 0.2):
                self.escape = None
            elif e["t"] > p.escape_out_time:
                self.escape = None
            crawl = max(self.moving_pct or 0.0, self.ff_zero + p.recovery_margin)
            return 50.0 + 50.0 * away, crawl
        if ahead >= p.floor_stop:                                    # the border again: start over
            self.escape = None
            return self.wheel, 0.0
        if e["t"] > p.escape_out_time and ahead < p.floor_slow:
            self.escape = None
        crawl = max(self.moving_pct or 0.0, self.ff_zero + p.recovery_margin)
        return 50.0 + 50.0 * away, crawl

    def motion_hint(self, dt: float):
        """How far the car moved and turned over the last frame, by its own model (D48): the
        speed measured last, and the curvature of the Wheel % it was given. For the line memory
        while the dashes are out of view and the odometry has nothing to measure: in a tight
        turn the steering goes on changing after the last measurement, and the turn it makes then
        is the one that matters. None until a speed was measured."""
        v = self.meter.value
        if self.p.speed_open_loop:                  # the throttle's speed, not the camera's (D63)
            v = self._v_of(self.speed) if self.speed > 0 else 0.0
        if v is None or dt <= 0 or self.escape is not None or self.speed < 0:
            self._last_hint = None
            return None
        d = v * dt
        self._last_hint = (d, d * self._kappa_of(self.wheel))     # the model's own, for calibrating it
        if self.p.hint_learn:
            # scaled by what the camera measured while it could (19 Dec. 23:44: the real car ran half the
            # model's speed and turned 1.2 times its turn - the road remembered through a turn drifted)
            return d * self.hint_scale, d * self.hint_scale * self._kappa_of(self.wheel) * self.turn_scale
        return d, d * self._kappa_of(self.wheel)

    def _road_ahead_ok(self, view, near_turn) -> bool:
        """The lock of a sharp turn may be let go (u_lock): the car is inside a road - between two
        edge lines seen now (not remembered, not guessed), the dashed line ahead of it between
        them - and that road runs straight on from the car."""
        p = self.p
        if near_turn is None or abs(near_turn) >= p.u_lock_straight:
            return False
        lw, rw = getattr(view, "left_wall", None), getattr(view, "right_wall", None)
        if lw is None or rw is None or not len(lw) or not len(rw):
            return False
        fresh = getattr(view, "wall_fresh", (True, True))
        if not (fresh[0] and fresh[1]) or getattr(view, "inferred", []):
            return False
        L, R = np.asarray(lw, float)[:, :2], np.asarray(rw, float)[:, :2]
        def x_at(w, y):
            k = int(np.argmin(np.abs(w[:, 1] - y)))
            return w[k, 0] if abs(w[k, 1] - y) < 0.5 else None
        y0 = max(L[:, 1].min(), R[:, 1].min(), 0.0)
        xl, xr = x_at(L, y0), x_at(R, y0)
        if xl is None or xr is None or not (xl < -0.5 * p.car_half_width and xr > 0.5 * p.car_half_width):
            return False
        n = 0
        for b in getattr(view, "dash_blobs", None) or []:
            if 0.3 < b.cy < 4.5:
                a, c = x_at(L, b.cy), x_at(R, b.cy)
                if a is not None and c is not None and a < b.cx < c:
                    n += 1
        return n >= p.u_lock_dashes

    @property
    def _kplan(self) -> dict:
        """The tightest curvature the car is asked for: full lock is never asked if wheel_limit is
        under 50 (18 Dec.: at full lock the servo pushes on the steering's end stop and the front
        wheels scrub - the loud strain heard in every U-turn, at 11.5% throttle enough to stall)."""
        f = min(self.p.wheel_limit, 50.0) / 50.0
        return {"left": self.kmax["left"] * f, "right": self.kmax["right"] * f}

    def _kappa_of(self, wheel: float) -> float:
        frac = (wheel - 50.0) / 50.0
        return frac * self.kmax["right" if frac >= 0 else "left"]

    def _wheel_for(self, kappa: float) -> float:
        side = "right" if kappa >= 0 else "left"
        return 50.0 + 50.0 * float(np.clip(kappa / self.kmax[side], -1, 1))

    def _speed_target(self, view, curve, L, v_meas):
        p = self.p
        horizon = L + p.plan_time * (v_meas or p.min_speed)
        turn = turn_ahead_deg(curve, horizon)
        # visibility: the end of the visible line should be at least react_time away
        v_vis = max(view.visible_length - p.vis_margin, 0.0) / max(p.react_time, 1e-3)
        # turn: the tightest bend within the planning distance
        radius = tightest_radius(curve, horizon)
        v_turn = np.sqrt(p.lat_accel * radius)
        v = min(p.max_speed, v_vis, v_turn)
        limit = "clear" if v >= p.max_speed - 1e-6 else ("visibility" if v_vis < v_turn else "turn")
        # sharper than the car can turn at all: crawl through it
        if radius < 1.0 / max(self._kplan["left"], self._kplan["right"]):
            v, limit = p.min_speed, "too sharp"
        return max(v, p.min_speed), limit, turn

    def step(self, view, dt: float, enabled: bool = True) -> Command:
        p = self.p
        cmd = Command()
        v_meas = self.meter.update(getattr(view, "moved", None) if view is not None else None, dt)
        if p.hint_learn and view is not None and getattr(self, "_last_hint", None) is not None:
            # the camera's measure of the last step (the dashes' motion) against the model's: learn the ratio
            mv, tn = getattr(view, "moved", None), getattr(view, "turned", None)
            d0, t0 = self._last_hint
            if mv is not None and d0 > 0.02 and 0.01 < mv < 3.0 * d0:
                self.hint_scale = float(np.clip(0.95 * self.hint_scale + 0.05 * (mv / d0), 0.3, 2.0))
                if tn is not None and abs(t0) > 0.01 and np.sign(tn) == np.sign(t0):
                    r_ = abs(tn) / (abs(t0) * max(mv / d0, 1e-3))
                    self.turn_scale = float(np.clip(0.95 * self.turn_scale + 0.05 * r_, 0.5, 2.0))
        if p.speed_open_loop and self.speed > 0:
            # the camera's speed is not trusted on the real board: plan with the speed the throttle
            # gives (D61; with v_meas wrong the plan looked too short and missed the turn ahead)
            v_meas = max(self._v_of(self.speed), 0.3)
        cmd.speed_measured = v_meas
        self._v_now = v_meas
        has_line = view is not None and view.center is not None and len(view.center) >= 2 \
            and view.confidence >= p.min_confidence
        free_lines = p.steering == "free" and view is not None and (
            bool(getattr(view, "lines", None)) or bool(getattr(view, "walls", None))
            or (getattr(view, "line_map", None) is not None and len(view.line_map) > 0))
        if free_lines and not has_line:
            # free steering needs no middle line: the lines themselves are the road's shape. A
            # straight stub stands for the middle line where the rest of the controller asks for one
            view.center = np.array([[0.0, 0.5], [0.0, 3.0]])
            view.confidence = max(getattr(view, "confidence", 0.0), p.min_confidence)
            has_line = True

        self._learn_steering(view, dt) if view is not None else None
        if has_line:
            self.lost_time = 0.0
            self.rec_boost = self.rec_still = 0.0
            curve = view.center
            # where in the lane to drive
            if p.use_planner:
                cw = getattr(view, "corridor_width", None)
                if cw and 2.0 < cw < 6.0:
                    # the width between the two edge lines, as the corridor measures it: the dashes'
                    # estimate said 4.8 for a 3.4 road, and the race line, built from the right edge
                    # line by half that, ran 0.7 left of the real middle on every straight (18 Dec.)
                    lane = cw
                else:
                    lane = view.road_width if (getattr(view, "road_width", None) and 2.0 < view.road_width < 6.0) \
                        else p.default_lane_width
                band = max(0.0, lane / 2 - p.car_half_width - p.lane_margin)
                if p.planner == "outer":
                    # along the outside of the turn (D71)
                    path, self.outer_side = plan_outer(
                        curve, getattr(view, "left_wall", None), getattr(view, "right_wall", None), lane,
                        p.car_half_width, p.outer_margin, self.outer_side, p.outer_turn, p.outer_look)
                elif p.planner == "race":
                    # the corner-hugging line (D71), between the edge lines the corridor sees
                    path, self.race_w, race_sh = plan_race(
                        curve, getattr(view, "left_wall", None), getattr(view, "right_wall", None), lane,
                        p.car_half_width, p.race_margin, self._kplan["left"], self._kplan["right"],
                        horizon=p.race_horizon, aim=p.race_aim, end_center=p.race_end, warm=self.race_w,
                        max_nfev=p.race_nfev, extend=p.race_extend, middle=p.race_center,
                        walls=list(getattr(view, "walls", None) or []) + ([view.border] if p.race_border and
                              getattr(view, "border", None) is not None and len(view.border) else []),
                        unseen=p.race_unseen, outside=p.race_outside, outside_k=p.race_outside_k,
                        outside_k1=p.race_outside_k1, feasible=p.race_feasible,
                        feas_margin=p.race_feas_margin, feas_lead=p.race_feas_lead,
                        cloud=getattr(view, "line_map", None), worst=p.race_worst)
                    cmd.race_need = float(race_sh[:, 1].max()) if len(race_sh) else 0.0
                    self.race_sh = race_sh
                    if not _path_sane(path, curve, lane):
                        # the optimizer's line folds back on itself or leaves the road: follow the
                        # middle instead. On the real pink board (18 December) a race line looped
                        # back at a corner, the car steered full left after its first part, off the board
                        path, self.race_w = curve, None
                        cmd.limit = "race line rejected"
                elif p.planner == "wide":
                    # the widest line through turns tighter than the car can turn (D64)
                    path = plan_wide(curve, band, p.turn_reserve * self._kplan["left"],
                                     p.turn_reserve * self._kplan["right"], center_weight=p.center_weight,
                                     bend_weight=p.wide_bend, knot=p.wide_knot, horizon=p.wide_horizon,
                                     end_heading=0.0)
                else:
                    path = plan_path(curve, band, p.turn_reserve * self._kplan["left"],
                                     p.turn_reserve * self._kplan["right"], center_weight=p.center_weight)
            elif p.corner_setup:
                # set up wide for a sharp turn ahead (D46): move to the outside before it
                cw = getattr(view, "corridor_width", None)
                if cw and 2.0 < cw < 6.0:
                    # the width between the two edge lines, as the corridor measures it: the dashes'
                    # estimate said 4.8 for a 3.4 road, and the race line, built from the right edge
                    # line by half that, ran 0.7 left of the real middle on every straight (18 Dec.)
                    lane = cw
                else:
                    lane = view.road_width if (getattr(view, "road_width", None) and 2.0 < view.road_width < 6.0) \
                        else p.default_lane_width
                band = max(0.0, lane / 2 - p.car_half_width - p.lane_margin)
                shifted, cmd.setup = corner_setup(curve, band, self.kmax["left"], self.kmax["right"],
                                                  p.setup_share, p.setup_ramp, p.setup_release,
                                                  side=p.setup_side)
                path = np.vstack([[0.0, 0.0], shifted])
            else:
                c_band = np.asarray(curve, float)
                band_ = p.band_half
                if p.band_half_fast > 0 and self._v_now is not None and p.max_speed > p.min_speed:
                    # the band widens with speed (25 Dec. 20:36, Yair: the width to match the speed): band_half at the
                    # bends' speed, band_half_fast at the straights' top speed, between by speed
                    f_ = float(np.clip((self._v_now - p.min_speed) / (p.max_speed - p.min_speed), 0.0, 1.0))
                    band_ = p.band_half + (p.band_half_fast - p.band_half) * f_
                if band_ > 0 and len(c_band) >= 2:
                    # a thick yellow line (25 Dec. 17:12, Yair): the car need not be on its middle, only within it and
                    # lined up with it - so the line is moved over to the car by up to band_half (across), and the
                    # car is steered to run along it; no correction for where in the band it is, only for its heading
                    # and for any part of the offset beyond the band
                    x1_, y1_ = c_band[0, 0], c_band[0, 1]
                    j_ = min(len(c_band) - 1, 3)
                    dy_ = c_band[j_, 1] - y1_
                    if dy_ > 0.1:
                        x0_ = x1_ - (c_band[j_, 0] - x1_) / dy_ * y1_     # the line carried back to beside the car
                        c_band = c_band.copy()
                        shift_ = float(np.clip(x0_, -band_, band_))
                        if p.edge_safe > 0:
                            # a safety margin from the edges (25 Dec. 22:33, Yair): the line the car runs along stays at
                            # least edge_safe inside each edge seen (the middle +- half a road less the margin otherwise)
                            def at_car_(w_):
                                if w_ is None or len(w_) < 2:
                                    return None
                                w_ = np.asarray(w_, float)
                                k_ = min(len(w_) - 1, 3)
                                d_ = w_[k_, 1] - w_[0, 1]
                                return None if d_ <= 0.1 else float(w_[0, 0] - (w_[k_, 0] - w_[0, 0]) / d_ * w_[0, 1])
                            xl_ = at_car_(getattr(view, "left_wall", None))
                            xr_ = at_car_(getattr(view, "right_wall", None))
                            half_ = p.default_lane_width / 2.0
                            m_ = p.car_half_width + p.edge_safe              # the car's side keeps edge_safe off the edge
                            lo_ = xl_ + m_ if xl_ is not None else x0_ - (half_ - m_)
                            hi_ = xr_ - m_ if xr_ is not None else x0_ + (half_ - m_)
                            new_ = x0_ - shift_
                            new_ = float(np.clip(new_, lo_, hi_)) if lo_ <= hi_ else 0.5 * (lo_ + hi_)
                            shift_ = x0_ - new_
                            try:
                                view.edge_safe = p.edge_safe          # drawn in blue on the overlay
                            except Exception:
                                pass
                        c_band[:, 0] -= shift_
                path = np.vstack([[0.0, 0.0], c_band])
            cmd.path = path
            path = self._predict(path, v_meas, dt)
            L = p.lookahead_base + p.lookahead_time * (v_meas or 0.0)
            if p.lookahead_cross_min > 0 and len(curve) >= 2 and \
                    str(getattr(view, "source", "")).endswith(" edge"):     # the middle from one edge only
                # the road's middle running across the car's way (pointed at the edge, out of a U-turn): aim near.
                # A far point on a middle that turns off to the side only asks a part of the wheel, and the car
                # rode along the edge (25 Dec. 13:29, Yair: out of the first U-turn, on the left edge for 4 s)
                c0_ = np.asarray(curve, float)
                k_ = min(len(c0_) - 1, 5)
                ang_ = abs(np.degrees(np.arctan2(c0_[k_, 0] - c0_[0, 0], c0_[k_, 1] - c0_[0, 1])))
                share_ = float(np.clip((ang_ - p.lookahead_cross_deg) / 20.0, 0.0, 1.0))
                L = L - (L - min(L, p.lookahead_cross_min)) * share_
            if p.lookahead_off_min > 0 and len(curve) >= 2:
                # far beside the middle, aim nearer: a far point (and the turn already on its way, the 0.95 s
                # delay) asks only a gentle turn, and the car rode along the edge, 2 to the side of the middle,
                # for 3 s out of the first U-turn (25 Dec. 13:46, Yair: a compromise - sharp only when far off)
                c0_ = np.asarray(curve, float)
                # all of it to one side: a middle that comes back across (into a bend the other way) is not "far
                # off" (13:10 run, the left bend: near dashes 1.9 right, the far ones 0.8 - the turn was left)
                off_ = float(np.min(np.abs(c0_[:, 0]))) if (np.all(c0_[:, 0] > 0) or np.all(c0_[:, 0] < 0)) else 0.0
                share_ = float(np.clip((off_ - p.lookahead_off_from) / 0.8, 0.0, 1.0))
                L = L - (L - min(L, p.lookahead_off_min)) * share_
            if p.bend_hold_share > 0 and len(path) >= 4 and abs(self.wheel - 50.0) < p.bend_hold_wheel:
                # (not once turning into it: then the bend is here, and the next part of it is no reason to let go)
                # a bend tighter than the car can turn (a U-turn): aim no further than its start, so the
                # car keeps on the road's middle up to it and only then turns - full lock from the middle.
                # Aimed into it from afar, the car turned early, cut to the inside edge, and from there
                # could not get round (25 Dec. 14:24, Yair; the simulator, 14:43: the U-turns' exits)
                pp_ = resample(np.asarray(path, float), 0.2)
                if len(pp_) >= 6:
                    k_ = signed_curvature(pp_, window=3)
                    kmax_ = np.where(k_ >= 0, self.kmax["right"], self.kmax["left"])
                    tight_ = np.nonzero(np.abs(k_) > p.bend_hold_share * kmax_)[0]
                    # the middle's own start bending already: in the bend (the line from the car to where the
                    # middle starts, through the camera's blind zone, is straight whatever the road does)
                    s_mid0_ = float(np.hypot(*np.asarray(path[1], float))) if len(path) > 1 else 0.0
                    if len(tight_) and 0.2 * int(tight_[0]) <= s_mid0_ + 0.4:
                        tight_ = tight_[:0]
                    if len(tight_):
                        s_bend = 0.2 * int(tight_[0])
                        if s_bend > p.bend_hold_near:
                            L = min(L, max(s_bend, p.bend_hold_near))
                            hold_side_ = 1.0 if k_[tight_[0]] >= 0 else -1.0
            target = point_at_distance(path, L)
            if p.bend_wide > 0 and locals().get("hold_side_") is not None:
                # ...and from the outside of the road: a turn begun on the inside ends beyond the outer edge
                # (the car's circle is wider than the U-turn's middle); begun on the outside, it ends inside
                j_ = int(np.argmin(np.linalg.norm(np.asarray(path, float) - target, axis=1)))
                j2_ = min(j_ + 1, len(path) - 1)
                j1_ = max(j2_ - 1, 0)
                t_ = np.asarray(path[j2_], float) - np.asarray(path[j1_], float)
                t_ = t_ / max(float(np.hypot(*t_)), 1e-9)
                target = np.asarray(target, float) - hold_side_ * p.bend_wide * np.array([t_[1], -t_[0]])
            kappa = None
            if p.steering == "plan":
                # follow the plan itself (D71): the plan starts where the car is, as it is heading, so
                # its own bend just ahead is the turn to make now; and a pull back onto it if the car
                # (after the video's delay) is beside it
                kappa = plan_kappa(path, p.plan_from, p.plan_len, p.rear_axle, p.plan_gain)
            elif p.steering == "stanley":
                kappa = steer_stanley(path, v_meas, p)
            elif p.steering == "feedback":
                kappa = steer_feedback(path, v_meas, p)
            elif p.steering == "mpc":
                kappa = self.mpc(path, v_meas, p, self.kmax["left"], self.kmax["right"], self._kappa_of(self.wheel))
            elif p.steering == "free":
                lines = list(getattr(view, "lines", None) or getattr(view, "walls", None) or [])
                cloud = getattr(view, "line_map", None)
                kappa, cmd.clearance = self._free_steer(lines, getattr(view, "border", None), v_meas, dt,
                                                        cloud=cloud)
                if self.free_ahead < p.free_stop:
                    cmd.free_blocked = True                  # no turn gets anywhere: stop (below)
            elif p.steering == "corridor" and getattr(view, "walls", None):
                # a known board's own edge is feared too (D68)
                walls_now, outer = list(view.walls), None
                if p.fear_all_lines and getattr(view, "lines", None):
                    # every edge line seen is feared, not only the two taken for the side walls: a
                    # line across the road ahead too (18 Dec.: the car drove over one, out of a
                    # U-turn, into the board's empty middle)
                    walls_now = list(view.lines) + [w for w in view.walls if not any(
                        len(l) and np.linalg.norm(np.asarray(l)[0, :2] - np.asarray(w)[0, :2]) < 0.3 for l in view.lines)]
                back = 0
                lw, rw = getattr(view, "left_wall", None), getattr(view, "right_wall", None)
                def _along(w):                   # a side line next to the car, running along it
                    w = np.asarray(w, float)
                    if len(w) < 3 or w[0, 1] > 1.5:
                        return False
                    d = w[min(len(w) - 1, 4)] - w[0]
                    return abs(np.degrees(np.arctan2(d[0], d[1]))) < 40.0
                if lw is not None and len(lw) and np.asarray(lw)[0, 0] > 0 and _along(lw):
                    back = +1                    # the road's left edge is on the car's right
                elif rw is not None and len(rw) and np.asarray(rw)[0, 0] < 0 and _along(rw):
                    back = -1                    # its right edge on the car's left
                if back:
                    # outside the road (18 Dec.): the edge line between the car and the road may be
                    # crossed - back in - and the car turns only towards the road until it is in
                    side = lw if back > 0 else rw
                    outer = np.asarray(side, float)
                    walls_now = [w for w in walls_now if not (len(w) and np.linalg.norm(np.asarray(w)[0, :2] - outer[0, :2]) < 0.3)]
                    cmd.limit = "back to the road"
                if p.u_cross and not back:
                    self._u_turn_update(curve, view, dt)
                    if self.u_dir:
                        # in a U-turn tighter than the car turns: its outer edge line may be crossed
                        # (the board's border never), and the car turns the U-turn's way only, until
                        # it is round and back between the lines (18 December 2026)
                        side = getattr(view, "left_wall" if self.u_dir > 0 else "right_wall", None)
                        if side is not None and len(side) >= 2:
                            outer = np.asarray(side, float)
                            walls_now = [w for w in walls_now if not (len(w) and np.linalg.norm(np.asarray(w)[0, :2] - outer[0, :2]) < 0.3)]
                        cmd.limit = "U-turn"
                memory = getattr(view, "line_map", None) if p.fear_memory else None
                cmd.keep_off = p.car_half_width + p.race_margin
                kappa, cmd.clearance = self._corridor_steer(walls_now, path, target, v_meas, dt,
                                                            border=getattr(view, "border", None), outer=outer,
                                                            memory=memory)
                if self.u_dir and not back and p.u_script:
                    # the U-turn as a fixed manoeuvre (18 Dec.): out to its outside edge first, then
                    # full lock its way until round and back between the lines. A 180-degree turn
                    # with a 20 cm circle in a 29.5 cm wide U only fits from its outside edge
                    d = self.u_dir
                    ow = getattr(view, "left_wall" if d > 0 else "right_wall", None)
                    gap = 9.0
                    if ow is not None and len(ow) >= 2:
                        ow = np.asarray(ow, float)
                        near = ow[(ow[:, 1] > 0.0) & (ow[:, 1] < 1.5)]
                        if len(near):
                            gap = float(np.min(np.abs(near[:, 0]))) - p.car_half_width
                    if self.u_phase == "setup" and (gap <= p.u_gap or self.u_bend <= p.u_turn_at):
                        self.u_phase = "turn"
                    bd = getattr(view, "border", None)
                    edge_near = False
                    if bd is not None and len(bd):
                        bd = np.asarray(bd, float)[:, :2]
                        edge_near = bool(np.any((-d * bd[:, 0] > 0) & (np.abs(bd[:, 0]) < p.u_border)
                                                & (bd[:, 1] > -0.5) & (bd[:, 1] < 2.0)))
                    if self.u_phase == "setup" and not edge_near and (gap < 9.0 or bd is not None):
                        # out wide only towards an outside edge line seen right beside the car -
                        # never blind towards the board's border (18 Dec.: it drove out to the
                        # floor at the corner before the U-turn)
                        kappa = -d * p.u_setup * (self.kmax["left"] if d > 0 else self.kmax["right"])
                        cmd.limit = "U-turn: out wide"
                    elif self.u_phase == "setup":
                        pass                                    # the usual steering meanwhile
                    else:
                        kappa = d * (self._kplan["right"] if d > 0 else self._kplan["left"])
                        cmd.limit = "U-turn: full lock"
                near_turn = None
                road_mid = getattr(view, "center", None)
                if self.u_dir and (p.u_hold_near > 0 or p.u_lock) and road_mid is not None and len(road_mid) >= 2:
                    # how far the road right ahead (its middle, not the planned path) runs the
                    # U-turn's way from where the car points
                    c_ = resample(np.asarray(road_mid, float)[:, :2], 0.1)
                    k0_ = int(np.argmax(c_[:, 1] > 0.3)) if np.any(c_[:, 1] > 0.3) else len(c_)
                    c_ = c_[k0_:k0_ + 26]                # its first 2.5 along the middle, from the car
                    if len(c_) >= 2:
                        d_ = c_[-1] - c_[0]
                        near_turn = float(np.degrees(np.arctan2(d_[0], d_[1]))) * self.u_dir
                self.u_near_turn = near_turn
                if p.u_hold_near > 0 and near_turn is not None and abs(near_turn) < 0.5 * p.u_hold_near \
                        and abs(np.degrees(self.u_turned)) < 100.0:
                    # the road right ahead runs straight on from the car: the U-turn has not begun
                    # yet - what the car turned so far (a corner before it) is not counted
                    self.u_turned = 0.0
                if self.u_dir and not back and p.u_hold_lock > 0 and not p.u_lock \
                        and p.u_hold_lock <= abs(np.degrees(self.u_turned)) < (p.u_hold_end or p.u_angle) \
                        and not (self.u_calm >= p.u_hold_calm and self.u_between) \
                        and (near_turn is None or near_turn >= p.u_hold_near):
                    # (u_hold_near, 18 Dec. 21:13: U-turn mode came on in a 90-degree corner, the U-turn
                    # still 20 cm ahead; past the corner the turn already counted 60 degrees, and full
                    # lock took the car on round, over the inner line - now the lock is held only while
                    # the road right ahead still runs off the U-turn's way)
                    # committed (18 Dec.): full lock its way to the end of the U-turn - the road's
                    # far side coming into view half way made it ease off and run wide off the road
                    kappa = self.u_dir * (self._kplan["right"] if self.u_dir > 0 else self._kplan["left"])
                    cmd.limit = "U-turn: full lock"
                if p.u_lock and self.u_dir and not back:
                    # the sharp turn as the driver does it (19 Dec., Yair): getting ready - out to the
                    # outside edge, by the usual planning - then, once the road right ahead turns, the
                    # wheel locked full the turn's way, let go only when the car is inside a road again
                    # (between two edge lines, the dashed line ahead of it) and that road runs straight on
                    if self.u_lock_phase is None:
                        # a bend about as tight as the car's tightest turn is got ready for and locked;
                        # a wider one is followed by the usual steering from the start (19 Dec.: getting
                        # ready, no turning in, ran wide off a test board's wide hairpin)
                        r_car = 1.0 / max(self._kplan["right" if self.u_dir > 0 else "left"], 1e-6)
                        self.u_lock_phase = "prepare" if self.u_radius <= p.u_lock_ratio * r_car else "follow"
                        self.u_togo, self.u_togo_outer = self.u_bend, False
                    if self.u_lock_phase == "prepare":
                        # ready: along the outside edge line, a body's width and u_lock_margin off it
                        d = self.u_dir
                        ow = getattr(view, "left_wall" if d > 0 else "right_wall", None)
                        steered = False
                        far_ = p.u_prep_from > 0 and self.u_togo > p.u_prep_from
                        if far_:
                            cmd.limit = "U-turn: ahead"      # far yet: the usual way, no hugging the outside
                        if ow is not None and len(ow) >= 2 and not far_:
                            ow = np.asarray(ow, float)[:, :2]
                            k_ = int(np.argmin(np.abs(ow[:, 1] - p.u_lock_look)))
                            off_out = p.car_half_width + p.u_lock_margin     # from the outside edge line
                            if p.u_hug_decide:
                                # how far out does this bend need the car? (19 Dec. 22:42, Yair: hug the outside
                                # only when it is needed.) From the road's middle the car turns round a bend whose
                                # middle is u_radius round if its own circle is no wider; the difference is how far
                                # out it must start - none for the right U-turns of the pink board, whose middle
                                # (2.9 camera heights) is about the car's right circle (3.0)
                                lane_ = getattr(view, "corridor_width", None) or p.default_lane_width
                                lane_ = lane_ if 2.0 < lane_ < 6.0 else p.default_lane_width
                                r_car_ = 1.0 / max(self._kplan["right" if d > 0 else "left"], 1e-6)
                                need_ = r_car_ - self.u_radius + p.u_hug_extra
                                slack_ = max(lane_ / 2 - p.car_half_width - p.u_lock_margin, 0.0)
                                out_ = float(np.clip(need_, 0.0, slack_))
                                if p.u_hug_max > 0:
                                    out_ = min(out_, p.u_hug_max)
                                self.u_hug = out_
                                off_out = lane_ / 2 - out_           # the road's middle moved out by out_
                            if abs(ow[k_, 1] - p.u_lock_look) < 0.8:
                                tgt = (ow[k_, 0] + d * off_out, ow[k_, 1])
                                kappa = float(np.clip(steer_pursuit(None, v_meas, p, tgt),
                                                      -self._kplan["left"], self._kplan["right"]))
                                cmd.limit = "U-turn: getting ready"
                                steered = True
                        if not steered and kappa is not None and d * kappa > p.u_prep_turn * self._kplan["right" if d > 0 else "left"]:
                            # getting ready, the outside edge out of view: no turning in yet (19 Dec. 14:20:
                            # the usual steering turned in at the road bending far ahead)
                            kappa = d * p.u_prep_turn * self._kplan["right" if d > 0 else "left"]
                        # the lock goes on when the bend is beside the car (19 Dec.: on as soon as the
                        # road ahead turned, it came on 2 camera heights early and hit the inner line)
                        # the bend goes out of view before it is reached (the camera sees nothing
                        # nearer than about 1 camera height): the distance last seen, counted down
                        self.u_togo -= float(self._v_of(abs(self.speed))) * dt * p.u_togo_scale
                        # ...but when the outside edge line is in view, it says when: the moment it starts
                        # to bend the turn's way right in front of the car (19 Dec. 14:20: the bend
                        # measured far ahead and counted down locked 5 s early, mid-straight)
                        # where the outside edge line starts to bend: from the rear axle, it is the distance
                        # to go (the camera sees the line from about 2 camera heights ahead only)
                        self.u_outer_turn = None
                        if ow is not None and len(ow) >= 2:
                            o_ = resample(np.asarray(ow, float)[:, :2], 0.1)
                            o_ = o_[(o_[:, 1] > p.u_lock_near[0]) & (o_[:, 1] < p.u_lock_near[1])]
                            if len(o_) >= 8:
                                h_ = np.unwrap(np.arctan2(np.diff(o_[:, 0]), np.diff(o_[:, 1])))
                                turn_ = (h_ - np.median(h_[:4])) * d
                                self.u_outer_turn = float(np.degrees(turn_[-1]))
                                k_s = np.nonzero(np.degrees(turn_) >= p.u_lock_outer)[0]
                                if len(k_s):
                                    togo_ = float(o_[k_s[0], 1]) + p.rear_axle
                                    if p.u_togo_keep and self.u_togo_outer:
                                        # once the outside line has shown the bend, the distance only shrinks:
                                        # the line bends from where it comes into view (the bend is there or
                                        # nearer) - the count goes on (19 Dec. 19:31: it was reset to 3.3-5.9
                                        # every frame, never reached, and the lock came on by the road's
                                        # middle instead, 3 s early)
                                        self.u_togo = min(self.u_togo, togo_)
                                    else:
                                        self.u_togo = togo_
                                    self.u_togo_outer = True
                        trigger = self.u_togo <= p.u_lock_at
                        if trigger or (near_turn is not None and near_turn >= p.u_lock_start):
                            # locked only in a bend about as tight as the car's tightest turn; a wider
                            # one (a hairpin the car can follow) by the usual steering (19 Dec.: full lock
                            # cut across the inside of a wide hairpin on a test board)
                            r_car = 1.0 / max(self._kplan["right" if self.u_dir > 0 else "left"], 1e-6)
                            tight = self.u_radius <= p.u_lock_ratio * r_car
                            self.u_lock_phase, self.u_lock_t = ("turn" if tight else "follow"), 0.0
                            self.u_lock_out, self.u_lock_turned = False, 0.0
                    if self.u_lock_phase == "turn":
                        # full lock turns tighter than this road: the inner edge line comes up beside the
                        # car - the lock is let go and the usual steering goes on round (19 Dec.: on a
                        # wide hairpin the lock cut across its inside)
                        iw = getattr(view, "right_wall" if self.u_dir > 0 else "left_wall", None)
                        if iw is not None and len(iw) >= 2 and p.u_lock_inner > 0:
                            iw = np.asarray(iw, float)[:, :2]
                            near_i = iw[(iw[:, 1] > -0.3) & (iw[:, 1] < 1.2)]
                            if len(near_i) and float(np.min(self.u_dir * near_i[:, 0])) - p.car_half_width < p.u_lock_inner:
                                self.u_lock_phase = "follow"
                    if self.u_lock_phase == "turn":
                        self.u_lock_t += dt
                        self.u_lock_turned += abs(np.degrees(float(self._v_of(abs(self.speed))) * float(self._kappa_of(self.wheel)) * dt))
                        if p.u_lock_release == "aligned":
                            # (19 Dec. 15:32, Yair: the lock is held until the car is back inside a road only
                            # when it left the turning circle - went out over the outer line, the circle wider
                            # than the bend; otherwise it is let go once the car points along the road: held
                            # on, the car turned on past the leg's way, towards its inner line)
                            ow_ = getattr(view, "left_wall" if self.u_dir > 0 else "right_wall", None)
                            if ow_ is not None and len(ow_) >= 2:
                                ow_ = np.asarray(ow_, float)[:, :2]
                                near_o = ow_[(ow_[:, 1] > -0.3) & (ow_[:, 1] < 1.5)]
                                if len(near_o) and float(np.max(self.u_dir * near_o[:, 0])) > -0.2 * p.car_half_width:
                                    self.u_lock_out = True       # the outer line under the car: out of the circle
                            if self.u_lock_out:
                                done = self.u_lock_t >= p.u_lock_min and self._road_ahead_ok(view, near_turn)
                            else:
                                fresh_ = getattr(view, "wall_fresh", (False, False))
                                seen_ = bool(fresh_[0] or fresh_[1]) and not getattr(view, "fake_lane", False)
                                done = self.u_lock_t >= p.u_lock_min and seen_ and near_turn is not None \
                                    and (abs(near_turn) < p.u_lock_straight or near_turn <= -p.u_lock_over)
                        else:
                            done = self.u_lock_t >= p.u_lock_min and self._road_ahead_ok(view, near_turn)
                        if done and p.u_lock_turn_min > 0 and self.u_lock_turned * p.u_lock_count_scale < p.u_lock_turn_min \
                                and not self.u_lock_out:
                            # (19 Dec. 18:50: let go 1 s into the U-turn - the road "straight ahead" was a wrong
                            # reading - and the easing out held the wheel at 78% half way round it)
                            done = False
                        if p.u_lock_turn_max > 0 and self.u_lock_turned * p.u_lock_count_scale >= p.u_lock_turn_max \
                                and not self.u_lock_out:
                            # turned round (19 Dec. 15:32 and 17:37: what the camera saw of the road coming out of
                            # the U-turn was wrong for a while, the lock held 1.3 s too long both times - 50
                            # degrees past the road's way, onto the inner line). The car's own count, scaled by
                            # those two drives (it turned 1.2 times what the model counts), says when
                            done = True
                        if done or self.u_lock_t > p.u_lock_timeout:
                            self.u_dir, self.u_since, self.u_lock_phase = 0, 0.0, None
                            self.u_phase, self.u_bend = "setup", 9.0
                            self.u_exit_t = p.u_exit_time
                            cmd.limit = "U-turn: done" if done else "U-turn: lock timed out"
                        else:
                            kappa = self.u_dir * (self._kplan["right"] if self.u_dir > 0 else self._kplan["left"])
                            cmd.limit = "U-turn: locked"
                elif not self.u_dir:
                    self.u_lock_phase = None
                    if self.u_exit_t > 0:
                        # easing out of the sharp turn (19 Dec. 17:06, Yair): out of the lock the race line
                        # took the car straight to the inside of the next bend, onto the inner line, and the
                        # fear steering swung the wheel from side to side (7%-92%) until it crossed into the
                        # next road. Now, for a moment: the road's middle, slowly, the wheel kept moderate -
                        # time to see the road again and react
                        self.u_exit_t -= dt
                        mid_ = getattr(view, "center", None)
                        if mid_ is not None and len(mid_) >= 2:
                            m_ = np.asarray(mid_, float)[:, :2]
                            m_ = m_[m_[:, 1] > 0.3]
                            if len(m_) >= 2:
                                arc_ = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(m_, axis=0), axis=1))])
                                k_ = int(min(np.searchsorted(arc_, p.u_exit_look), len(m_) - 1))
                                kappa = float(np.clip(steer_pursuit(None, v_meas, p, (m_[k_, 0], m_[k_, 1])),
                                                      -self._kplan["left"], self._kplan["right"]))
                                cmd.limit = "U-turn: easing out"
                if p.u_lock and self.u_lock_phase == "follow":
                    cmd.limit = "U-turn: following"      # the usual steering, the turn's way only
                turn_dir = back or self.u_dir
                if p.u_lock and self.u_lock_phase == "prepare" and not back:
                    turn_dir = 0                 # getting ready: out wide first, the other way
                if turn_dir and kappa is not None:
                    kappa = max(kappa, 0.0) if turn_dir > 0 else min(kappa, 0.0)
            if kappa is None:
                # Pure Pursuit, measured from the rear axle: the curvature that reaches the target
                straight_ = True
                if p.steer_tol > 0 and p.steer_tol_deg > 0 and curve is not None and len(curve) >= 3:
                    # on a straight only (17:00: in the bends it took off part of the turn - corners came a little later
                    # and slower): the road's middle turning less than steer_tol_deg along what is seen
                    c_ = np.asarray(curve, float)[:, :2]
                    h_ = np.unwrap(np.arctan2(np.diff(c_[:, 0]), np.diff(c_[:, 1])))
                    straight_ = float(np.degrees(np.ptp(h_))) < p.steer_tol_deg
                if p.steer_tol > 0 and target is not None and straight_:
                    # a tolerance (25 Dec. 16:50, Yair): the aim point this near straight ahead (across) is
                    # taken as straight ahead - no correction for a small offset from the dashed line; beyond it
                    # the correction comes back gradually (x1.5) and is whole again at 3x the tolerance
                    x_ = float(target[0])
                    a_ = abs(x_)
                    if a_ < 3.0 * p.steer_tol:
                        target = np.array([np.sign(x_) * max(a_ - p.steer_tol, 0.0) * 1.5, float(target[1])])
                kappa = steer_pursuit(path, v_meas, p, target)
            elif p.pursuit_floor and not (p.u_lock and (self.u_lock_phase in ("prepare", "turn") or self.u_exit_t > 0)):
                # turn in early (D64): the MPC looks less than a second ahead and keeps straight
                # until the turn is upon it; a car whose tightest turn is wider than the board's
                # turn must start turning before that. Pure Pursuit aims at a point a few camera
                # heights along the line: when it asks for a harder turn the same way, it is taken
                kp = steer_pursuit(path, v_meas, p, target)
                if kp * kappa >= 0 and abs(kp) > abs(kappa) * p.pursuit_floor_margin:
                    kappa = kp
            if p.bend_commit > 0 and not self.u_dir and self.u_exit_t <= 0 and kappa is not None \
                    and getattr(view, "center", None) is not None and len(view.center) >= 3:
                # a bend seen ahead: never steer the other way into it (19 Dec. 21:52: at the 90-degree
                # corner a right turn came close to the inner line, straight on met the outer one, and
                # the wall-fearing steering took the third way - full left, off the board). Steer for
                # the road's middle where it has turned bend_commit degrees, the bend's way
                m_ = np.asarray(view.center, float)[:, :2]
                m_ = m_[m_[:, 1] > 0.3]
                if len(m_) >= 3:
                    arc_ = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(m_, axis=0), axis=1))])
                    m_ = m_[arc_ <= p.slow_turn_look + 1.5]
                    if len(m_) >= 3:
                        h_ = np.unwrap(np.arctan2(np.diff(m_[:, 0]), np.diff(m_[:, 1])))
                        dh = np.degrees(h_ - h_[0])
                        k_b = np.nonzero(np.abs(dh) >= p.bend_commit)[0]
                        if len(k_b):
                            bdir = 1.0 if dh[k_b[0]] > 0 else -1.0
                            if kappa * bdir < 0:
                                tgt = m_[min(k_b[0] + 1, len(m_) - 1)]
                                kb = float(steer_pursuit(None, v_meas, p, (tgt[0], tgt[1])))
                                kappa = bdir * max(abs(kb) if kb * bdir > 0 else 0.0, 0.0)
                                cmd.limit = "bend: its way"
            wheel_goal = self._wheel_for(kappa)
            if p.steer_kd > 0 and target is not None:
                # damping (a PD controller's D): how fast the aim point moves across the view. Turning towards the
                # way it moves, early, takes out the swing the delay makes (25 Dec. 16:39: the straights' zigzag)
                e_ = float(np.degrees(np.arctan2(target[0], max(target[1], 1e-3))))
                if self._e_prev is not None and dt > 0:
                    de_ = (e_ - self._e_prev) / dt
                    self._de = 0.6 * self._de + 0.4 * de_
                    wheel_goal += float(np.clip(p.steer_kd * self._de, -p.steer_kd_max, p.steer_kd_max))
                self._e_prev = e_
            else:
                self._e_prev = None

            # speed from the center line itself, not the planned path: the path is planned on what
            # is in view, and a turn often turns out longer than it looked - so slow down for the
            # line as it is drawn (measured in closed loop: planning speed on the path left the track)
            line_now = self._predict(curve, v_meas, dt)
            if p.speed_on_path and p.use_planner:
                line_now = path             # D71: the speed the planned line allows, not the middle's
            if p.speed_mode == "profile":
                v_target, cmd.limit = speed_profile(np.vstack([[0.0, 0.0], line_now]), v_meas, p,
                                                    self.kmax["left"], self.kmax["right"])
                cmd.turn_deg = turn_ahead_deg(line_now, L)
            else:
                v_target, cmd.limit, cmd.turn_deg = self._speed_target(view, line_now, L, v_meas)
            if p.race_speed and p.use_planner and p.planner == "race":
                # D71: the corner-hugging line's own need decides the speed - fast while the line
                # ahead needs little of the car's turn, slow where it needs nearly all of it
                # each point of the line allows a speed by the share of the car's turn it needs; the
                # car must be able to slow to it by then (decel_rate), so the nearest tight bend rules
                sh = getattr(self, "race_sh", None)
                if sh is not None and len(sh):
                    f = np.clip((sh[:, 1] - p.race_fast_below) / max(p.race_slow_above - p.race_fast_below, 1e-3),
                                0.0, 1.0)
                    v_pt = p.max_speed - (p.max_speed - p.min_speed) * f
                    d_pt = np.maximum(sh[:, 0] - (v_meas or 0.0) * p.latency, 0.0)
                    v_now = np.sqrt(v_pt ** 2 + 2.0 * p.decel_rate * d_pt)
                    v_target = float(min(np.min(v_now), p.max_speed))
                    cmd.limit = "race" if v_target < p.max_speed - 1e-3 else "race fast"
            prep_ = p.u_prep_fear > 0 and p.u_lock and self.u_lock_phase == "prepare"
            if p.fear_speed and cmd.clearance is not None and cmd.clearance < (p.fear_slow or p.fear_soft) \
                    and not (prep_ and cmd.clearance >= p.u_prep_fear):
                # (getting ready for a sharp turn, the car keeps near the outside edge on purpose: not
                # a reason to crawl - 19 Dec. 17:37: 10 s at 11.5% along the bottom of the board)
                v_target, cmd.limit = min(v_target, p.min_speed), "fear"      # near a wall: crawl (D67)
            if p.memory_crawl and getattr(view, "source", "") == "memory" and view.confidence < p.crawl_below:
                v_target, cmd.limit = min(v_target, p.min_speed), "memory"
            if self.u_exit_t > 0:
                v_target = min(v_target, p.min_speed)             # easing out of a sharp turn: slowly
            if p.slow_off_dashes and getattr(view, "source", "") not in ("dashes", "dash memory") and v_target > p.min_speed:
                v_target, cmd.limit = p.min_speed, "no dashes"    # the walls' middle: not sure of the road
            if p.slow_turn_deg > 0:
                # a bend seen ahead: slow down as soon as it is seen, before it (19 Dec. 18:50, Yair: the car
                # did not slow before the 90-degree corner and ran into its outer line). By how much the
                # road's middle turns within slow_turn_look - and the edge lines within slow_turn_wall_look:
                # they show the bend first (19 Dec. 22:30: the inner line bent 81 degrees 0.6 s before the
                # middle, built from the walls, showed it) - any board, either way round
                def bend_of(c, look):
                    if c is None or len(c) < 3:
                        return 0.0
                    m_ = np.asarray(c, float)[:, :2]
                    m_ = m_[m_[:, 1] > 0.3]
                    if len(m_) < 3:
                        return 0.0
                    arc_ = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(m_, axis=0), axis=1))])
                    m_ = m_[arc_ <= look]
                    if len(m_) < 3:
                        return 0.0
                    h_ = np.unwrap(np.arctan2(np.diff(m_[:, 0]), np.diff(m_[:, 1])))
                    return float(np.degrees(np.max(np.abs(h_ - h_[0]))))
                look_ = p.slow_turn_look
                if p.slow_decel > 0 and v_meas:
                    # far enough ahead to slow down in time (25 Dec. 15:56, Yair: faster on the straights, and slow
                    # down before the turns by the time it takes): the way covered during the delay, and while
                    # braking from this speed to the bends' speed
                    look_ += v_meas * p.latency + max(0.0, v_meas ** 2 - p.min_speed ** 2) / (2.0 * p.slow_decel)
                bend_ = bend_of(getattr(view, "center", None), look_)
                if p.slow_turn_wall_look > 0:
                    fr_ = getattr(view, "wall_fresh", (False, False))
                    for w_, ok_ in ((getattr(view, "left_wall", None), fr_[0]), (getattr(view, "right_wall", None), fr_[1])):
                        if ok_:
                            bend_ = max(bend_, bend_of(w_, p.slow_turn_wall_look))
                f_ = float(np.clip((bend_ - p.slow_turn_from) / max(p.slow_turn_deg - p.slow_turn_from, 1.0), 0.0, 1.0))
                v_bend = p.max_speed - (p.max_speed - p.min_speed) * f_
                if v_bend < v_target:
                    v_target, cmd.limit = v_bend, "bend ahead"
                # ...and a bend that comes into view while the car is going fast: the throttle off for a
                # moment - on the real car 11.5% instead of 16.5% hardly slows it (it rolls on)
                big_ = f_ >= 1.0
                if p.bend_coast > 0 and big_ and not self.bend_seen \
                        and self.speed > self._feedforward(p.min_speed, None) + p.bend_coast_above:
                    self.bend_coast_t = p.bend_coast
                self.bend_seen = big_
            if p.slow_by_wheel:
                # turning hard means being in a turn: slow; straightening out: speed up again (D60)
                share = min(abs(self.wheel - 50.0) / max(p.wheel_limit, 1.0), 1.0)
                if p.slow_wheel_free > 0:
                    # small corrections on a straight are not a turn: no slowing for them (25 Dec., Yair)
                    share = max(0.0, (share - p.slow_wheel_free) / (1.0 - p.slow_wheel_free))
                v_wheel = p.max_speed - (p.max_speed - p.min_speed) * share
                if v_wheel < v_target:
                    v_target, cmd.limit = v_wheel, "turning"
            if p.accel_rate > 0:
                # speeding up gradually (20 Dec., Yair: slow down into the turn, then speed up again - not a
                # jump): the target speed climbs at most accel_rate; slowing down is never held back
                v0_ = self.v_ramp if self.v_ramp is not None else p.min_speed
                if v_target > v0_ + p.accel_rate * dt:
                    v_target = v0_ + p.accel_rate * dt
                    if cmd.limit in ("race fast", None, "", "free"):
                        cmd.limit = "speeding up"
                self.v_ramp = v_target
            cmd.speed_target = v_target
            # regulator: from measured speed to Speed %; hold the output if speed is unknown
            ff = self._feedforward(v_target, v_meas)      # also learns the motor model (used below)
            base = ff if p.feedforward else 0.0
            if p.speed_open_loop:
                # the real car (D60): the camera's speed measurement is not good enough on a busy
                # board to regulate on; the calibration drive's motor model is. Fast where the
                # line ahead is straight, slow before and in turns, faster again as it straightens
                speed_goal = ff
            elif v_meas is not None:
                err = v_target - v_meas
                k = p.slow_down_gain if err < 0 else 1.0       # too fast: cut the throttle hard
                out = base + self.integral + k * p.speed_kp * err
                if 0.0 < out < 100.0 or (out >= 100.0 and err < 0) or (out <= 0.0 and err > 0):
                    self.integral += k * p.speed_ki * err * dt   # no wind-up at the limits
                if p.feedforward:                                # the trim stays a trim
                    self.integral = float(np.clip(self.integral, -25.0, 25.0))
                speed_goal = float(np.clip(base + self.integral + k * p.speed_kp * err, 0, 100))
            else:
                speed_goal = float(np.clip(base + self.integral, 0, 100))
            if not p.speed_open_loop:
                speed_goal = self._no_stall(speed_goal, v_target, v_meas, dt, getattr(view, "still", None))
            # learn the Speed % that keeps the car rolling slowly (the motor's real dead zone, with
            # the friction of this car on this board): seen while it rolls at a low, steady speed
            if v_meas is not None and 0.5 < v_meas < 3.0 and self.escape is None:
                self.moving_pct = self.speed if self.moving_pct is None else \
                    0.9 * self.moving_pct + 0.1 * self.speed
            # never let the throttle fall below it while the car should be moving: below it the car
            # stops, and from a standstill it only starts again at more throttle, with a jump (D45)
            if self.moving_pct is not None and v_target > 0.3 and not p.speed_open_loop:
                speed_goal = max(speed_goal, self.moving_pct - p.keep_rolling_margin)
            cmd.target = (float(target[0]), float(target[1]))
            side = float(curve[-1, 0]) if abs(curve[-1, 0]) > 0.2 else float(target[0])
            self.last_side = side if abs(side) > 1e-3 else (self.wheel - 50.0)
        else:
            self.lost_time += dt
            if self.lost_time < p.lost_timeout:                    # 1. short gap: keep going
                wheel_goal, speed_goal = self.wheel, max(self.speed, self.floor,
                                                         (self.moving_pct or 0.0) - p.keep_rolling_margin)
                if p.speed_open_loop:                              # slowly (D60)
                    speed_goal = self._feedforward(p.min_speed, None)
                cmd.limit = "searching"
            elif self.lost_time < p.lost_timeout + p.recovery_time:  # 2. turn back toward the line
                side = self.last_side if self.last_side != 0 else (self.wheel - 50.0)
                wheel_goal = 100.0 if side > 0 else 0.0
                # enough to move: above the motor's dead zone as learned while driving (D41)
                speed_goal = max(p.recovery_speed, self.ff_zero + p.recovery_margin)
                if p.speed_open_loop:                              # slowly (D60)
                    speed_goal = self._feedforward(p.min_speed, None)
                # what kept the car rolling keeps it rolling now: a car that stops here, stops for
                # good (it cannot see the line from where it stands), and starts again with a jump
                if self.moving_pct is not None and not p.speed_open_loop:
                    speed_goal = max(speed_goal, self.moving_pct)
                # if the picture still stands still, add a little at a time, never much; and as soon
                # as the car moves, take half of it back: a stuck car breaks free at more throttle than
                # it needs to keep moving, and the video shows the motion a moment late (D45)
                still = getattr(view, "still", None) if view is not None else None
                if still:
                    self.rec_still += dt
                    if self.rec_still > p.stall_time:
                        self.rec_boost = min(self.rec_boost + p.boost_step, p.boost_max)
                else:
                    if self.rec_still > p.stall_time and self.rec_boost > 0:
                        self.rec_boost *= 0.5
                    self.rec_still = 0.0
                if not p.speed_open_loop:
                    speed_goal = min(speed_goal + self.rec_boost, 100.0)
                cmd.limit = "recovering"
            else:                                                   # 3. give up: stop
                wheel_goal, speed_goal = self.wheel, 0.0
                cmd.limit = "lost"

        # turn latch (D50): in a tight turn the line leaves the picture, and what takes its place for a
        # moment (a drifting memory, a dash-like pattern on the floor beyond the board) often asks to
        # steer the other way: the car then leaves the turn on the outside and does not come back.
        # In a turn, steer the other way only when dashes are seen asking for it a few frames in a row
        turn = getattr(view, "turn", 0) if view is not None else 0
        if p.turn_latch and turn != 0 and cmd.limit not in ("recovering", "lost"):
            other_way = (wheel_goal - 50.0) * turn < -p.latch_margin
            if other_way and getattr(view, "source", "") == "dashes":
                self.other_frames += 1
            elif not other_way:
                self.other_frames = 0
            if other_way and self.other_frames < p.latch_frames:
                wheel_goal = self.wheel if (self.wheel - 50.0) * turn > 0 else 50.0
                cmd.limit = "turn latch"
        else:
            self.other_frames = 0

        # turn hold (D64): in a turn tighter than the car's own, the dashes leave the picture on the
        # inside and what is left (a short piece of line, the memory) looks straighter than the turn
        # is: the car eased off, ran wide and off the board (test day, and in the matched simulator,
        # where a perfect picture made the same turns). Once turning hard, keep turning at least as
        # hard until a well seen line asks for less - for at most hold_time
        if p.turn_hold and cmd.limit not in ("recovering", "lost"):
            hard = abs(self.wheel - 50.0) >= p.hold_from
            c = view.center if view is not None else None
            weak = view is None or getattr(view, "source", "") not in ("dashes", "dash memory") or c is None or len(c) < 2 or \
                (getattr(view, "visible_length", 0.0) or 0.0) < p.hold_seen or \
                float(np.hypot(*c[0])) > p.hold_near       # a line that starts far off is another part of the board
            way = 1.0 if self.wheel > 50 else -1.0
            # only a turn the road itself makes that way (D65: a swing to the right before a left turn
            # was held, and the car crossed the lane and the board)
            road_way = float(getattr(view, "turn", 0) or 0) if view is not None else 0.0
            if self.hold_dir == 0 and hard and weak and road_way == way:
                self.hold_dir, self.hold_t, self.hold_wheel = way, 0.0, self.wheel
            if self.hold_dir != 0:
                self.hold_t += dt
                if not weak or self.hold_t > p.hold_time or road_way == -self.hold_dir:
                    self.hold_dir = 0
                elif (wheel_goal - 50.0) * self.hold_dir < (self.hold_wheel - 50.0) * self.hold_dir:
                    wheel_goal, cmd.limit = self.hold_wheel, "turn hold"

        # edge guard (D47): an edge line straight ahead, near, is about to be crossed whatever the
        # line says (the exits are to the outside of a turn, at full lock or worse, toward it):
        # turn at least as hard as its distance asks, the way it runs. Not while recovering:
        # then the car is off the road and the edges around it are of no use
        way = getattr(view, "edge_way", 0) if view is not None else 0
        dist = getattr(view, "edge_ahead", None) if view is not None else None
        if p.edge_guard and way != 0 and dist is not None and cmd.limit not in ("recovering", "lost"):
            u = float(np.clip((p.guard_far - dist) / max(p.guard_far - p.guard_near, 1e-3), 0.0, 1.0))
            if u > 0:
                need = 50.0 + 50.0 * u * way
                wheel_goal = max(wheel_goal, need) if way > 0 else min(wheel_goal, need)
                if p.guard_speed and u > 0.5 and v_meas is not None and v_meas > p.min_speed:
                    speed_goal = min(speed_goal, max(self.moving_pct or 0.0, self.ff_zero) )
                cmd.limit = "edge guard"

        # floor guard (D54): the floor beyond the board's border ahead (its color, seen in the picture).
        # Off the board the car cannot climb back: turn away from it at full lock, at a crawl; if it is
        # close and straight ahead, stop - a stopped car can still be saved, a fallen one cannot
        fl = getattr(view, "floor", None) if view is not None else None
        if self.escape is None and has_line and getattr(view, "source", "") == "dashes":
            self.normal_time += dt
            if self.normal_time > 5.0:                     # driving normally again: the tries come back
                self.escapes = 0
        else:
            self.normal_time = 0.0
        if fl is None or (fl[0] < p.floor_stop and getattr(view, "floor_near", 0.0) < p.floor_stop):
            self.floor_frames = 0
        # border stop (D69): a known board's own edge right in front of the car - the picture of
        # the board says exactly where it ends, whatever the floor looks like
        border = getattr(view, "border", None) if view is not None else None
        if p.border_stop > 0 and border is not None and len(border):
            # along the way the car is turning now (from where the command acts), not just straight ahead
            b = self._predict(np.asarray(border, float), v_meas, dt)

            def hits(k, reach=None):
                sarc = np.arange(0.0, (reach or p.border_stop) + 1e-9, 0.15)
                if abs(k) < 1e-4:
                    ax, ay, ah = np.zeros_like(sarc), sarc, np.zeros_like(sarc)
                else:
                    ah = k * sarc
                    ax, ay = (1 - np.cos(ah)) / k, np.sin(ah) / k
                cx = ax + p.rear_axle * np.sin(ah)               # the camera's point (rear axle at -rear_axle)
                cy = ay - p.rear_axle + p.rear_axle * np.cos(ah)
                dd = np.min(np.hypot(b[:, None, 0] - cx[None, :], b[:, None, 1] - cy[None, :]), axis=1)
                return int((dd < p.car_half_width + 0.1).sum())

            near = hits(self._kappa_of(self.wheel))
            if p.border_any_arc and near >= 3:
                # D70: stop only if the car cannot keep off the border any more - not if a harder turn,
                # to either side, still keeps it on the board; then it turns that way at full lock
                spare = [w for w in (0.0, 100.0) if hits(self._kappa_of(w)) < 3]
                if not spare and p.border_stop_hard > 0:
                    # 25 Dec. 15:24, Yair: about to go off the board - turn hard away, with throttle (full lock
                    # all but stops the car), and stop only if the border is still right there, this near
                    k_l, k_r = hits(self._kappa_of(0.0)), hits(self._kappa_of(100.0))
                    away = 100.0 if k_r <= k_l else 0.0
                    if hits(self._kappa_of(away), p.border_stop_hard) < 3:
                        near = 0
                        wheel_goal, cmd.limit = away, "border: hard turn"
                        speed_goal = max(speed_goal, self._feedforward(p.min_speed, v_meas)) + p.border_gas
                    near = 0
                    away = min(spare, key=lambda w: abs(w - self.wheel))
                    wheel_goal, cmd.limit = away, "border turn"
                    speed_goal = min(speed_goal, max(self.moving_pct or 0.0, self.ff_zero))
            self.border_frames = self.border_frames + 1 if near >= 3 else 0
            if self.border_frames >= p.floor_frames and not self.floor_stopped and self.escape is None:
                speed_goal, cmd.limit = 0.0, "border stop"
                self.speed = 0.0
                if p.reverse_escape and self.escapes < p.escape_tries:
                    # D70: as at the floor (D56) - back up, the nose swinging the way it was turning
                    self.escape = {"phase": "stop", "t": 0.0, "away": 1.0 if self.wheel >= 50.0 else -1.0}
                    self.escapes += 1
                else:
                    self.floor_stopped = p.floor_latch
        else:
            self.border_frames = 0
        if p.line_escape and self.escape is None and not self.floor_stopped and has_line \
                and cmd.clearance is not None and cmd.clearance < p.line_stop_clear \
                and self.escapes_line < p.escape_tries:
            # D73: an edge line close ahead and no turn keeps off it (a hairpin tighter than the
            # car's turn): stop, back up with the wheel the other way, and go on at full lock - a
            # three-point turn, instead of driving over the line
            side = 1.0 if self.wheel >= 50.0 else -1.0
            self.escape = {"phase": "stop", "t": 0.0, "away": side, "back": p.line_back_time, "line": True}
            self.escapes_line += 1
            self.speed = 0.0
            if p.brake_time > 0 and self.v_est > 0.5:
                self.brake_left = p.brake_time      # stop where it is: a pulse backward (D69)
        if self.escape is None and cmd.clearance is not None and cmd.clearance > p.line_stop_clear + 0.3:
            self.escapes_line = 0
        if self.floor_stopped:                             # held until G (D59)
            wheel_goal, speed_goal, cmd.limit = self.wheel, 0.0, "floor stop"
        elif self.escape is not None:
            wheel_goal, speed_goal = self._escape(fl, dt, getattr(view, "turn", 0) if view is not None else 0, cmd)
        elif p.floor_guard and fl is not None and fl[0] > p.floor_slow:
            away = -1.0 if fl[2] > fl[1] else 1.0              # more floor on the right: turn left
            if p.floor_steer:
                wheel_goal = 50.0 + 50.0 * away
            # stop only when the floor stays there a few frames in a row (D64): a shadow or a glint on
            # the board shows up for a frame and stopped the car on a straight in the middle of the board
            stop_now = fl[0] >= p.floor_stop
            if p.floor_stop_any > 0:
                # 25 Dec. 15:24, Yair: in the second U-turn, at full lock, the floor along the turn stopped the car;
                # turn hard away with throttle instead, and stop only for floor right in front, or nearly all floor
                stop_now = getattr(view, "floor_near", 0.0) >= p.floor_stop or fl[0] >= p.floor_stop_any
            if p.floor_trust_walls and p.steering == "corridor" and cmd.clearance is not None \
                    and cmd.clearance >= p.fear_hard:
                # the car is keeping inside the corridor's walls (D67): the floor beyond them is
                # what is seen near every turn of a road along the board's border, not a danger.
                # Only floor right in front of the car stops it then
                stop_now = getattr(view, "floor_near", 0.0) >= p.floor_stop
            self.floor_frames = self.floor_frames + 1 if stop_now else 0
            if self.floor_frames >= p.floor_frames:
                speed_goal, cmd.limit = 0.0, "floor stop"
                self.speed = 0.0
                self.floor_stopped = p.floor_latch and not p.reverse_escape
                if p.reverse_escape and self.escapes < p.escape_tries:
                    turn = getattr(view, "turn", 0) if view is not None else 0
                    self.escape = {"phase": "stop", "t": 0.0, "away": float(turn) if turn else away}
                    self.escapes += 1
            else:
                crawl = max(self.moving_pct or 0.0, self.ff_zero) if self.moving_pct else self.ff_zero + p.recovery_margin
                if p.floor_gas > 0 and speed_goal > 0:
                    # not a crawl: at full lock a crawl all but stops the car, still headed for the floor
                    speed_goal, cmd.limit = self._feedforward(p.min_speed, v_meas) + p.floor_gas, "floor: hard turn"
                else:
                    speed_goal, cmd.limit = min(speed_goal, crawl), "floor"

        # first real drives (D59): one fixed throttle while driving, and a cap on the steering
        if p.fixed_speed_pct > 0 and speed_goal > 0 and self.escape is None:
            speed_goal = p.fixed_speed_pct
        if p.steer_median > 1:
            # one-frame spikes out: the median of the last few wheel goals (25 Dec., Yair: no sudden jerks)
            self._wheel_goals.append(float(wheel_goal))
            wheel_goal = float(np.median(list(self._wheel_goals)[-p.steer_median:]))
        if p.fast_gain < 1.0 and self._v_now is not None and p.max_speed > p.min_speed and self.escape is None:
            # faster = gentler corrections (25 Dec. 16:28, Yair): the first `fast_band` % of the wheel off centre - a
            # straight's corrections - count for only fast_gain at top speed (in full at the bends' speed); a turn's
            # wheel beyond that band is kept, shifted, so a bend still gets its full lock
            f_ = float(np.clip((self._v_now - p.min_speed) / (p.max_speed - p.min_speed), 0.0, 1.0))
            g_ = 1.0 - (1.0 - p.fast_gain) * f_
            d_ = wheel_goal - 50.0
            a_ = abs(d_)
            wheel_goal = 50.0 + np.sign(d_) * (min(a_, p.fast_band) * g_ + max(a_ - p.fast_band, 0.0) *
                                               (50.0 - p.fast_band * g_) / max(50.0 - p.fast_band, 1e-6))
        wheel_goal = float(np.clip(wheel_goal, 50.0 - p.wheel_limit, 50.0 + p.wheel_limit))
        if self.u_exit_t > 0 and p.u_exit_wheel > 0 and not self.u_dir:
            wheel_goal = float(np.clip(wheel_goal, 50.0 - p.u_exit_wheel, 50.0 + p.u_exit_wheel))
        out_ = int(getattr(view, "outside", 0) or 0) if view is not None else 0
        if p.outside_return and out_ and enabled and self.escape is None and not self.u_dir:
            # out over an edge line (perception keeps it as the road's edge): back towards the road, slowly -
            # never along the strip beyond it as if it were a road (19 Dec. 23:33, the fake-lane trap)
            wheel_goal = 50.0 - out_ * min(p.wheel_limit, 50.0)
            speed_goal = min(speed_goal, self._feedforward(p.min_speed, None)) if speed_goal > 0 else speed_goal
            cmd.limit = "outside: back to the road"
        if self.bend_coast_t > 0:
            self.bend_coast_t -= dt
            if speed_goal > 0 and self.escape is None and not self.u_dir:
                speed_goal = min(speed_goal, p.bend_coast_pct)   # rolling, throttle low: slowing for the bend
                cmd.limit = "bend ahead: coasting"
        side_ok_ = p.lock_boost_side == "both" or (self.wheel > 50.0) == (p.lock_boost_side == "right")
        boost_ = p.lock_boost if side_ok_ else p.lock_boost_other
        if boost_ > 0 and speed_goal > 0 and self.escape is None and not str(cmd.limit).startswith("floor"):
            # (not on top of the floor's hard turn, which sets its own throttle: 21:42, both together came to 19.3%
            # turning away from the floor in the second U-turn, and the car went on to the border)
            # more throttle with the wheels near full lock (18 Dec.): at 11-12% and full lock the car
            # all but stalled in a U-turn - loud, crawling - and the lines slipped out of view
            from_ = p.lock_boost_from if side_ok_ else p.lock_boost_other_from
            share = float(np.clip((abs(self.wheel - 50.0) - from_) / 20.0, 0.0, 1.0))
            speed_goal += boost_ * share
        if p.turn_memory:
            # turn memory (25 Dec. 23:24, Yair): the order of the turns, learned from the wheel; a hard turn (a
            # U-turn) known to be next - slow for it before it comes into view (after the extra above, not under it)
            if self._mem is None:
                from .turn_memory import TurnMemory
                self._mem = TurnMemory(hard_s=p.mem_hard_s)
            self._mem.update(self.wheel, dt)
            if self._mem.hard_next and speed_goal > 0 and self.escape is None:
                cap_ = self._feedforward(p.mem_speed, v_meas)
                if speed_goal > cap_:
                    speed_goal, cmd.limit = cap_, "memory: U-turn next"
        if self.u_dir and not has_line and enabled and p.u_lock and self.u_lock_phase == "turn":
            # the sharp turn's lock holds with the lines out of sight too (19 Dec.: round the U-turn
            # the lines left the picture and the "searching" steering let go of the wheel)
            self.u_lock_t += dt
            self.u_lock_turned += abs(np.degrees(float(self._v_of(abs(self.speed))) * float(self._kappa_of(self.wheel)) * dt))
            wheel_goal = 50.0 + min(p.wheel_limit, 50.0) * (1.0 if self.u_dir > 0 else -1.0)
            if p.u_lock_turn_max > 0 and self.u_lock_turned * p.u_lock_count_scale >= p.u_lock_turn_max:
                self.u_dir, self.u_since, self.u_lock_phase = 0, 0.0, None
                self.u_exit_t = p.u_exit_time
            elif self.u_lock_t > p.u_lock_timeout:
                self.u_dir, self.u_since, self.u_lock_phase = 0, 0.0, None
            cmd.limit = "U-turn: locked"
        if self.u_dir and not has_line and enabled and p.u_script:
            # in a U-turn with the lines out of sight (coming round it): full lock on, the same way
            # (18 Dec.: round the U-turn, the lines left the picture and the car stopped)
            wheel_goal = 100.0 if self.u_dir > 0 else 0.0
            cmd.limit = "U-turn: full lock"

        if cmd.free_blocked and enabled:
            speed_goal, cmd.limit = 0.0, "blocked"
        if not enabled:
            speed_goal, cmd.limit = 0.0, "stopped"

        # smoothing (rate limits; and a low-pass on the steering goal, D61)
        at_lock = abs(wheel_goal - 50.0) >= min(p.wheel_limit, 50.0) - 0.5
        if p.wheel_deadband > 0 and abs(wheel_goal - self.wheel) < p.wheel_deadband and not at_lock:
            # small changes are not sent: the servo was heard working all the time over changes of
            # a few % that do not change the car's way (18 December 2026). Measured on the goal
            # itself (19 Dec.): measured after the low-pass below, which moves half the way each
            # frame, the wheel stopped 5% short of every goal - full lock was never reached
            # (95-97% in every real U-turn), the turn 10% wider than planned
            wheel_goal = self.wheel
        elif p.wheel_tau > 0:
            a = min(1.0, dt / p.wheel_tau)
            wheel_goal = self.wheel + a * (wheel_goal - self.wheel)
        rate_ = p.wheel_rate
        if p.wheel_rate_fast > 0 and self._v_now is not None and p.max_speed > p.min_speed:
            # faster = gentler corrections (25 Dec. 16:28, Yair): the wheel moves slower the faster the car goes,
            # from wheel_rate at the bends' speed to wheel_rate_fast at the straights' top speed
            f_ = float(np.clip((self._v_now - p.min_speed) / (p.max_speed - p.min_speed), 0.0, 1.0))
            rate_ = p.wheel_rate + (p.wheel_rate_fast - p.wheel_rate) * f_
        self.wheel += float(np.clip(wheel_goal - self.wheel, -rate_ * dt, rate_ * dt))
        self.speed += float(np.clip(speed_goal - self.speed, -p.decel * dt, p.accel * dt))
        if self.escape is not None and self.escape.get("line") and enabled:
            self.speed = float(speed_goal)          # D73: a three-point turn's moves are not ramped
        if not enabled or (not has_line and self.lost_time >= p.lost_timeout + p.recovery_time):
            self.speed = 0.0
            if not enabled:
                self.wheel = 50.0
                self.integral = 0.0 if p.feedforward else p.start_output
        # a stop at the border brakes (D69): a short pulse backward. Rolling on, the car went
        # 3 camera heights after the stop (half a second of delay and then coasting) and fell
        if self.floor_stopped and not self._was_stopped and p.brake_time > 0 and enabled:
            self.brake_left = p.brake_time
        self._was_stopped = self.floor_stopped
        cmd.wheel = float(np.clip(round(self.wheel, 1), 0, 100))
        cmd.speed = float(np.clip(round(self.speed, 1), -100, 100))     # < 0: backward (D56)
        if self.brake_left > 0:
            self.brake_left -= dt
            cmd.speed = -float(p.brake_pct)
        # active braking (D70): the motor only coasts down (about 0.8 s), too slow to shed speed before
        # a turn the camera saw late. Running it backward for a moment brakes. The car's speed is
        # estimated from what was sent (the camera's speed is not trusted on the real boards, D61)
        braking = False
        if p.active_brake > 0 and enabled and self.escape is None and not self.floor_stopped \
                and self.brake_left <= 0 and cmd.speed >= 0:
            if self.v_est > cmd.speed_target + p.active_brake and self.v_est > 1.0:
                cmd.speed, braking = -float(p.active_brake_pct), True
        if braking:
            self.v_est = max(0.0, self.v_est - p.brake_decel * dt)
        elif cmd.speed > 0:
            self.v_est += (self._v_of(cmd.speed) - self.v_est) * min(1.0, dt / max(p.motor_tau, 1e-3))
        else:
            self.v_est += (0.0 - self.v_est) * min(1.0, dt / max(p.motor_tau, 1e-3))
        self.wheel_history.append(cmd.wheel)
        self.speed_history.append(cmd.speed)
        return cmd
