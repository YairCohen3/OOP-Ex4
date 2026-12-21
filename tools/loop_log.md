# Simulator improvement loop - log

One entry per cycle (branch `sim-loop`): what was tried, the numbers, kept or not.

## 2026-12-20 (cycle 1)

**1. Simulator realism - video delay.** `trained/our_car.yaml` sim_car `latency: 0.42` (was not set: the
simulated car drew 0.15-0.23 s around the report's 0.18). Data: car1's calibration drive
(`runs/real/car1_calibration.json`) fitted a total delay of 0.5 s for both speed and steering - the top of the
fit's grid, so at least that; the same fit on simulated cars reads +0.075 s above their video delay
(`tools/calibrate_car.py sim --cars 4`). So the real link's delay is about 0.42 s or more. **Kept.**

**2. Perception - road width.** New parameters (default off): `width_interior` (the width between the walls only
where the other wall goes on past the nearest point, not at its end) and `width_from_dashes` (off = no width from
the dashes beside a lone wall). The width was estimated 3.7-4.9 for a true 3.1-3.5, so a lone outer wall moved
inward by half of it put the middle to the inside of the bend.
`python tools/sim_perception.py real_pink,col:pink:rand:1_cw 1,2 40`:

| | has | e15 med | e15 p90 | e30 med | e30 p90 | wrong road |
|---|---|---|---|---|---|---|
| before | 0.969 | 0.391 | 0.714 | 0.105 | 0.583 | 0.024 |
| width_interior | 0.959 | 0.418 | 0.704 | 0.102 | 0.398 | 0.023 |
| width_from_dashes false | 0.979 | 0.101 | 0.607 | 0.112 | 0.627 | 0.033 |
| both | 0.970 | 0.094 | 0.600 | 0.108 | 0.516 | 0.029 |

(wrong road per run is the same or lower with both; the total differs by which frames reach 1.5 ahead.)

**3. Driving** (new latency, `BOARD=pink_race TRACKS=real_pink_r+68,col:pink:rand:1_cw`, seeds 1,3,4, 100 s):

| variant | exits | falls | laps/min (sum of 6) |
|---|---|---|---|
| base (u_lock_count_scale 0.83) | 10 [2,0,1,3,3,1] | 0 | 4.19 |
| width fix (both parameters) | 11 [2,0,2,3,2,2] | 0 | 2.69 |
| control latency 0.4 (was 0.2) | 16 [2,2,3,3,4,2] | 0 | 3.80 |

Neither candidate is better: **not adopted** (the width fix stays in the code, off, noted in boards/pink_race.yaml).

## 2026-12-20 (cycle 2)

**1. Simulator realism - steering trim drift.** New `steer_trim_sd` in the sim_car block (read by
`CarParams.around`, default 0.3 as before), set to 1.0 in `trained/our_car.yaml`; the drawn trim is clipped to
+-2.5 degrees. Data: 0x73 drove straight on 13 Dec. (tools/car_compare.py, 1 cm off over 71 cm); on 19 Dec. the
car pulled left there - five drives held Wheel 52-58% (median 55, ~2.4 degrees) on their straights (config.yaml
steer_center, recentred to 0x78). So after a recentring the trim can still be ~1 degree off either way; the
simulator drew only +-0.3. **Kept.**

**2. Perception - middle pulled onto the dashes.** New `mid_dash_pull` (default 0 = off) and `mid_dash_reach`:
the corridor's middle moved toward the chained dashes within 0.8 of it (interpolated between dashes, faded out
1-2 camera heights past the ends). Found on the way: the middle rarely reaches 1.5 ahead (its near end is at
~1.7-1.8; no dashes are seen that near), and where it does, in sharp bends, the error grows with the bend
(the outer wall's near end moved inward along its own normal). `python tools/sim_perception.py
real_pink,col:pink:rand:1_cw 1,2 40` (with the new trim spread):

| | has | e15 med | e15 p90 | e30 med | e30 p90 | wrong road |
|---|---|---|---|---|---|---|
| before | 0.971 | 0.450 | 0.762 | 0.107 | 0.416 | 0.023 |
| mid_dash_pull 1.0 | 0.971 | 0.386 | 0.764 | 0.121 | 0.439 | 0.024 |

Better near, worse 3 ahead (where the steering looks): **not on** (noted in boards/pink_race.yaml).

**3. Driving** (`BOARD=pink_race TRACKS=real_pink_r+68,col:pink:rand:1_cw`, seeds 1,3,4, 100 s, new trim spread):

| variant | exits | falls | laps/min (sum of 6) |
|---|---|---|---|
| base (u_lock_count_scale 0.83) | 20 [2,4,5,3,3,3] | 0 | 4.66 |
| wheel_deadband 1.5 (was 3) | 10 [1,1,1,3,2,2] | 0 | 4.96 |

Every run the same or fewer exits, one clean first lap (base none). **Adopted** in boards/pink_race.yaml.
(The baseline itself went from 10 exits in cycle 1 to 20 with the wider trim spread: trim matters.)

## 2026-12-20 (cycle 3)

**1. Simulator realism - video link jitter.** `trained/our_car.yaml` sim_car `latency_jitter: 0.004` (was not set:
drawn 0.005-0.04 s, median 0.022, for an unknown link); `CarParams.around` spreads it x0.5-1.5 using the value
random() already drew (no new random draw, so every seed keeps its light and camera effects). Data: the three cars'
video tests (`runs/cars/car*.json`, 10 s each) had a longest gap between delivered frames of 73, 73 and 84 ms -
under two frame intervals (78 ms) with 2% lost. A replica of the simulated link gives a longest gap over 10 s of
78-94 ms (p10-p90) with 0.004 s, 100-134 ms with 0.02 and 126-172 ms with 0.04 (the exponential extra delay
reorders frames and the reader drops the late ones). latency 0.42 + 0.004 is also the 0.425 s the calibration fit
gave (cycle 1). **Kept.**

**2. Perception - width percentile.** New `width_pct` (default 50 = median, as before): the road's width from a
lower percentile of the wall-to-wall (and dash-to-wall) distances. Diagnosis first (signed errors against the
simulator's truth): the width read 0.27 too big (median; p10-p90 -0.30..+0.78), and with one wall the middle's error
3 ahead grows with it (correlation 0.55); the large 1.5-ahead errors are in sharp bends, where the middle crosses
y = 1.5 nearly sideways. `python tools/sim_perception.py real_pink,col:pink:rand:1_cw 1,2 40`:

| | real_pink 1 e30 p90 / wrong | real_pink 2 e15 med / e30 p90 / wrong | col 1 e15 med / e30 p90 | col 2 e15 med / e30 p90 |
|---|---|---|---|---|
| before (median) | 0.917 / 0.211 | 0.627 / 0.379 / 0.000 | 0.539 / 0.232 | 0.315 / 0.275 |
| width_pct 37 | 0.953 / 0.224 | 0.241 / 0.734 / 0.057 | 0.492 / 0.226 | 0.268 / 0.272 |
| width_pct 25 | 0.976 / 0.192 | 0.451 / 0.832 / 0.075 | 0.460 / 0.234 | 0.223 / 0.267 |

(before, total: has 0.974, e15 0.482/0.804, e30 0.103/0.349, wrong 0.024.) Better near on the generated board,
but a wrong road appears on real_pink seed 2: **not on** (noted in boards/pink_race.yaml).

**3. Driving** (`BOARD=pink_race TRACKS=real_pink_r+68,col:pink:rand:1_cw`, seeds 1,3,4, 100 s, new jitter):

| variant | exits | falls | laps/min (sum of 6) |
|---|---|---|---|
| base (u_lock_count_scale 0.83) | 14 [2,0,5,3,1,3] | 0 | 3.42 |
| max_speed 5.0 (was 5.8) | 15 [2,3,1,5,2,2] | 0 | 3.78 |
| decel_rate 2.0 (was 3.0) | 12 [4,0,2,2,2,2] | 0 | 2.70 |

Differences of 1-2 exits are noise: **nothing adopted.**

## 2026-12-20 14:35 (cycle 4)

**0. The bar in the bench.** `Simulator.summary` now has `exit_durations` (each exit's length, an exit still open at
the end counted to the end); `tools/sim_bench.py` prints a pass column (3 laps, no fall, every exit up to the 3rd
lap back on the road within 1.5 s) with laps and long exits per run, and `OUT=<file>` saves every run's summary.
New `tools/sim_exit_frames.py`: re-runs one bench run (deterministic) and saves overlay frames before each exit
with the simulator's true road middle (magenta) and edges (green) drawn on, plus a per-frame text trace (wheel,
speed, controller limit, source, true offset, perceived-minus-true middle at 1.5 and 3 ahead). Found on the way:
the debug overlay crashed on a NaN target point (`racer/overlay.py`, fixed).

**1. Simulator realism - scrub at full lock.** The scrub was scaled by the steering angle over the larger side's
lock (24.3 right), so the left full lock (16.5) got 46% of it: full lock at 13.5% drove 3.47 cm/s left and 2.98
right, against 2.5-2.7 tracked (19 Dec., trained/our_car.yaml). New `scrub_per_side` (vehicle + sim_car, default
off as before), on in trained/our_car.yaml with scrub 0.002 -> 0.0028: 2.57 cm/s both sides at 13.5%, 1.73 at
12.4% (18 Dec. tracked ~1.5), straights unchanged. **Kept.** (Checked on real_pink, 3 seeds, 100 s: old sim 7
exits / 1.11 laps/min (sum), new 5 / 0.70 - neither passes; the difference is mostly one seed.)
(Looked at and left: car1's fit has tau_up 0.8 / tau_down 0.6, but at the grid's edge with the delay, and the
fit's own tau error is ~0.12 - too weak to model an asymmetric motor.)

**2. Baseline, 300 s** (`BOARD=pink_race TRACKS=real_pink_r+68,col:pink:rand:1_cw`, seeds 1,3,4,
u_lock_count_scale 0.83): **0 of 6 pass**. Exits 16 [4,1,0,4,4,3], 1 fall (col seed 3 at 92 s), laps
[0,0,0,2,2,2]. Exit durations: most 6-18 s, and three runs end stuck for 200+ s (real_pink seed 4 from 16 s:
a floor stop before the board's border, latched; col seeds 1 and 4 out at full lock).

Exit classification (overlay + trace against the truth):
- DRIVING, cannot make the radius (most): col 1 @24.0 and @74.4, col 3 @79.2, rp1 @37.8, rp3 @28.3 - the car at
  full lock (Wheel 100) in a right bend tighter than its circle (~3.1 camera heights), drifting out 0.05-0.1 road
  widths a second, having started the bend in the middle or the inside (off -0.14..+0.14), not at the outside.
  Perception was right in the col cases (middle 3 ahead within 0.1-0.2 of the truth).
- DRIVING, turned too late: col 3 @31.8, col 1 @43.8 (wheel ~52-60 while the road bent; perception within 0.15).
- DRIVING, recovery: rp1 @59.3 (coming back from the previous exit, crossed the road and out the other side);
  rp1 @37.8's long tail (source none, facing the border, "recovering" at Wheel 81 instead of full lock).
- PERCEPTION, fake lane: rp3 @28.3's end - at the outer line facing the board's border, the road's middle was put
  beyond the lone outer edge line (3 ahead 9.8 left of the truth), and the car steered into it.
- DRIVING (stuck): rp4 - before a right corner the car steered left (Wheel 32 -> 0) toward the border although
  its seen middle went right, then a floor stop that holds until G.

**3. Fix (driving, aimed at the radius exits):** three-point turns (`line_escape`), measured on the same seeds:

| variant | passing | exits | falls | laps |
|---|---|---|---|---|
| base | 0/6 | 16 [4,1,0,4,4,3] | 1 | [0,0,0,2,2,2] |
| line_escape | 0/6 | 19 [1,1,0,3,4,10] | 1 | [0,0,0,0,0,4] |
| line_escape + reverse_escape | 0/6 | 22 [2,1,1,3,5,10] | 1 | [0,0,0,0,0,4] |

(u_lock_count_scale 1.0 instead of 0.83, real_pink 100 s: 4 exits against 5, no better.) **Nothing adopted.**
No perception change this cycle (the only perception exit is a situation the perception bench's ideal driver never
reaches: the car at the outer line facing the border).

## 2026-12-20 18:50 (cycle 5)

**1. Simulator realism - no steering gyro on top of the measured lock.** `trained/our_car.yaml` sim_car
`gyro_gain: 0.0` (was not set: `CarParams.random` gave half the runs a gyro of 0.005-0.03 s, and `around` kept it).
The car's lock angles come from its full-lock circles measured at 25% throttle (runs/cars/car1.json: 20 cm right,
30 cm left), so any real gyro at that speed is already in them; the simulated gyro counted it twice. Simulated
circles at 25% (12 drawn cars): median 21.3 / 33 cm, up to 27 / 39 with a gyro (bench seed 3's car is one) -
with 0: 19.8 / 32.3 (left a little wide from the drawn trims). A real gyro corrects less at our slower speeds, so 0
is still the careful side. Draws are unchanged (no new random numbers). **Kept.**

**2. Baseline, 300 s** (new sim; `BOARD=pink_race TRACKS=real_pink_r+68,col:pink:rand:1_cw`, seeds 1,3,4,
u_lock_count_scale 0.83): **0 of 6 pass**. Exits 21 [4,2,0,4,8,3], 1 fall (col seed 3 at 173 s, after its 3rd
lap), laps [0,0,0,2,3,2]. Four runs end stuck: rp3 out from 29 s, rp4 floor stop from 15.5 s, col 1 and 4 out
for ~200 s.

Exit classification (tools/sim_exit_frames.py, overlay + trace against the truth):
- DRIVING, cannot make the radius: rp3 @25.0, col1 @24.0, col4 @23.2 - full lock (Wheel 100) 3-4 s in a right
  bend tighter than the car's circle, from the road's middle (off -0.04..+0.08), drifting out ~0.08 road widths/s;
  perceived middle 3 ahead within 0.1-0.2 (col) of the truth.
- DRIVING, recovery: rp1 @37.8 - after the U-turn lock let go, "recovering" at Wheel 81 with no road seen
  (source none) for 4 s, drifting over the outer line.
- PERCEPTION, fake lane / wrong road (what makes the runs stuck): rp3 @29.15 - on the outer line facing the
  board's border, the middle put in the strip beyond the line (8.7-8.9 left of the truth 3 ahead), the car steered
  into it; rp4 (no exit counted) @8.5-10.7 - the corridor taken between the outer line and the board's border near
  a right U-turn (3 ahead +2..+4.6), the car steered left toward the border, then full right lock, floor stop at
  15.5 s, latched; rp1 @59.3 - the middle drawn on bare board toward another leg, the car crossed its road.
- (rp1's 0.02/0.6 s exits are within the bar; col3's 8 exits and the stuck tails of col1/col4 were not viewed.)

**Perception measure** (`tools/sim_perception.py`, no perception change): now also `wrong3` (more than 1.6 off
3 ahead), the distance from the perceived middle to the true line (`d15`/`d30`, `wrong_d`: more than 1.6 from it
at 1.5 or 3), and `WEAVE=<share of road width>` (the ideal driver weaves, period 8 s). Same runs, before -> with
the distance: real_pink_r+68 seed 2 wrong_road 0.195 -> wrong_d 0.012, real_pink seed 1 0.222 -> 0.000, total
0.058 -> 0.002 (has 0.975, d15 med/p90 0.248/0.447, d30 0.106/0.411; e15 0.401/0.796, e30 0.124/0.498). So the
fixed-y wrong roads were mostly sharp-bend geometry. Weaving 0.3: wrong_d total 0.010 (max 0.022). The
perception is right while the car is on the road; the bench's wrong roads come when it is on or over the outer
line facing the border, which neither driver reaches. Next: a measure that puts the car there (e.g. start poses on
the outer line), then a fix for the strip beyond the outer line / the board's border taken as a wall.

**3. Fix (driving, aimed at the radius exits)** - same seeds, 300 s (base not re-run: the runs are deterministic):

| variant | passing | exits | falls | laps |
|---|---|---|---|---|
| base | 0/6 | 21 [4,2,0,4,8,3] | 1 | [0,0,0,2,3,2] |
| race_feas_margin 1.0 (was 0.3) | 0/6 | 28 [2,3,0,12,6,5] | 0 | [0,0,0,5,2,4] |
| race_feas_lead 4.0 (was 2.5) | 0/6 | 23 [4,1,0,11,4,3] | 1 (rp3) | [0,0,0,4,2,2] |

Margin 1.0 got more laps and no fall but clearly more exits; lead 4.0 a fall on the real board. **Nothing adopted**
(noted in boards/pink_race.yaml).

## 2026-12-20 21:10 (cycle 6)

**1. Simulator realism - the left steering is not linear.** New `steer_lock_wheel_left` / `steer_lock_wheel_right` in
the vehicle (and sim_car; default 0 / 100 = linear, as before): the Wheel % at which each side reaches its full lock.
`trained/our_car.yaml` sim_car `steer_lock_wheel_left: 17`. Data: car1 (`runs/cars/car1.json`) turned a 47 cm circle at
byte 0x40 and 30 cm at 0x00 - 64% of the full left curvature at 44% of the bytes from straight (0x73 then), i.e. full
lock ~80 bytes from straight = Wheel ~17 with config.yaml (0x00 at Wheel 0, straight 0x78). Simulated circle at the
Wheel of 0x40, 25% throttle: 48 cm (was 75 with the linear servo); right side checked linear (0xC0: 23 cm, as
measured). So the real car turns ~1.5x more at a part-left Wheel than the simulator did. **Kept.**
`tools/sim_perception.py`'s ideal driver keeps a linear servo (the measure unchanged).

**2. Baseline, 300 s** (new sim; `BOARD=pink_race TRACKS=real_pink_r+68,col:pink:rand:1_cw`, seeds 1,3,4,
u_lock_count_scale 0.83): **0 of 6 pass**. Exits 37 [1,7,2,2,15,10], 0 falls, laps [0,1,0,1,7,5] (14; cycle 5: 7),
837 s off the road in all (exits mostly 7-26 s long; rp1 and col1 end stuck for ~250 s).

Exit classification (tools/sim_exit_frames.py, overlay + trace against the truth):
- PERCEPTION, the floor taken for lines: rp3 @28.3 - a dark wood floor (L 80 against the board's 122) beside the
  board; ~2% of its grain passes as pink in 2-5 pixel specks, the board's closing bridged them into the board's
  region and the grain inside it became marker lines along the border; the corridor and the road's middle were put
  on the floor and the car steered off the board into it (14 s out).
- PERCEPTION, outer line ahead taken for the right wall: col1 @52.4 - in a right bend, heading out, the left (outer)
  edge line ahead started 1.0 right of the car; only one dash within local_sides (3) of its near end, so no label; it
  stayed the RIGHT wall, the middle was put half a road to its left, beyond it, and the car stayed out 247 s.
- DRIVING, cannot make the radius: col1 @23.7, col4 @22.8, col3 @42.5, rp4 @57.8 - full right lock 3-5 s from the
  middle, drifting out ~0.1 road widths/s, perception within 0.1-0.2 of the truth 3 ahead.
- DRIVING, recovery: rp1 @38.0 - after 3 s of full right lock, "fear" swung the wheel to 21 (now really full left
  lock), the road went out of view and "recovering" held Wheel 21 for 3 s, the car facing the board's border (stuck).
  rp4 @37.2: a slow drift out at Wheel 51.

**3. Fixes.** Perception (all new, default off), `python tools/sim_perception.py real_pink,col:pink:rand:1_cw 1,2 40`
(and `WEAVE=0.65`: the ideal driver over the edge lines):

| | has | wrong3 per run (rp1, rp2, col1, col2) | wrong_d total | d15 med/p90 | d30 med/p90 | WEAVE 0.65: wrong_d rp1 / rp2 |
|---|---|---|---|---|---|---|
| base | 0.975 | 0.045 0.014 0 0 | 0 | 0.252 / 0.410 | 0.079 / 0.219 | 0.032 / 0.008 |
| board marker_mix_tol 10 | 0.810 | 0.005 0.001 0 0 | 0 | 0.285 / 0.525 | 0.111 / 0.389 | - |
| flip_reach 6 | 0.975 | 0.059 0.026 0 0 | 0.006 | 0.248 / 0.408 | 0.079 / 0.221 | - |
| board_specks 10 | 0.975 | 0.034 0.001 0 0 | 0 | 0.264 / 0.409 | 0.077 / 0.218 | 0.032 / 0.075 |

marker_mix_tol (the marker's color must lie between black and the board's): the generated boards' ink reads slightly
green (a 122) and was dropped (has 0.37 on col seed 2). flip_reach (a lone line ahead labelled by the dashes 6 along
it, all on one side): more wrong roads. board_specks (board pieces under 10 px dropped; an opening 3 x 3 did the same):
better with the car on the middle, but weaving it gave real_pink seed 2 a false "crossed the edge" latch (track_cross
held outside -1 with the right edge line taken for the crossed left one, the car inside the road): 0.008 -> 0.075.
Driving: `servo_lock_left` (controller; default 0 = off): the Wheel % sent mapped so that the left lock is full at 17,
the controller's own model stays linear. Bench, same seeds, 300 s (base not re-run: deterministic, defaults unchanged):

| variant | passing | exits | falls | laps | off the road |
|---|---|---|---|---|---|
| base | 0/6 | 37 [1,7,2,2,15,10] | 0 | 14 [0,1,0,1,7,5] | 837 s |
| board_specks 10 | 0/6 | 24 [1,5,2,2,8,6] | 0 | 7 [0,1,0,1,3,2] | 876 s |
| servo_lock_left 17 | 0/6 | 28 [2,1,2,9,4,10] | 0 | 8 [0,0,0,4,1,3] | 734 s |

board_specks removed the rp3 @28.3 exit (first exit 48.1 s) but the count fell mostly because exits got longer (col3
ends 136 s out): as long off the road, half the laps, and the weaving regression - **not on**. servo_lock_left: fewer
exits and less time out but half the laps - **not on**. **Nothing adopted** (noted in boards/pink_race.yaml).
Next: the false track_cross latch (perception) and the long exits (outside_return brings the car back in 7-26 s,
the bar is 1.5 s).

## 2026-12-20 23:55 (cycle 6b - a second run of cycle 6, in parallel with the one above)

This run started from the same commit as cycle 6 and did not see it until the end. **1. Simulator realism:** it found
the same gap from the same data (the left servo's lock at ~66% of the Wheel range = Wheel 17; its own version gave
44-48 cm at 0x40 against 47 measured) - dropped in favour of cycle 6's `steer_lock_wheel_left`. Its baseline (300 s,
6 runs) came out identical to cycle 6's (0/6, 37 exits [1,7,2,2,15,10], 0 falls, laps [0,1,0,1,7,5]), so its runs
below compare with that.

**2. Exits** (as cycle 6, plus a corridor-state dump): rp1 @38.0 is PERCEPTION, not only driving - out of the right
U-turn the outer line ran across ahead (car's left near -> right far, no dashes seen) and was the corridor's left
wall; at 33.21 the frame's piece of it began at its cut middle (3.31 from the camera against 3.41 for its real near
end), so the left wall ran from the middle back to the left, its road side (its right) lay beyond the line, the
middle went into the strip beyond it, "fear" took the wheel 100 -> 21 and the car drove off. rp3 @28.3: the left
wall was a line beyond the outer line (the line ahead was not "along" enough to be a wall; cycle 6 saw the floor's
grain there). rp4 @37.2: the corridor taken on a far leg's dashes, the near outer line curving across ahead in no
wall. col1/col4: DRIVING, radius (as cycle 6); col3 @33.2: DRIVING, turned too late (perception within 0.1).

**3. Fixes** (new, default off). `wall_car_side` (a wall turned round when the car lies beyond its road side): worse,
`real_pink,col:pink:rand:1_cw 1,2 40` real_pink wrong_road 0.238 -> 0.342 and 0.052 -> 0.122 - stopped.
`wall_keep_dir` (a wall matching the one before keeps its direction): with the car on the middle identical in all 4
runs; `WEAVE=0.4` on real_pink_r+68 seed 1: d15 median 1.305 -> 0.417, wrong_d 0 both, but more frames with a middle
and more of them off at a fixed y (1.5 ahead 15 of 16 -> 29 of 79; 3 ahead 65 of 716 -> 72 of 785); seed 2 has
0.958 -> 0.924, the rest the same; real_pink unchanged. (These perception numbers were taken before cycle 6's
linear-servo ideal driver, before and after alike. sim_perception now also prints the counts n15, n_wrong, n30,
n_wrong3.) Driving: the Wheel sent squeezed so the left lock is at 17 (= cycle 6's servo_lock_left; this run's own
implementation, not kept).

| variant (300 s, 6 runs) | passing | exits | falls | laps |
|---|---|---|---|---|
| base | 0/6 | 37 [1,7,2,2,15,10] | 0 | [0,1,0,1,7,5] |
| wall_keep_dir | 0/6 | 34 [4,1,2,2,15,10] | 0 | [0,0,0,1,7,5] |
| left lock squeezed to 17 | 0/6 | 37 [1,6,3,13,7,7] | 0 | [0,0,1,5,2,5] |

wall_keep_dir: rp1 no longer stuck at 38 s (out 13.6 s, back, stuck at the end), rp3 stuck from 28 s instead and lost
its lap; the generated board identical. **Nothing adopted** (wall_keep_dir and wall_car_side stay in the code, off,
noted in boards/pink_race.yaml). Next: a line running across the road ahead belongs in no wall (not "along"), so
nothing keeps the middle on its near side after a right U-turn - the real-board runs' stuck exits.

## 2026-12-21 03:30 (cycle 7)

**1. Simulator realism - the laptop decides ~10 times a second, not at every frame.** `trained/our_car.yaml` sim_car
`process_time: 0.1` and `latency: 0.42 -> 0.32` (read by `run_sim` when the cars are drawn around ours; `sim:
process_time` still wins). The simulated laptop processed all 25.7 frames a second with no processing time; the real
one decided ~10 times a second (config.yaml min_fps note, 19 Dec.: "3.8 a second instead of 10"; 18 Dec.: 9.5 -> 7
with the dash finder, a fifth saved since - racer/perception/perception.py), and the frames arriving meanwhile are
never seen. The calibration fit's 0.5 s ran from a frame's time to the command's effect, so it already held that
drive's processing: link 0.32 + processing 0.1 keeps the measured total. Also `run_sim` now advances the processing
time in 0.01 s steps (one 0.1 s step took one picture at its end and checked exits once). **Kept.**

**2. Baseline, 300 s** (new sim; seeds 1,3,4): **0 of 6 pass**. Exits 19 [1,1,1,5,6,6], 0 falls, laps 10
[0,0,0,5,2,3], 1059 s off the road (old sim, cycle 6: 37 exits, laps 14, 837 s). All 3 real-board runs end stuck after
one exit at 29-40 s; every generated-board exit is 4-17 s long.

Exit classification (tools/sim_exit_frames.py + a controller trace):
- DRIVING, bend_commit in an S-bend: col1 @42.6 (and the same place each lap: 99.6, 144.8, 201.6, 289.0), col3 @32.7 -
  the road's middle heading 0.8-1.1 to the left 2-3 ahead (perception within 0.1-0.2 of the truth), the target left,
  yet the wheel held 50-52 for 3-5 s (then turned right): the middle turns back right later, and bend_commit measured
  from the middle's first piece read it as a 45+ degree right bend - "never steer the other way". The car drove over
  the right (inner) line of the left bend.
- DRIVING, U-turn lock held past the turn: col4 @22.7 - Wheel 100 (u_dir right) for 3+ s while the road and the target
  had turned left.
- PERCEPTION (as cycle 6b), the outer line across ahead after a right U-turn: rp1 @39.6 - the line taken as the RIGHT
  wall, the corridor and the middle beyond it, in the strip by the board's border; rp3 @28.7 - the line in no wall,
  a middle on the board's far edge, then "searching"/"recovering" toward it (Wheel 21) and over the line.

**3. Fix (driving).** New `bend_commit_car` (controller, default off): the bend measured from the car's heading.
Bench, same seeds, 300 s (base not re-run: deterministic, defaults unchanged):

| variant | passing | exits | falls | laps | off the road |
|---|---|---|---|---|---|
| base | 0/6 | 19 [1,1,1,5,6,6] | 0 | 10 [0,0,0,5,2,3] | 1059 s |
| bend_commit_car | 0/6 | 18 [2,1,1,6,2,6] | 0 | 18 [0,0,0,5,7,6] | 366 s |
| bend_commit 0 (was 45) | **2/6** (col1, col3) | 14 [1,1,2,1,0,9] | 0 | 18 [0,1,0,5,6,6] | 348 s |

Confirmed on seeds 2,5 (4 more runs): base 0/4, 14 exits [2,1,4,7], laps [0,0,7,6]; bend_commit 0: 1/4 (col2),
9 exits [1,3,1,4], laps [0,2,7,6]; 0 falls both. **Adopted: bend_commit 0** in boards/pink_race.yaml (the code and
bend_commit_car stay, off). No perception change this cycle (the real-board exits are the known line-across-ahead
case; wall_car_side / wall_keep_dir were tried in 6b). Next: the real board's stuck exits after the right U-turn
(perception: the outer line across ahead on the car's side), and col4's U-turn lock held after the road turned.

## 2026-12-21 11:10 (cycle 8)

**1. Simulator realism - the real board's "truth" was not the board in its picture.** `tracks/real_pink.yaml`: the
picture has been the redrawn board since 18 Dec., but the centre line, the edges and the width were still the old
photo's. Overlay: the "true" middle up to 0.42 off the dashes the car sees (the upper right U-turn, the long left
side), road_width 3.56 for a road 4.02 between its lines' outer edges (3.85 between their middles). Traced again from
the picture. **So "the width reads 0.27 too wide" on the real board (cycles 1-3) was mostly the truth's error, not the
perception's** - the same perception against the new truth: real_pink wrong_road 0.088 -> 0, wrong3 0.029 -> 0.013.
Also `steer_stops` (vehicle, sim_car; on in trained/our_car.yaml): the trim shifts the servo's centre and cannot turn
the wheels past the full lock (a car pulling 1.6 degrees right turned 25.4 right and only 14.7 left; now 23.8 and
16.3, its own locks). `tools/sim_exit_frames.py` drew the edges at half the median width - now those the exits are
counted by (`Simulator.true_edges`). **Kept.**

**2. Baseline, 300 s** (new sim; `BOARD=pink_race TRACKS=real_pink_r+68,col:pink:rand:1_cw`, seeds 1,3,4,
u_lock_count_scale 0.83): **1 of 6 passes** (col3). Exits 20 [2,4,4,4,0,6], 0 falls, laps [0,0,1,5,6,6], 313 s off.

Exit classification (overlay + trace + the bird's-eye marker mask against the truth; 4 of the 5 runs with exits):
- PERCEPTION, a missed edge line (real board, the U-turn's run-in, 17-20 s): the inner line round the tip was whole and
  clear in the marker mask, but the traced middle cut across the tip, off the stroke; the gap test then called it
  dashed (28-56% "gaps") and dropped it. A straight guessed edge took its place, no middle for seconds, the car entered
  the U-turn from the inside.
- PERCEPTION, the outer line across ahead (rp1, rp3, rp4, the stuck exits of cycles 5-7): traced from its nearest point =
  its middle, so only one half of it, now the left, now the right; its near end slid across, the left wall became the
  right one or "was crossed", the middle went beyond it. Same false crossing on col seed 2 (the perception bench).
- DRIVING (col4, and every exit once the lines were seen right): the U-turn lock on 2-4 camera heights early, over the
  inner line; let go by the car's count at ~110 real degrees, over the outer one; the right U-turn beyond a left bend
  set "the turn's way only" in the left bend.

**3. Fixes.** Perception (parameters, default off; on in boards/pink_race.yaml): `line_snap` 0.3, `line_whole`,
`wall_identity`, `cross_dashes`, `cross_angle` 50. `python tools/sim_perception.py real_pink,col:pink:rand:1_cw 1,2 40`
(both against the new truth):

| | has | d15 med/p90 | d30 med/p90 | wrong3 per run (rp1, rp2, col1, col2) | wrong_d |
|---|---|---|---|---|---|
| before | 0.973 | 0.274 / 0.390 | 0.130 / 0.331 | 16 3 0 0 of 3046 | 0.000 |
| line_snap alone | 0.982 | 0.246 / 0.398 | 0.147 / 0.328 | 12 1 0 **35** (false crossing) | 0.010 |
| all five | 0.986 | 0.270 / 0.427 | 0.150 / 0.324 | 13 1 0 0 of 3268 | 0.000 |
| before, WEAVE 0.4 | 0.955 | 0.183 / 0.387 | 0.129 / 0.367 | 6 22 0 0 of 2903 | 0.005 |
| all five, WEAVE 0.4 | 0.988 | 0.204 / 0.346 | 0.133 / 0.330 | 7 1 4 0 of 3243 | 0.000 |

(1.5 ahead: 12 frames of 554 more than 1.2 off before, 15 of 832 after, weaving.) Alone in the bench (all five, old
driving) 1/6, 21 exits, half the time off: the driving had to follow. Driving (parameters, default off; on in boards/pink_race.yaml):
`u_lock_fit` 0.35 / `u_lock_fit_share` 0.9 (locked when the car's circle clears the inner line), `u_lock_mid` 0.5 (then only
as hard as the outer line asks), `u_lock_hold_turn` 25 (not let go while the road seen turns on), `u_first_deg` 25,
`u_lock_timeout` 22 (was 12). 300 s:

| variant | passing | exits | falls | laps | off the road |
|---|---|---|---|---|---|
| base | 1/6 | 20 [2,4,4,4,0,6] | 0 | [0,0,1,5,6,6] | 313 s |
| perception only | 1/6 | 21 [4,2,4,4,0,7] | 0 | [0,0,0,5,6,6] | 169 s |
| + lock when it fits, held (share 0.7, no u_lock_mid) | 1/6 | 18 [2,4,4,4,0,4] | 0 | [1,1,2,5,6,5] | 281 s |
| + u_lock_mid, share 0.9, timeout 14 | 3/6 | 8 [2,3,3,0,0,0] | 0 | [0,2,2,5,6,5] | 130 s |
| **adopted** (the same, timeout 22) | **3/6** (col1,3,4) | 10 [3,3,3,0,1,0] | 0 | [2,2,2,5,6,5] | 121 s |
| adopted + main's 53ebd57 values | 1/6 | 11 [5,1,1,2,2,0] | 1 (col1) | [0,0,0,0,6,5] | 521 s |

Seeds not tuned on (2,5; timeout 14): base 0/4, 6 exits, laps [0,2,7,0]; new **3/4**, 3 exits, laps [3,2,7,6], 0 falls - the
first pass on the real board (seed 2: 3 laps, no exit). **Adopted** (perception and driving).
main's commit 53ebd57 (accel_rate 0.5, u_hug_max 0.4, u_hug_extra 0, u_prep_from 3) is not on this branch; its code was
taken over here (default off) and its values measured with the new lock: clearly worse in the simulator, **not on**.
They came from a real drive, with the old perception - to decide when the branches meet.

Exits left on the real board (viewed): rp4 @156 DRIVING - out of the right U-turn on the inner side of the left bend that
follows, whose radius (~3.4) is under the car's left circle (4.6): full left lock 5 s, wide; rp3 @214 PERCEPTION, then
driving - the dark edge of the wooden floor taken for walls (206-211 s), the lock eased off for 2 s, the U-turn run
wide. (rp1 @271 not viewed.) Next: out to the right before the left bend after a U-turn (the lines are now seen early
enough), and walls only on the board.
