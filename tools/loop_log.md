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
