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
