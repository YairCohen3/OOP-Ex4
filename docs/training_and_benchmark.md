# Training and benchmark

We "train" the car by tuning its settings (no neural network). There are two loops: one in the simulator, one on the real car.

## 1. In the simulator

**Training** (`py tools/train.py`):
- The car drives a set of training tracks (random tracks, seeds 0 and up).
- Each round tries 10 sets of controller settings around the best one so far, keeps the 3 best and moves toward them
  (a "cross-entropy" search).
- Score = laps per minute, minus 100 for every exit. So a set that never leaves the track always wins.
- The best set is saved to `trained/control.yaml`. The same seed gives the same result.

**Benchmark** (`py tools/benchmark.py`):
- 20 held-out tracks (seeds 1000 and up) that training never sees, 60 s each.
- Every run gets a random car, video delay and camera noise, so the result is not tuned to one car.
- Reports laps per minute, exits and distance from the middle line. Saved to `runs/benchmark_<time>.json`.
- `--track tracks/real_pink.yaml` runs it on a real board instead.

**Perception check** (`py tools/perception_check.py`): compares the line the car finds with the simulator's true line.

**What we learned:**
- Training helped on the training tracks but not much on new tracks: the exits came from fast cars with a long video delay.
  Fix: the car measures its own speed from the camera and controls real speed, not percent.
- We compared steering methods (pure pursuit, MPC, others). In the simulator MPC won
  (1.09 clean laps per minute against 0.85, see [control_study.md](control_study.md)).
- The real boards are the hard part: their U-turns are about as tight as the car's tightest turn.

## 2. On the real car

The real car was different from any simulator (video delay, the motor's dead zone, a battery that runs down),
so the final tuning was done on the real board:

1. Change **one** setting.
2. Check it on old recordings first: `py tools/replay_check.py` runs a recorded drive through the new code
   and shows how the commands change. It also proves that a version we go back to is really the same code.
3. Drive a **1-minute run**, filmed from above.
4. Measure: laps per minute (`py tools/count_laps.py topdown.mp4`), the stop reason (`events.jsonl`),
   and how much the wheel zigzags (`commands.csv`).
5. Keep the change only if the run is better **and** stable. Otherwise go back to the last good version.
   Every good version was saved as a Git branch, so going back was always one step.

On the real board, simple pure pursuit with a few safety rules beat MPC: it reacts to what the camera sees now
and is easy to tune by hand.

**Other measuring tools:**
- `py tools/bench_perception.py runs/<run>/original.mp4`: how fast this laptop processes a frame.
- `py tools/measure_latency.py runs/<run>`: the video delay, from a manual drive.
- `py tools/calibrate_car.py` and `py tools/car_day.py`: measure the car (speed per Speed %, turning circles)
  and put those numbers into the simulator.

## 3. The benchmark numbers that count

| What | How we measure | Final result |
|---|---|---|
| Laps per minute, real car | 1-minute run, filmed from above, `count_laps.py` | about 4.3 (laps 13.5-14 s) |
| Exits | the top-down video and `events.jsonl` | 0 in the final runs |
| Decisions per second | `telemetry.jsonl`, `commands.csv` | about 22 (the camera sends 25) |
| Video delay | `measure_latency.py` | 0.30 s |

Full details in [results.md](results.md).
