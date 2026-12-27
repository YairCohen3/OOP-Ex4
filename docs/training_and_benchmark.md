# Training and benchmark

We tune settings; there is no neural network.

## In the simulator
| Tool | What it does |
|---|---|
| `py tools/train.py` | the car drives training tracks; each round tries 10 sets of settings around the best one, keeps the best 3 and moves toward them. Score: laps per minute, minus 100 per exit. Saves `trained/control.yaml` |
| `py tools/benchmark.py` | 20 tracks training never sees, 60 s each, each run with a random car, video delay and camera noise. Reports laps per minute, exits and distance from the middle |
| `py tools/perception_check.py` | the line the car finds vs. the simulator's true line |
| `py tools/control_study.py` | compares steering methods |

Steering methods compared on unseen tracks (36 runs):

| Method | Runs without exit | Laps per minute |
|---|---|---|
| Pure pursuit + speed profile | **33/36** | 1.60 |
| MPC + speed profile | 28/36 | **2.54** |
| Pure pursuit + simple limits | 32/36 | 1.41 |
| State feedback | 26/36 | 1.23 |
| Stanley | 25/36 | 1.11 |

MPC became the simulator's default. On the real car pure pursuit was better: simpler, and easy to tune by hand.

## On the real car
The real car differed from the simulator (video delay, motor dead zone, battery), so the final tuning was done on the board:
1. Change one setting.
2. Check it first on old recordings: `py tools/replay_check.py` runs a recording through the new code.
3. Drive a 1-minute run, filmed from above.
4. Measure laps per minute (`py tools/count_laps.py topdown.mp4`), why it stopped, and the zigzag.
5. Keep the change only if it is better and stable for two runs. Otherwise go back to the last good branch.

## Final numbers
| What | Result |
|---|---|
| Laps per minute | about 4.3 (about 5.4 on a board with smoother turns) |
| Exits | 0 |
| Decisions per second | about 22 |
| Video delay | 0.30 s |
