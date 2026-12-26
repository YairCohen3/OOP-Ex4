# The Amazing Race: a self-driving FPV RC car

A small WiFi RC car with a camera on its roof drives around a track by itself.
The laptop gets the car's video, finds the road, decides on steering and speed, and sends the commands back.
No human touches the controls during a run. The goal: as many laps as possible in one minute without leaving the track.

**Result:** on the pink board the car does **about 4.3 laps per minute** (laps of 13.5-14 s), with no exits.
The full race is in [races/](races/).

## How it works

```
 car camera ──video (UDP, WiFi)──▶ laptop ──wheel + speed (UDP, WiFi)──▶ car
                                     │
                                     ├─ 1. find the road: edge lines + dashed middle line
                                     ├─ 2. draw the middle line (yellow) and the commands on the video
                                     ├─ 3. steer toward a point on the yellow line (pure pursuit)
                                     ├─ 4. slow down before bends, speed up on straights
                                     └─ 5. save everything: videos + CSV
```

- **Wheel:** 50% = straight, above 50% = right, below 50% = left.
- **Speed:** 0-100%, forward only.
- About 22 decisions per second. The car's video arrives about 0.3 s late, so the car steers
  from where it *will be*, not from where the picture shows it.
- The same driving code also drives a **simulator** we built, which looks like the real boards.

## User guide

### 1. Install (Windows, once)
1. Install [Python 3.10 or newer](https://www.python.org/downloads/) and tick "Add Python to PATH".
2. Download this repo (green **Code** button > **Download ZIP**) and unzip it, or `git clone` it.
3. Open a terminal in the folder and run:
   ```
   py -m pip install -r requirements.txt
   ```

### 2. Race with the real car
1. Put the car on the board, on a straight, in the middle of the road, facing **clockwise** (seen from above).
2. Turn the car on and connect the laptop to the **car's WiFi**. Keep the laptop on its charger.
3. Double-click `run_web.cmd` (or run `py run.py web`). The page opens in the browser.
4. Pick the board (**White** or **Pink**) and the time (**1 min** or **No limit**), then **Connect to the car**.
   The car's camera shows up with the yellow line. Nothing moves yet.
5. **Go** (or `G`) starts driving. **Stop** (or `Space`) stops it. **Finish** (or `Q`) ends the run.

The car stops by itself if the video stops, if the page stops answering, or if it sees the board's edge right in front.

Every run is saved in `runs/<date>_<time>_car_auto/`:

| File | What it is |
|---|---|
| `original.mp4` | the car's video |
| `overlay.mp4` | the video with the yellow line, Wheel and Speed |
| `commands.csv` | one row per video frame: `time, frame, wheel, speed` |
| `events.jsonl`, `telemetry.jsonl` | what happened, and every frame's numbers |

To count laps, film the board from above with a phone and run `py tools/count_laps.py topdown.mp4`.

### 3. Without the car
- **A recorded video:** `py run.py video races/2026-12-26_pink/original.mp4 --board pink_lanes`. It shows the overlay and saves a run folder like the one above.
- **The simulator:** `py run.py sim` (a random track) or `py run.py sim --track tracks/real_pink.yaml` (the real pink board).
- **The web page on a video:** `py run.py web --video races/2026-12-26_pink/original.mp4` (nothing is sent anywhere).

### 4. Tests
```
py -m pytest -q
```

### Settings
- `config.yaml`: all the general settings (car address, video, camera, simulator).
- `boards/`: the settings for each board. The pink board races with `boards/pink_lanes.yaml`.

## What's in the repo

| Folder | What's inside |
|---|---|
| `racer/` | the code: video sources, perception, control, car link, overlay, recorder, simulator, web app |
| `boards/` | settings per board |
| `tools/` | training, benchmark, calibration, lap counting, replay checks |
| `tests/` | automatic tests (pytest) |
| `tracks/` | simulator tracks, including the real boards made from photos |
| `profiles/` | camera profiles |
| `trained/` | the trained controller values and our car's measured numbers |
| `races/` | a full recorded race |
| `docs/` | the documents below |

## Documents

| Assignment task | Where |
|---|---|
| 1. Problem and scope | this README, and [docs/SRS.md](docs/SRS.md) section 1 |
| 2. SRS | [docs/SRS.md](docs/SRS.md) |
| 3. Review of related simulators | [docs/simulation_review.md](docs/simulation_review.md) |
| 4. Our simulator | [docs/simulator_design.md](docs/simulator_design.md), code in `racer/sim/` |
| 5. Control loop in the simulator | `py run.py sim`, code in `racer/control/` |
| 6. Overlay on the car's video | [docs/perception_design.md](docs/perception_design.md), code in `racer/perception/` and `racer/overlay.py` |
| 7. Training and benchmark | [docs/training_and_benchmark.md](docs/training_and_benchmark.md) |
| 8. Testing strategy | [docs/testing.md](docs/testing.md) |
| 9. Races, fully recorded | [races/](races/) |
| 10. Demo in class | section 2 above |
| 11. Results and conclusions | [docs/results.md](docs/results.md) |

More detail: [docs/decisions.md](docs/decisions.md) (our design decisions) and
[docs/control_study.md](docs/control_study.md) (comparing control methods in the simulator).
