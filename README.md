# The Amazing Race: Autonomous FPV RC Car

An end-to-end system that drives a mini FPV RC car around a track on its own.
The car streams video from its roof camera, a laptop works out where the track goes
and sends back steering and speed commands, and the car completes as many laps as it can
in one minute without leaving the track.

> **Status:** perception and the video overlay work on recorded videos (requirement 2a). The simulator works and
> the control loop drives in it (requirement 2b), measuring its own speed from the camera; the controller is trained.
> Next: the web app, then the real car.
> Key decisions are in [docs/decisions.md](docs/decisions.md).

---

## The problem

We are given a small WiFi RC car with a first-person-view (FPV) camera.
The camera streams video to a computer, and the computer can send the car steering and throttle commands.

**Goal:** build a real-time control loop that, using only the camera feed, drives the car around a
track mat for as many laps as possible in **1 minute**, without leaving the track.
No human is in the loop during a run.

**To pass:** one full lap of the given track in under 1 minute, staying on the track.

**What makes it hard:**
- **Any similar track.** The car must work on mats it has never seen: different colors
  (for example a pink road with green lines), different lane widths and different shapes.
  Nothing about colors or sizes may be hard-coded.
- **Real-time.** Video arrives over WiFi with a delay, and decisions must be made many times per second.
- **Speed versus safety.** More laps means driving fast, and driving fast means a higher risk of leaving the track.
- **No car yet.** Most of the work is done in a simulator, so the simulator must behave like the real car.

## Scope

### In scope
- Driving **forward** around the track, following the **dashed center line** (the middle of the road).
  The road's edge lines serve as a backup.
- Working on **any similar track mat**: a road with two edge lines and a dashed center line, in any colors.
- A live **overlay** on the video: the detected center line (in yellow) and the current commands,
  **Wheel %** and **Speed %**.
- A **simulator** that is as close as possible to the real car's camera view and behavior,
  with randomly generated tracks.
- A **training mechanism** (automatic tuning of the controller's parameters in the simulator)
  and a **benchmark** to measure it, both in simulation and on real videos.
- **Recording** every run: original video, overlay video, and a CSV with
  `time, frame, wheel, speed` at the video's frame rate.
- A simple **web app** in the laptop's browser: live video with the overlay, Start/Stop,
  Simulation, Real car or Video file, lap counter and timer.
- **Lap counting:** automatic when a checkered start line is detected, otherwise manual (a "+1 lap" button).

### Out of scope
- Obstacles and other cars on the track.
- Driving in reverse.
- A dedicated phone app (the web page is responsive, so a phone may be added later).
- Mapping, localization and depth estimation.
- Manual driving as part of the solution (it may be used for testing only).

### Definition of "leaving the track"
A run fails as soon as **one wheel crosses the outer edge of a road edge line**.
This is stricter than the class rule on purpose: passing it means passing in class.

## How it will work (overview)

```
 Car camera ──video (RTSP over WiFi)──▶ Laptop ──commands (UDP over WiFi)──▶ Car
                                          │
                                          ├─ detect the track ─▶ decide wheel & speed
                                          │
                                          └─ web server ──▶ Browser on the laptop (view, Start/Stop)
```

The same control loop drives either the **real car** or the **simulator**.
Only the video source and the command destination change.

## User guide

> Parts marked *(coming)* are not built yet.

### 1. Install (Windows, once)
1. Install [Python 3.10 or newer](https://www.python.org/downloads/). Tick "Add Python to PATH".
2. Download this repository (green **Code** button, **Download ZIP**) and unzip it, or `git clone` it.
3. Open a terminal in the folder and run:
   ```
   pip install -r requirements.txt
   ```
   If Windows says `pip` is not recognized (Python was installed without "Add to PATH"), use the launcher instead,
   here and in every command below: `py -m pip install -r requirements.txt`, `py -m pytest -q`, `py run.py ...`.

### 2. Try it on a recorded video
Put an FPV video in the `samples/` folder (see *Sample videos* below), then run:
```
python run.py video samples/white_4.mp4
```
A window shows the video with the detected center line **in yellow**, the green target point,
and the **Wheel** and **Speed** commands. Press **Q** to stop.
Every run is saved in `runs/<date>_<time>_<video>/`:
| File | What it is |
|---|---|
| `original.mp4` | The input video |
| `overlay.mp4` | The video with the overlay |
| `commands.csv` | One row per frame: `time, frame, wheel, speed` |

Wheel: 50% is straight, above 50% turns right, below 50% turns left. Speed: 0–100%, forward only.

### 3. Calibrate a new camera
Each car's camera needs a profile in `profiles/`. Videos from the sample cameras already have one.
For a new camera:
```
python tools/calibrate.py path/to/video.mp4 --name my_car
```
Instructions are shown in the terminal (`--help`).

### 4. Simulator
```
python run.py sim                       random track 0, in real time, with a window
python run.py sim --seed 7 --style dark another track, colorful-mat style
python run.py sim --fast --no-window    as fast as possible, no window
```
The window shows the car's camera with the overlay, a small map of the track (bottom left; the car turns red
if it leaves the track), the lap count and the time. Each run draws a random car, video delay and camera
imperfections, because the real car is not calibrated yet. Runs are saved in `runs/` like video runs.

**The real boards:** `python run.py sim --track tracks/board1.yaml` (or `board2.yaml`), at their true size.
They were made from photos: `python tools/make_real_track.py photo.jpg --corners x1 y1 x2 y2 x3 y3 x4 y4 --size 70 100`
(the board's 4 corners in the photo, clockwise from top left, and its size in cm).
A run counts every exit from the lane and goes on (the car tries to come back); it ends only if the car drives off
the board itself: the board is thicker than the car's clearance, so it could not climb back (D54).

The simulated car and camera are the ones of the hardware report (D36): 4.4 cm wheelbase, about 13 cm tightest
turning radius, camera 3.2 cm high. Their values are in `config.yaml` (`sim: car:` and `control:`).

**Measuring:**
```
python tools/benchmark.py               20 held-out tracks x 60 s: laps per minute and exits
python tools/perception_check.py        perception against the simulator's true line
python tools/perception_check.py --boards --ideal    the same, on the real boards, driving exactly on the line
```

**The simulated car** has physics (D41): tyres with limited grip, a DC motor with a dead zone, a servo with play,
a battery, and a 20 fps WiFi video link that loses and delays frames. `sim: car: model: kinematic` brings back the
old simple car.

**On the day the car arrives:** [docs/car_day.md](docs/car_day.md). The calibration drive measures the car's own
numbers: `python tools/calibrate_car.py fit runs/<folder>/commands.csv` (try it on simulated cars:
`python tools/calibrate_car.py sim`).

**Comparing control methods** (decisions D40 and D43, report in `docs/control_study.md`):
```
python tools/control_study.py compare     all tuned methods on unseen tracks and the boards (fast mode)
python tools/control_study.py recovery    starting off the line: how often the car gets back
python tools/control_study.py validate --methods "mpc/profile"    the full simulator
python tools/control_study.py tune --study phys --methods "mpc/profile+noff"   search one method's settings
```
The steering and speed methods are chosen in `config.yaml` (`control: steering`, `speed_mode`).

**Training** (searches the controller's parameters in the simulator, about an hour on a laptop):
```
python tools/train.py
```
It saves `trained/control.yaml`, which is then used automatically instead of the values in `config.yaml`.
Delete that file to go back to the hand-set values.
### 5. Real car
Connected exactly as in the course's starting point (video over RTSP, commands as UDP packets; D44). Join the car's
WiFi, then:
```
python run.py car --manual        keyboard driving: check directions and trim (A/D steer, W/S speed, X stop)
python run.py car --calibrate     the calibration drive: prints the car's numbers for config.yaml (D42)
python run.py car                 autonomous: G go, SPACE stop, Q quit
python run.py car --dry-run --video runs/<folder>/original.mp4    the same loop on a video, nothing sent
python tools/car_day.py measure|boards|tune    our car's numbers -> settings tuned for it (D52)
```
The car waits, stopped, until G; it stops when the video stops for 0.5 s and on every exit. Addresses, ports and the
packet bytes are in `config.yaml` (`car:`). The full first-day checklist: [docs/car_day.md](docs/car_day.md).
Notes for race day, from the hardware report:
- Keep the laptop on its charger (power saving adds video delay).
- Choose the driving direction on the board: the software works the same both ways.
- Measure our car first (circles left and right, speed per Speed %, video delay) and put the numbers in
  `config.yaml`; the steering limits are also corrected while driving.
### 6. Web app *(coming)*

### Settings
All settings are in `config.yaml`, with a comment on each.

### Tests
```
python -m pytest
```

## Sample videos

FPV sample videos are not stored in Git. Download them from the course's
[Drive folder](https://drive.google.com/drive/folders/1zMIV-rVv_wuREcIlwvaJFOS4YzLVBvpX?usp=sharing)
into a local `samples/` folder.

## Documents

| Document | Purpose |
|---|---|
| [docs/decisions.md](docs/decisions.md) | Every key decision and the reason for it |
| [docs/SRS.md](docs/SRS.md) | Software Requirements Specification |
| [docs/simulation_review.md](docs/simulation_review.md) | Short review of related simulators |
| [docs/simulator_design.md](docs/simulator_design.md) | Simulator design |
| [docs/perception_design.md](docs/perception_design.md) | Perception design |

## Assignment roadmap

| # | Task | Status |
|---|---|---|
| 1 | Repository, problem and scope (this README) | Done |
| 2 | SRS document | Done |
| 3 | Short review of related simulations | Done |
| 4 | Build the simulator | Done |
| 5 | Control loop in the simulator | Done |
| 6 | Overlay on real car video | First version |
| 7 | Training mechanism and benchmark | Done (results in D33-D35) |
| 8 | Testing strategy | Planned |
| 9 | Races with full recordings | Planned |
| 10 | Live demo in class | Planned |
| 11 | Summary of results | Planned |

**Deadline:** 27 December 2026.
