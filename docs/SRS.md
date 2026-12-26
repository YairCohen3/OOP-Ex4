# Software Requirements Specification (SRS)

**Project:** The Amazing Race: Autonomous FPV RC Car
**Version:** 2.0 (2026-12-26), the final version
**Related:** [README](../README.md) · [Decision log](decisions.md)

---

## 1. Introduction

### 1.1 Purpose
This document defines what the system must do and how well it must do it.
Every requirement has an ID, and section 5 says how each one is verified.

### 1.2 Scope
A laptop application that drives a mini FPV RC car around a track mat autonomously,
using only the car's camera feed. The goal is as many laps as possible in 1 minute
without leaving the track. The same application drives a simulator,
which is used for design, training and testing before moving to the real car.

### 1.3 Definitions

| Term | Meaning |
|---|---|
| FPV | First-person view: the video from the camera on the car's roof |
| Track mat | A flat mat with a road: two edge lines and a dashed center line, in any colors |
| Center line | The dashed line in the middle of the road. The car follows it |
| Edge lines | The two lines that bound the road |
| BEV | Bird's-eye view: the camera image transformed to a top-down view, measured in real distances |
| Wheel | Steering command, 0–100%. **50% = straight**, above 50% = right, below 50% = left |
| Speed | Throttle command, 0–100%, forward only. 0% = stopped |
| Run | One timed attempt, 60 seconds by default |
| Lap | One full circuit of the track |
| Exit | A wheel crosses the outer edge of an edge line. The run fails |
| Source | Where video comes from: the real car, the simulator, or a recorded video file |

### 1.4 References
- Assignment: *Ex4: The Amazing Race: Real-time Autonomous Control of RC cars*.
- Course starting point: [naomital/my-car-control](https://github.com/naomital/my-car-control)
  (video over RTSP, commands as UDP packets).
- [Decision log](decisions.md): the reasons behind the choices in this document.

---

## 2. Overall description

### 2.1 Product overview

```
            ┌───────────────── Laptop ─────────────────┐
 Source ──▶ │ Perception ─▶ Controller ─▶ Command output│ ──▶ Car / Simulator
 (car, sim, │      │             │                      │
  or file)  │      └── Overlay ──┴──▶ Recorder (videos, CSV)
            │                    └──▶ Web UI (laptop browser)
            └───────────────────────────────────────────┘
```

The perception and control pipeline is **identical** for all sources.
Only the source and the command output change.

### 2.2 Operating modes
| Mode | Source | Commands go to | Used for |
|---|---|---|---|
| **Simulation** | Simulator | Simulator | Design, training, testing |
| **Real car** | Car camera (UDP video) | Car (UDP) | Races and the class demo |
| **Video** | Recorded video file | Nowhere (shown and recorded only) | Overlay on real videos, perception testing |

### 2.3 Users
- **Operator:** any student, not necessarily from CS. Installs the system, starts and stops runs, and views results.
- **Developers:** the team. Calibrates, trains and tests.

### 2.4 Operating environment
- Windows 10/11 laptop without a dedicated GPU. Python 3.10 or newer.
- The laptop joins the car's WiFi network.
- The web UI runs in the laptop's own browser.

### 2.5 Constraints
- C1: Python.
- C2: No human in the loop during a run. All steering and speed decisions are made by the software.
- C3: Forward driving only, no reverse.
- C4: KISS. Simple to install, run and understand.
- C5: Deadline 27 December 2026.

### 2.6 Assumptions
- A1: Every track has a uniform road surface, two edge lines and a dashed center line,
  all contrasting with the road. Colors, widths and shapes may vary.
- A2: The mat lies on the floor indoors. It may have small waves and wrinkles, and lighting may cause glare.
- A3: Commands go to the car as UDP packets, as in the course's starting point (`racer/car/link.py`).
  Video comes from the car's own UDP stream (`racer/sources/udp.py`, about 0.3 s late); RTSP (0.95 s late) is a fallback.
  The address, ports and video settings are in `config.yaml`.
- A4: The camera is fixed to the car. Its height and tilt do not change during a run.
- A5: The car is a 1/64-scale FPV mini car with a roof WiFi camera (1280×720, 25 fps). The boards are a white and a pink
  board with black lines, about 100 × 70 cm.

---

## 3. Functional requirements

### FR-1 Video input
- **FR-1.1** Read video from the real car (UDP stream, RTSP as a fallback), from the simulator, or from a video file.
- **FR-1.2** All sources provide frames to the rest of the system through the same interface.
- **FR-1.3** The car's address, port and video URL are set in a configuration file.

### FR-2 Perception
- **FR-2.1** Detect the dashed center line in each frame and represent it as a smooth curve in BEV (real distances).
- **FR-2.2** Detect the edge lines and use them as a backup when the center line is not found.
- **FR-2.3** No hard-coded colors or sizes (road width, dash length, board size). Detection adapts to the track,
  for example by sampling the road color at the start of a run.
- **FR-2.4** Ignore the part of the frame above the road (horizon and background).
- **FR-2.5** Tell dashes of the center line apart from other markings on the road
  (chevrons, crosswalks, the start line, curbs) by shape, size and alignment.
- **FR-2.7** Measure the car's own motion between frames (distance and turn) from how the dashes move (D34).
- **FR-2.6** Report, for every frame: the center curve, the **visible length** of the line (in cm),
  and a **confidence** value.

### FR-3 Control
- **FR-3.1** Compute Wheel and Speed for every processed frame.
- **FR-3.2** Steering: Pure Pursuit toward a point on the center curve at lookahead distance L.
  L grows with speed. The result is a curvature, turned into Wheel % through the car's tightest curvature to
  that side; left and right limits are separate and corrected while driving (decision D36).
- **FR-3.3** Speed: a target in real units (camera heights per second), the minimum of a maximum speed, a
  **visibility limit** (the end of the visible line is at least a reaction time away) and a **turn limit**
  (from the tightest bend within a planning distance). A regulator turns it into Speed %, using the speed
  measured from the camera (FR-2.7, decision D34).
- **FR-3.4** Limit how fast Wheel and Speed can change between frames.
- **FR-3.5** Compensate for the measured video latency: steer from where the car will be when the command acts
  (decision D39).
- **FR-3.6** All controller parameters are read from a parameter file, which training produces.
- **FR-3.7** Inside a band around the line (wider at higher speed) the car only lines up with the line and makes no
  correction toward it. This keeps it from zigzagging.

### FR-4 Command output
- **FR-4.1** Wheel in the range 0–100% (50% = straight) and Speed in the range 0–100% (forward only).
- **FR-4.2** In Real car mode, send the current command to the car at least 20 times per second,
  even if no new frame has arrived.
- **FR-4.3** In Simulation mode, apply the command to the simulated car.

### FR-5 Overlay
- **FR-5.1** Draw the detected center line on the video **in yellow**.
- **FR-5.2** Display the current commands as text, for example `Wheel: 55%` and `Speed: 60%`.
- **FR-5.3** Optionally show debug layers (edge lines, lookahead point, BEV view), switchable on and off.

### FR-6 Recording
- **FR-6.1** Every run is saved in its own time-stamped folder.
- **FR-6.2** The folder contains the **original video**, the **overlay video**, and a **CSV file**.
- **FR-6.3** The CSV has one row per original video frame, at the original frame rate, with the columns
  `time, frame, wheel, speed`. `time` is in seconds from the start of the run.

### FR-7 Safety
- **FR-7.1** Speed is 0 until the operator presses Start.
- **FR-7.2** For a short while without a detected line, the car follows the line remembered from earlier frames
  (decision D39). When no line is known for more than 0.5 s, the car crawls and steers toward where the line
  was last seen, for at most a set time (`recovery_time`), until the line is back in view; then it stops
  (decision D29). The car stops (Speed 0, Wheel 50%) at once if:
  - no video arrives for more than 0.5 s, or
  - the operator presses Stop, or
  - the application closes.
- **FR-7.3** A run ends automatically when its time is up (60 s by default, configurable).

### FR-8 Lap counting
- **FR-8.1** In Simulation mode, count laps exactly from the car's known position.
- **FR-8.2** In Real car mode, count laps from a video filmed from above (`tools/count_laps.py`).
  (The real boards have no start line to detect.)

### FR-9 Web UI
- **FR-9.1** A single web page, opened in the laptop's browser.
- **FR-9.2** It offers: the board (white or pink), the time limit (1 minute or none), self-driving or manual,
  Connect, Go, Stop and Finish (also keys G, Space, Q). It shows the live overlay video, the timer,
  Wheel and Speed, and at the end what happened and the run's files.
- **FR-9.3** The page is responsive, so it is usable on a small screen.
  This keeps a future phone option open without extra work.

### FR-10 Simulator
- **FR-10.1** Generate random tracks in both styles (dark road with light lines, light road with dark lines): road and line colors, road width, line thickness,
  dash length and spacing, track shape (gentle and sharp turns).
- **FR-10.2** "Real mat" mode: build a track from a top-down photo of a real mat.
- **FR-10.3** Render the FPV view with a camera model (height, tilt, field of view) that is
  configurable and calibrated from the real videos.
- **FR-10.4** Move the car with a simple motion model whose parameters
  (turning radius per Wheel %, speed per Speed %) are configurable and calibrated from the real car.
- **FR-10.5** Model video latency (configurable delay), lens distortion, image noise, motion blur,
  glare and lighting changes.
- **FR-10.6** Detect exits (see 1.3) and count laps. Every exit is counted and the run continues, unless the car
  is far from the track (decision D37).
- **FR-10.7** Every random track is reproducible from a seed.

### FR-11 Training
- **FR-11.1** Automatically search for the best controller parameters by running the simulator
  on a set of training tracks (`tools/train.py`, a cross-entropy search, decision D30).
- **FR-11.2** The score rewards laps per minute and penalizes exits heavily.
- **FR-11.3** The output is a parameter file that the controller reads (FR-3.6).
- **FR-11.4** Training is reproducible: the same seed gives the same result.

### FR-12 Benchmark
- **FR-12.1** **Simulation:** run on a fixed set of 20 held-out tracks that training never uses. Report:
  - laps per minute,
  - number of exits,
  - mean and maximum distance from the center line.
- **FR-12.2** **Real car:** laps per minute and exits in 1-minute runs filmed from above, and replays of
  recorded drives through the current code (`tools/replay_check.py`).
- **FR-12.3** Results are saved to a file, so runs can be compared over time.

### FR-13 Calibration tools
- **FR-13.1** Camera calibration: estimate and correct the lens distortion, and compute the BEV transform,
  from frames of the real video. The result is saved as a **camera profile** for that car.
- **FR-13.2** Command calibration: a short guided session on the real car that measures
  turning radius per Wheel % and speed per Speed %, and the video latency.
  The results update the simulator (FR-10.3–10.5).

---

## 4. Non-functional requirements

| ID | Category | Requirement |
|---|---|---|
| NFR-1 | Performance | Process at least **15 frames per second** on the team's laptop |
| NFR-2 | Performance | Processing time per frame of at most **50 ms** (median), measured by built-in timing |
| NFR-3 | Usability | A non-CS student installs and runs a simulation within **10 minutes**: one install command and one run command, following the README |
| NFR-4 | Usability | All settings live in one readable configuration file |
| NFR-5 | Generality | No colors or sizes hard-coded for one specific mat |
| NFR-6 | Reliability | Dropped or corrupt frames do not crash the system. Video reconnects automatically |
| NFR-7 | Maintainability | Perception, control, simulator and UI are separate modules. Sim and real share the same pipeline |
| NFR-8 | Portability | Runs on Windows. Avoid Windows-only dependencies where possible |

---

## 5. Acceptance criteria

| Requirement | How we verify it | Pass when | Result |
|---|---|---|---|
| Pass bar (assignment) | Run on the given track, real car | One full lap in under 60 s with no exit | Passed: a lap takes about 14 s |
| Main goal | 1-minute runs on the pink board, real car | As many laps as possible with no exit | About 4.3 laps per minute, no exits |
| FR-2, FR-12.1, NFR-5 | Benchmark on held-out simulator tracks, in varied colors | Laps per minute and exits reported | Done (see training_and_benchmark.md) |
| FR-5, FR-6 | Run on the real car | Overlay correct; both videos and the CSV saved; one CSV row per frame | Passed (races/) |
| FR-7 | Stop, close the page, cut the video during a run | Car stops at once | Stop and Finish: by hand. Lost video and lost page: unit tests |
| FR-9 | Walk through the web page | Every control works | Passed |
| NFR-1, NFR-2 | Built-in timing on the team's laptop | ≥ 15 fps, ≤ 50 ms median | About 22 fps, about 38 ms |
| NFR-3 | A student outside the team follows the README | Running within 10 minutes | One install command, one run command |

---

## 6. Out of scope
- Obstacles and other cars.
- Driving in reverse (see decision D14).
- Mapping, localization and depth estimation.
- A dedicated phone app (see decision D11).
- Manual driving as part of the solution (testing only).
