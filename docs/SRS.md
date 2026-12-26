# Software Requirements Specification (SRS)

**Project:** The Amazing Race, a self-driving FPV RC car · **Version:** 2.0 (26 Dec 2026), final

## 1. Introduction

**Purpose.** What the system must do and how we check it.

**Scope.** A laptop program that drives a mini FPV RC car around a track by itself, using only the car's camera.
Goal: as many laps as possible in one minute without leaving the track. The same program also drives our simulator.

**Words we use**

| Word | Meaning |
|---|---|
| FPV | the video from the camera on the car's roof |
| Board | the track: a flat board with two edge lines and a dashed middle line |
| Yellow line | the road's middle as the program finds it, drawn in yellow |
| Wheel | steering, 0-100%. 50% = straight, above 50% = right, below = left |
| Speed | throttle, 0-100%, forward only |
| Run | one timed drive, 1 minute by default |
| Exit | a wheel crosses the outer edge of an edge line |
| Camera height | our unit of distance: the camera's height above the floor (3.2 cm) |

**References:** the assignment *Ex4: The Amazing Race*; the course's starting point
[naomital/my-car-control](https://github.com/naomital/my-car-control).

## 2. Overview

```
 video source ──▶ perception ──▶ control ──▶ commands ──▶ car / simulator
 (car, simulator,      │             │
  or a video file)     └── overlay ──┴──▶ recorder (videos + CSV), web page
```
The same perception and control run on all three sources. Only the source and where the commands go change.

| Mode | Video from | Commands to | For |
|---|---|---|---|
| Real car | the car (UDP video) | the car (UDP packets) | races and the demo |
| Simulator | the simulator | the simulator | design, training, testing |
| Video | a recorded file | nowhere | checking perception and the overlay |

**Users:** any student (installs, runs, watches) and our team (tunes and tests).
**Environment:** a Windows laptop without a GPU, Python 3.10+, connected to the car's WiFi.
**Constraints:** Python; no human in the loop during a run; forward only; simple to install and use (KISS); deadline 27 Dec 2026.
**Assumptions:** the board is flat and has two edge lines and a dashed middle line in a color different from the board;
the camera is fixed to the car; commands go as UDP packets as in the starting point; the car streams video over UDP
only (if it fails, the program says so and does not drive); address and ports are set in `config.yaml`.

## 3. Functional requirements

**FR-1 Video input**
- FR-1.1 Read video from the car (its UDP stream), the simulator, or a file.
- FR-1.2 All sources give frames to the rest of the program in the same way.
- FR-1.3 The car's address and ports are in the settings file.

**FR-2 Perception**
- FR-2.1 Find the road's middle in every frame (the yellow line), in real distances.
- FR-2.2 Find the two edge lines and tell which is left and which is right.
- FR-2.3 No colors or sizes written into the code for one board; each board's color is in its own settings file.
- FR-2.4 Look only at the board, a few camera heights ahead.
- FR-2.5 Tell dashes from other marks; the yellow line never goes onto the floor.
- FR-2.6 Report where the line came from (dashes, edges, none) and how much floor is ahead.
- FR-2.7 Measure the car's own motion from how the dashes move.

**FR-3 Control**
- FR-3.1 Compute Wheel and Speed for every frame.
- FR-3.2 Steering: aim at a point on the yellow line (pure pursuit). The point is further ahead at higher speed.
- FR-3.3 Speed: slow for bends seen ahead and when unsure, faster on straights, more throttle at full lock.
- FR-3.4 Limit how fast Wheel and Speed change.
- FR-3.5 Make up for the video delay: steer from where the car will be when the command acts.
- FR-3.6 All controller settings come from settings files (`config.yaml`, `boards/`, `trained/`).
- FR-3.7 Inside a band around the yellow line (wider at higher speed) the car only lines up, with no correction toward it.

**FR-4 Commands**
- FR-4.1 Wheel 0-100% (50% = straight), Speed 0-100% forward.
- FR-4.2 Real car: send the current command at least 20 times a second, even with no new frame.
- FR-4.3 Simulator: apply the command to the simulated car.

**FR-5 Overlay**
- FR-5.1 Draw the yellow line on the video.
- FR-5.2 Show the commands as text, e.g. `Wheel 55%`, `Speed 14%`.
- FR-5.3 Optional debug layers (top view, details).

**FR-6 Recording**
- FR-6.1 Every run gets its own time-stamped folder.
- FR-6.2 It holds the original video, the overlay video and a CSV.
- FR-6.3 The CSV has one row per original video frame: `time, frame, wheel, speed`.

**FR-7 Safety**
- FR-7.1 Speed is 0 until Go.
- FR-7.2 The car stops when: there is no video for 0.5 s, the line is lost for 0.7 s, the floor is right in front,
  the web page stops answering, Stop is pressed, or the program closes.
- FR-7.3 A run ends by itself when its time is up.

**FR-8 Lap counting**
- FR-8.1 Simulator: laps counted exactly.
- FR-8.2 Real car: laps counted from a video filmed from above (`tools/count_laps.py`).

**FR-9 Web page**
- FR-9.1 One web page in the laptop's browser.
- FR-9.2 Choose the board and the time limit, Connect, Go, Stop, Finish (also keys G, Space, Q).
  It shows the live overlay video, the timer, Wheel and Speed, and at the end what happened and the run's files.
- FR-9.3 It works on a small screen too.

**FR-10 Simulator**
- FR-10.1 Random tracks in different colors, widths and shapes.
- FR-10.2 Real boards from photos, at true size.
- FR-10.3 A camera model set from the real camera.
- FR-10.4 A car model with the real car's numbers.
- FR-10.5 Video delay, lost frames, noise, blur and glare.
- FR-10.6 Count laps and exits.
- FR-10.7 Every random track comes back the same from its seed.

**FR-11 Training**
- FR-11.1 Search for the best controller settings in the simulator (`tools/train.py`).
- FR-11.2 The score rewards laps per minute and punishes exits hard.
- FR-11.3 The result is a settings file the controller reads.
- FR-11.4 Same seed, same result.

**FR-12 Benchmark**
- FR-12.1 Simulator: 20 tracks training never sees; report laps per minute, exits, distance from the middle.
- FR-12.2 Real car: laps per minute and exits in 1-minute runs filmed from above; replays of recorded drives.
- FR-12.3 Results saved to files, to compare over time.

**FR-13 Calibration**
- FR-13.1 Camera: a tool that finds the camera's tilt and lens and saves a profile.
- FR-13.2 Car: a short drive that measures speed per Speed %, the dead zone and the turning circles.

## 4. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 | At least 15 decisions per second on our laptop |
| NFR-2 | At most 50 ms per frame (median) |
| NFR-3 | A student outside the team installs and runs it in 10 minutes: one install command, one run command |
| NFR-4 | All settings in readable settings files |
| NFR-5 | Nothing written into the code for one specific board |
| NFR-6 | Lost or broken frames do not crash the program |
| NFR-7 | Perception, control, simulator and web page are separate parts; simulator and car share the same loop |
| NFR-8 | Runs on Windows |

## 5. Acceptance

| What | How we check | Result |
|---|---|---|
| Pass bar: one lap under 60 s, no exit | the real car on the board | a lap takes about 14 s |
| Main goal: most laps in 60 s, no exit | 1-minute runs on the pink board | about 4.3 laps per minute, no exits |
| FR-2, FR-12.1 | the simulator benchmark | done ([training_and_benchmark.md](training_and_benchmark.md)) |
| FR-5, FR-6 | a run on the real car | both videos and the CSV, one row per frame ([races/](../races/)) |
| FR-7 | Stop, Finish, close the page, cut the video | Stop and Finish by hand; lost video and lost page in the unit tests |
| FR-9 | go through the web page | every control works |
| NFR-1, NFR-2 | built-in timing on our laptop | about 22 decisions per second, about 38 ms per frame |
| NFR-3 | follow the README | one install command, one run command |

## 6. Out of scope
Obstacles and other cars, driving in reverse, mapping, a phone app, manual driving as part of the solution (testing only).
