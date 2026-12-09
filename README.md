# The Amazing Race: Autonomous FPV RC Car

An end-to-end system that drives a mini FPV RC car around a track on its own.
The car streams video from its roof camera, a laptop works out where the track goes
and sends back steering and speed commands, and the car completes as many laps as it can
in one minute without leaving the track.

> **Status:** planning. The scope and key decisions are settled (see [docs/decisions.md](docs/decisions.md)).
> No code yet. The user guide below will grow as each part is built.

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

*To be written as the system is built.* It will cover:

1. Installing (Windows, Python).
2. Connecting the laptop to the car's WiFi.
3. Opening the web app in your browser.
4. Running in the simulator.
5. Running on the real car.
6. Finding the recordings (videos and CSV).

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
| 4 | Build the simulator | Designed |
| 5 | Control loop in the simulator | Planned |
| 6 | Overlay on real car video | Planned |
| 7 | Training mechanism and benchmark | Planned |
| 8 | Testing strategy | Planned |
| 9 | Races with full recordings | Planned |
| 10 | Live demo in class | Planned |
| 11 | Summary of results | Planned |

**Deadline:** 27 December 2026.
