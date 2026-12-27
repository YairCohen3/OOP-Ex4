# Software Requirements Specification (SRS)

**Project:** The Amazing Race, a self-driving FPV RC car · **Version:** 2.0 (27 Dec 2026)

## 1. Introduction
A laptop program that drives a mini FPV RC car around a track by itself, using only the car's camera.
Goal: as many laps as possible in one minute without leaving the track. The same program also drives our simulator.

| Word | Meaning |
|---|---|
| Board | the track: a flat board with two edge lines and a dashed middle line |
| Yellow line | the road's middle, as the program finds it |
| Wheel | steering 0-100%: 50% straight, above 50% right, below 50% left |
| Speed | throttle 0-100%, forward only |
| Exit | a wheel crosses the outer edge of an edge line |
| Camera height | our unit of distance: 3.2 cm |

## 2. Overview
```
video source → perception → control → commands → car / simulator
                    └──── overlay, recording, web page
```

| Mode | Video from | Commands to |
|---|---|---|
| Real car | the car (UDP) | the car (UDP) |
| Simulator | the simulator | the simulator |
| Video | a recorded file | nowhere |

**Users:** students and our team. **Environment:** a Windows laptop, Python 3.10+, on the car's WiFi.
**Constraints:** Python, no human input during a run, forward only, simple to install and use.
**Assumptions:** a flat board with two edge lines and a dashed middle line; commands as in the course's starting point;
the car's video over UDP only (if it fails, the program says so and does not drive).

## 3. Functional requirements

| ID | Requirement |
|---|---|
| FR-1 | Read video from the car, the simulator or a file, all in the same way |
| FR-2 | Find the yellow line and the two edge lines (left and right) in real distances; each board's color in its settings file, nothing written into the code; the yellow line never on the floor |
| FR-3 | Compute Wheel and Speed every frame: steer toward a point on the yellow line (pure pursuit), slow for bends, make up for the video delay, no correction inside a band around the line |
| FR-3.6 | All controller settings in settings files (`config.yaml`, `boards/`, `trained/`) |
| FR-4 | Send the current command to the car 20 times a second |
| FR-5 | Overlay: the yellow line (FR-5.1) and the commands as text, e.g. `Wheel 55%`, `Speed 14%` (FR-5.2) |
| FR-6 | Save every run: the original video, the overlay video, and a CSV with one row per frame (`time, frame, wheel, speed`) |
| FR-7 | Safety: Speed 0 until Go. The car stops when (FR-7.2): no video for 0.5 s, no line for 0.7 s, floor right in front, the web page stops answering, Stop, or the program closes |
| FR-8 | Count laps: exactly in the simulator; from a video filmed from above on the real car |
| FR-9 | A web page: board, time limit, self-driving or manual, Connect, Go, Stop, Finish; live overlay video, timer, Wheel and Speed; works on the laptop and on a phone on the same WiFi |
| FR-10 | Simulator: random tracks and the real boards; our camera and car; video delay, lost frames, noise; counts laps and exits |
| FR-11 | Training: search the best controller settings in the simulator; same seed, same result (FR-11.4) |
| FR-12 | Benchmark: 20 unseen simulator tracks (FR-12.1); on the real car, laps per minute in 1-minute runs; results saved to files (FR-12.3) |
| FR-13 | Calibration tools for the camera and for the car (FR-13.2) |

## 4. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 | At least 15 decisions per second on our laptop |
| NFR-2 | At most 50 ms per frame |
| NFR-3 | A new user installs and runs it in 10 minutes |
| NFR-4 | All settings in readable files |
| NFR-5 | Runs on Windows; lost frames do not crash it |

## 5. Acceptance

| What | Result |
|---|---|
| One lap under 60 s, no exit | a lap takes about 11 s |
| Most laps in 60 s, no exit | about 5.4 laps per minute, no exits |
| Videos and CSV saved, one row per frame | yes ([races/](../races/)) |
| Stop, Space, Finish stop the car | yes, by hand; lost line, floor ahead and closing in the unit tests |
| NFR-1, NFR-2 | about 22 decisions per second, about 38 ms per frame |
| NFR-3 | one install command, one double-click |

**Out of scope:** obstacles, other cars, reverse, maps.
