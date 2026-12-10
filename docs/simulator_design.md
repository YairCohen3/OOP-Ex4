# Simulator Design

**Assignment task 4** · 2026-12-09 · Builds on [D7](decisions.md#d7-build-our-own-simulator-2026-12-09)
and the [simulation review](simulation_review.md)

> **Status (2026-12-10):** built. Random tracks, camera rendering, car model, latency, image effects,
> ground truth and both run modes work (`python run.py sim`). "Real mat" mode works for board #1
> (`python run.py sim --track tracks/board1.yaml`, decision D31).

## Purpose

A lightweight simulator, written in Python, that is as close as possible to what the real car sees
and how it moves. It is used to design, train and test the control loop before the real car is available.

## Components

### 1. Track
A track is a **closed center curve** plus a **road width**. From these, the simulator draws a top-down image of the board.

**Random track generator:**
- Smooth closed loops, including S-bends and hairpins.
- The tightest turn is never sharper than the car can make, with a safety factor.
- Both styles: dark road with light lines, and light road with dark lines. Colors are randomized within each style.
- Randomized relative to the car's size (decision D19): road width, line thickness, dash length, gap length, board size.
- Every track is reproducible from a seed.

**Realism added to the drawing** (seen in the sample videos):
- Hand-drawn lines: uneven thickness, slight wobble.
- Seam lines where board panels meet, which may cross the road.
- Look-alike markings on the road: chevrons, crosswalks, a checkered start line.
- Shadows and glare spots.

**"Real mat" mode:**
- Input: a top-down photo or video frame of a real board, such as the white board #1 video.
- The board is straightened using its four corners.
- The center curve is found from the dashes and checked by eye.

### 2. Camera
For each pixel below the horizon, the simulator computes which point on the floor that pixel sees,
and takes that point's color from the board image (OpenCV `remap`). This works because the board is flat.
Lens distortion is then applied. Above the horizon, a simple randomized background is drawn,
since perception crops it anyway (FR-2.4).

**Camera settings:** height, tilt, field of view and lens distortion, stored in a **camera profile** (decision D17).

**Calibration without measurements:** fit the simulated camera's settings until a simulated frame
lines up with a real frame of the same kind of view. The car's known size serves as the ruler.

**Image effects:** noise, motion blur, brightness changes and glare.
Each is randomized per run.

### 3. Car
A **kinematic bicycle model**: position, heading and speed, updated every time step.
- **Wheel %** sets the steering angle: 50% is straight, and 0% and 100% are full left and full right.
- **Speed %** sets a target speed. The actual speed approaches it gradually (acceleration limit).

The parameters are the wheelbase, maximum steering angle, maximum speed and acceleration.
Until the real car is calibrated (FR-13.2), each run draws them at random from a plausible range,
so the controller becomes robust to the unknown values.

### 4. Latency
Frames reach the controller late, by a configurable delay, and commands reach the car late too.
Until the real delay is measured, it is drawn at random from a range per run.

### 5. Ground truth
The simulator always knows the car's exact position, so it:
- detects exits: any wheel outside the outer edge of an edge line (D10);
- counts laps exactly (FR-8.1);
- measures the distance from the center line, for the benchmark (FR-12.1).

### 6. Run modes
| Mode | Speed | Used for |
|---|---|---|
| **Real time** | 1× | Watching in the web app; testing the full loop |
| **Fast** (no display) | As fast as the CPU allows | Training and benchmark runs |

## Interfaces
The simulator plugs into the system through the same two interfaces as the real car (SRS 2.1):
- **Video source:** returns the next frame.
- **Command output:** receives Wheel and Speed.

The perception and control code cannot tell whether it is driving the simulator or the real car.

## Validation: is it close enough to reality?
1. **Side by side:** a simulated frame next to a real FPV frame, with the same camera profile.
   *Done for the white board:* road convergence, dash size and spacing and the horizon match closely.
2. **Same perception, same output:** run the perception code on real and simulated frames and compare the results
   (detected center line, road width, visible length).
3. **After the car arrives:** send the same command sequence to the real and the simulated car, and compare the paths.

## Out of scope for the simulator
- 3D objects above the floor (people, furniture). Perception crops above the road.
- Skidding, collisions and complex physics. A simple slip factor may be added if the real car needs it.
