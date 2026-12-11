# Simulator Design

**Assignment task 4** · 2026-12-09 · Builds on [D7](decisions.md#d7-build-our-own-simulator-2026-12-09)
and the [simulation review](simulation_review.md)

> **Status (2026-12-11):** built, with car physics and a realistic video link (D41).
> **Earlier status (2026-12-10):** built. Random tracks, camera rendering, car model, latency, image effects,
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
*(Since 2026-12-11, decision D41: a dynamic model; `racer/sim/vehicle.py`. The old kinematic model is
still there: `model: kinematic`.)*

A **dynamic single-track ("bicycle") model** in SI units, stepped every 4 ms:
- **Steering servo:** Wheel % -> angle, with a maximum per side (0% full left, 100% full right), a limited
  rate and a short lag, play in the linkage, a trim error (the car pulls to one side), and optionally the
  car's steering gyro (counter-steers against the yaw rate).
- **Motor:** a brushed DC motor driven by PWM: force falls linearly with speed (back-EMF); below a dead zone
  it does not turn; driven slower than the car rolls, it brakes partly. The battery runs down over the run.
- **Resistance:** rolling and drivetrain friction, and air drag (negligible at this size: about 1% of the
  rolling resistance at full speed, kept for completeness).
- **Tyres:** lateral force from the slip angle (simplified Pacejka), saturating at the grip limit mu x load.
  Too fast into a turn: the car runs wide (understeer); full throttle in a turn on a slippery board: the rear
  slides (rear-wheel drive; the drive force and the side force share the rear tyres' grip). Load moves to the
  rear when accelerating.
- **Body:** mass and yaw inertia; lateral speed and yaw rate integrated with a linearly implicit Euler step
  (stable with the stiff forces of a 34 g car); below a few cm/s it blends into the kinematic model.

Values (`CarParams`, drawn per run around the measured and published numbers): wheelbase 4.2-4.6 cm,
tightest turning radius 11.5-14.7 cm with up to 16% left/right difference, 30-40 g, top speed in one of the
car's three modes (1.7, 2.5 or 3 km/h, +-10%), motor time constant 0.2-0.5 s, dead zone 5-20%, grip 0.35-0.9,
servo 250-600 deg/s with 0-1.5 degrees of play and +-2.5 degrees of trim, gyro in half the runs.
Checks (tests/test_vehicle.py): top speed, dead zone, the slow full-lock circle equals the kinematic one,
faster turns run wider, low grip + full throttle slides, the car stops when left alone.

### 4. Latency and the video link
The car's camera sends 1280 x 720 at **20 frames per second** over WiFi. Every frame arrives after the
car's delay (0.15-0.23 s) plus a random extra (mean 5-40 ms); 0-5% of frames never arrive, and now and then
the stream stalls for 0.15-0.4 s. The control loop decides only when a new frame arrives (like the real
loop), and measures time between frames by their capture time (the stream's timestamps), not their arrival.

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
- Collisions, bumps of the mat (only as camera wobble), body roll, wheel spin dynamics.
