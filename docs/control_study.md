# Control study: how to steer, how fast, and how to get back (decisions D40, D43)

> **Round 2 (D43, 2026-12-11):** the whole study was run again on the simulator with car physics and a realistic
> video link (D41). Results and the new choice: [section 8](#8-round-2-the-simulator-with-physics-d43).
> Sections 1-7 are round 1 (kinematic car).

**Question:** which way of deciding steering and speed gives the most laps without leaving the track,
on the real boards and on any similar surface, with the real car's numbers (D36)?
**Tool:** `python tools/control_study.py calibrate | tune | compare | recovery | validate`
(raw results in `runs/study/`).

## 1. Method

Comparing methods fairly needs many runs, and a full simulator run costs about 1.5 s of computer time per
second driven (rendering every camera frame and running the real perception on it). So the study has three stages:

1. **Fast mode** (`racer/sim/fast.py`, about 80 times faster). No pictures: what perception would report is
   modelled from the true track. The geometry is exact: every dash goes through the simulated camera (with its
   tilt error and wobble) into the picture and back to the floor through the camera profile perception uses, so
   only what is in view is seen, and far points are distorted as in reality. On top come the imperfections
   measured on the real perception: noise growing with distance, the found line ending early, frames without a
   line, and now and then a wrong dash chained on. Same line memory, odometry, controller, car model and delays.
   *Check:* on the boards, fast mode gives the same laps per minute and the same ranking of methods as the full
   simulator, but fewer exits: some perception failures of the full simulator are not in the model. So every
   choice is checked at the end in the full simulator.
2. **Tuning, then a test on unseen tracks** (fast mode). Each method's settings were searched (cross-entropy
   search, 6 rounds x 10 tries) on 32 training tracks x 40 s, with a random car each (turning radius
   11.5-14.7 cm, left/right skew, delay 0.15-0.23 s, camera errors). Score: runs without an exit first, then laps per
   minute. Then the test: the two real boards in both directions (3 cars each) and 24 tracks never used in training,
   in the three surface styles (light, dark with colorful patches and curbs, random colors), 40 s each.
3. **The full simulator** for the best candidates and the current setting: 24 runs of 60 s (the 12 board runs
   and 12 unseen tracks, 4 of each surface style), with the class pass bar measured directly: **a full lap in
   under 60 s before any exit**.

A first tuning round with 16 training tracks x 25 s and a lighter exit penalty **over-fitted**: the methods looked
excellent on their training tracks and lost to the current setting on the test (table 2a). The final round used
32 tracks x 40 s, a heavier exit penalty, and started every method from the current trained settings.

## 2. Methods compared

**Steering** (all get the line moved to where the car will be after the video delay, D39, and turn their
answer into Wheel % through the car's tightest curvature to each side, D36):

| Method | Idea | Known from |
|---|---|---|
| Pure Pursuit | aim at the point of the line L ahead; drive the arc through it | the most common geometric tracker |
| Stanley | heading error + atan(k x cross-track error / (soft + speed)), at the front axle | Stanford, DARPA Grand Challenge 2005 |
| State feedback | the line's curvature (feedforward) + gains on the sideways offset and heading error, set by a settling distance | lane-keeping control |
| Sampling MPC | try 121 two-step steering plans in a model of the car (with its steering lag) for about 1 s; take the first step of the plan that stays closest to the line and ends aligned with it | model-predictive control, sampling style |

**Speed:**

| Method | Idea |
|---|---|
| Limits (D34) | the smallest of max speed, "reach the end of the visible line no sooner than a reaction time", and a turn limit from the tightest bend ahead |
| Speed profile | along the line ahead: in every point the speed its curvature allows, a crawl where it bends more than the car can, and past the end of what is seen the speed for the car's own tightest turn (the unseen line may turn that sharply); then a backward pass so the car can always slow down in time (v² <= v_next² + 2 x decel x distance). The standard forward-backward method of racing speed planning |

## 3. Results

### 2a. First round (fast mode, unseen tracks, 36 runs x 40 s): over-fitted

| Method | Runs without exit | Exits | Laps/min |
|---|---|---|---|
| Current setting (trained earlier) | **31/36** | **5** | 1.54 |
| Pure Pursuit + profile | 16/36 | 58 | 3.79 |
| MPC + profile | 21/36 | 36 | 3.53 |
| State feedback + limits | 15/36 | 32 | 2.20 |
| Stanley + limits | 2/36 | 61 | 0.56 |

### 2b. Final round (fast mode, unseen tracks: 12 board runs + 24 random tracks, 40 s)

| Method | Runs without exit | Exits | Laps/min | Boards: runs without exit | Boards: laps/min |
|---|---|---|---|---|---|
| Current setting | 31/36 | 5 | 1.54 | 10/12 | 0.98 |
| Pure Pursuit + limits | 32/36 | 4 | 1.41 | 8/12 | 0.88 |
| **Pure Pursuit + profile** | **33/36** | **3** | 1.60 | **12/12** | 0.98 |
| MPC + limits | 30/36 | 8 | 1.32 | 8/12 | 0.94 |
| **MPC + profile** | 28/36 | 11 | **2.54** | 8/12 | **1.72** |
| State feedback + limits | 26/36 | 11 | 1.23 | 7/12 | 0.82 |

| Stanley + limits (line fit fixed, tuned again) | 25/36 | 16 | 1.11 | 6/12 | 0.85 |
| State feedback + limits (line fit fixed, tuned again) | 23/36 | 17 | 1.65 | 5/12 | 1.22 |

Stanley and state feedback improved a lot once the line near the car was read correctly (Stanley: 2/36 runs
without exit in the first round), but they still trail Pure Pursuit and MPC, and on the boards they never
completed a first lap before an exit.

### 3. Full simulator, 24 runs x 60 s (12 board runs, 12 unseen tracks of all 3 surfaces)

| Setting | **Full lap < 60 s before any exit** | Laps before the first exit (mean) | Laps/min | Exits | Runs stopped far off |
|---|---|---|---|---|---|
| Current setting (Pure Pursuit + limits, stop when lost) | 7/24 | 0.58 | 1.32 | 8 | 2 |
| Pure Pursuit + profile (stop when lost) | 7/24 | 0.50 | 1.20 | 11 | 3 |
| **MPC + profile + turn back when lost (chosen)** | **9/24** | **0.88** | **2.46** | 41 | 6 |

By surface (full lap < 60 s before any exit / laps per minute):

| Setting | Boards (12) | Light (4) | Dark (4) | Random colors (4) |
|---|---|---|---|---|
| Current setting | 3 / 0.83 | 1 / 2.34 | 2 / 1.86 | 1 / 1.22 |
| Chosen | **4 / 1.82** | **2 / 3.80** | 2 / **3.52** | 1 / **1.97** |

Earlier 40 s full-simulator runs (before the stall fix of section 4) gave the same picture: MPC + profile
10/24 first laps under 40 s before any exit against 5/24 for the current setting and for Pure Pursuit + profile.

The number of exits rises with the chosen setting because **it keeps driving** after a problem, as agreed
(a car that stops, stops for good: the camera cannot see the line from where it stands). With "stop when lost",
the same MPC + profile had 13 exits and 1.91 laps/min in 40 s runs.

## 4. Getting back to the track

480 starting situations (fast mode): 5 kinds, at 6 places on each of 8 tracks, to both sides of the line, 10 s each.
"Back" = all wheels inside, within 0.5 camera heights of the line, heading along it.

| When no line is seen or remembered | Drifting (1.0 off, 20°) | On the edge (1.6, 30°) | Off, facing in (2.2, -30°) | Sharp angle (0, 60°) | Off, going out (2.0, 45°) | All |
|---|---|---|---|---|---|---|
| Stop | 67% | 55% | 84% | 29% | 22% | 52% |
| Turn back 1.5 s | 84% | 64% | 91% | 52% | 46% | 68% |
| Turn back 4 s | 90% | 78% | 94% | 64% | 66% | 79% |
| Turn back 4 s, slower | 84% | 67% | 91% | 47% | 42% | 67% |
| **Turn back 8 s, 30%** | **91%** | **79%** | **94%** | **70%** | **72%** | **82%** |

The line memory made no difference here (it is empty at a start), and a longer memory (50 frames instead of 20)
made no difference in the full simulator either. Turning back means full lock toward the side where the line was
last seen, at a steady crawl; it stops after 8 s without finding the line.

**Two problems found on the way and fixed:**
- **Stalling.** The speed regulator could lower the throttle into the motor's dead zone (below some Speed % the
  car does not move) and the car stood still for good. Now, if the car stands still while it should move, the
  lowest Speed % used is raised until it moves (learned, and kept).
- **Stuck in tight corners.** On the boards' sharpest corners the line leaves the side of the picture; when the
  remembered line ran out, the car stopped on the line, could not see it, and stayed there. Turning back toward the
  side where the line was last seen gets it going again.

## 5. Why the methods differ

- **The camera does not see the first 2 camera heights (6-7 cm) in front of the car.** Stanley reads the line at
  the front axle, and state feedback near the car: both must extend the line back to where it is not seen. The first
  version fitted x as a function of y, which fails in sharp turns that go sideways (it even gave the wrong turning
  direction); fitting x and y each along the line fixed that (tested). Even so, both rely on a part of the line
  that is extrapolated, not seen, and they stayed behind (table 2b).
- **Pure Pursuit** only needs one point L ahead, which is in view: robust, but it cuts corners and reacts late.
- **MPC** uses the whole visible line and a model of the car with its steering lag and limits. It starts turning
  in time for the turn the car can actually make, and does not over-steer when the line bends more than the car
  can. That is where its extra speed comes from.
- **The speed profile** plans for the whole visible line, and for the worst the unseen line could do (as tight as
  the car can turn). With the limits method the car often crawls through every sharp corner; with the profile it
  slows down only as much as needed, in time.
- **No tyre slip**: at these speeds (about 13 cm/s) the sideways acceleration in the tightest turn is about
  0.1 m/s², far below what the tyres hold. So the speed limit in turns comes from the video delay and from what the
  camera can see, not from grip, and the simulator's kinematic car is the right model. On the real car this should be
  checked in the first drive.

## 6. Decision

**MPC steering + speed profile + turn back toward the line when it is lost** is the default
(`trained/control.yaml`; methods and their settings also in `config.yaml`). It has the most full laps under 60 s
before any exit (9/24 against 7/24), more laps before the first exit (0.88 against 0.58) and about twice the laps per
minute (2.46 against 1.32), on every surface.

Pure Pursuit + profile was the safest in fast mode (33/36 runs without exit, all 12 board runs) but not in the full
simulator, where perception failures dominate. It stays one setting away (`steering: pursuit`).

## 7. What limits the car now

In the full simulator, fewer than half the runs reach the class pass bar, whatever the controller. The causes, from
the runs:
1. **The car's turning radius** (about 13 cm) is about the radius of the boards' turns, and some corners are much
   tighter (6-12 cm). The car cannot follow the line there at any speed. Driving wider in the lane (D38) is the
   way, but it needs the whole turn in view.
2. **The camera's view in tight corners**: the line leaves the side of the picture.
3. **Perception on some surfaces**: on a few random-color and light tracks the line is not found at all from some
   start places (a static check over 45 unseen tracks x 4 places: 84% right, 11% partly wrong, 4% not found).

These are the next things to improve; the real car's own numbers (turning circle each way, speed, delay) come first,
because they decide all of the above.

## Sources
- A critical evaluation of Pure Pursuit, MPC and MPCC (MATEC Web of Conferences, 2024): Pure Pursuit degrades most
  with noise and delay; MPC handles disturbances best.
- Formula Student stacks (e.g. FRED-003C, arXiv 2504.18439): Stanley tracks closely but overshoots; Pure Pursuit
  is more forgiving.
- Forward-backward speed profiles (e.g. arXiv 1902.00606; Piazza et al., IEEE RA-L 2026): curvature limit, then a
  backward pass for braking.
- Sampling-based MPC / MPPI on small racing cars (TU Delft thesis, 2026): fans of control sequences scored in a
  model.


## 8. Round 2: the simulator with physics (D43)

**What changed in the simulator** (D41): tyres with a grip limit, a DC motor with a dead zone and braking, a servo
with rate, play and trim, the steering gyro, a battery running down, 20 frames per second with lost and late frames.

**What changed in the method:** the score is now *clean laps per minute* (laps before the first exit, per minute
of the run); the speed regulator's settings are searched too; each method was tried with and without a learned
motor feedforward (the controller learns the motor's dead zone and speed per Speed % while driving and starts from
there, the regulator only trims).

**Fast mode, unseen tracks (12 board runs + 24 random tracks, 40 s):**

| Method | Runs without exit | Exits | Laps/min | Clean laps/min |
|---|---|---|---|---|
| Previous setting (D40) | 20/36 | 22 | 1.65 | 1.30 |
| **MPC + profile** | **33/36** | 8 | 1.82 | **1.75** |
| MPC + profile + feedforward | 30/36 | 7 | 1.63 | 1.49 |
| MPC + limits | 33/36 | 6 | 1.33 | 1.30 |
| Pure Pursuit + profile | 19/36 | 24 | 2.28 | 1.89 |
| Pure Pursuit + profile + feedforward | 28/36 | 12 | 1.39 | 1.24 |

(Before the stall and recovery fixes below, "runs without exit" counted cars that got stuck somewhere and never
left the track. After the fixes those cars keep driving, so they also leave the track more often; clean laps per
minute, the score, hardly moved.)

**Full simulator, 24 runs x 60 s (12 board runs, 12 unseen tracks of the 3 surface styles):**

| Setting | Clean laps/min | Lap < 60 s before any exit | Laps/min | Exits |
|---|---|---|---|---|
| Previous setting (D40) | 0.85 | 4/24 | 1.47 | 64 |
| **MPC + profile (chosen)** | **1.09** | **6/24** | **1.80** | **48** |
| MPC + profile + feedforward | 0.96 | 5/24 | 1.60 | 51 |

By surface, clean laps per minute (chosen / previous): boards 0.66 / 0.53, light 1.61 / 1.37, dark 1.31 / 0.64,
random colors 1.65 / 1.52.

**What the physics showed:**
- **Grip is not the limit at these speeds.** The highest sideways acceleration in any run was 1.5 m/s²; the tyres
  hold 3.5-9 m/s². No run slid. The speed in turns is limited by the video delay and what the camera sees.
- **The throttle is.** Friction adds to the motor's own dead zone: the car needs 18-50% before it moves, more at
  full lock. A regulator tuned for the old model crept up too slowly, the car stalled in tight corners, and a car
  that stops on a corner cannot see the line again. Three fixes: the controller learns the dead zone while driving;
  it sees when it stands still (odometry, or the whole picture not changing) and raises the throttle until it moves;
  and when it turns back toward a lost line, it does so with enough throttle for full lock.
- **The feedforward** (learned motor model) did not beat the plain regulator. It is kept as an option
  (`feedforward: true`): with our own car's measured dead zone and speed (D42) as its starting point it may.

**Chosen:** MPC steering + speed profile + PI speed regulator, turning back toward the line when it is lost
(`trained/control.yaml`). The tuned settings drive more slowly into turns than in round 1 (max 7 camera heights/s
= 22 cm/s; turn limit 1.1 m/s²) and keep MPC's plans short (0.8 s).
