# Decision Log

Key project decisions and the reason behind each one. D1-D56: the simulator stage. R1-R10 (at the end): the real car.
When a decision changes, we update its entry and note the date and the reason.

| ID | Topic | Decision |
|---|---|---|
| D1 | Starting point | Clean slate |
| D2 | Strategy | Simulator first, short transfer to the real car at the end |
| D3 | Environment | Python on Windows |
| D4 | Documents | English. README = user guide + problem overview |
| D5 | Scope | Forward driving on the track. No obstacles, reverse or mapping |
| D6 | Generality | Any similar track mat. No hard-coded colors or sizes |
| D7 | Simulator | Build our own, with randomly generated tracks |
| D8 | Driving approach | Classical computer vision + controller. Training = automatic parameter tuning |
| D9 | Where to drive | Along the dashed center line (middle of the road) |
| D10 | Leaving the track | One wheel crossing the outer edge of an edge line |
| D11 | Web app | Web page in the laptop's browser; the laptop does all the work |
| D12 | Lap counting | Automatic via checkered start line if present, otherwise manual |
| D13 | Control design | Pure Pursuit steering; speed = minimum of a visibility limit and a sharpness limit |
| D14 | Reverse | No reverse. Lost line = slow down and stop |
| D15 | Lap target | As many laps as possible. No fixed number |
| D16 | Requirement numbers | 15 fps, 50 ms per frame, stop after 0.5 s without detection, 0 exits on 20 held-out tracks, install in 10 min |

| D17 | Car and track unknown | Support both known cameras and both known boards; camera settings are a per-car profile |
| D18 | Sample videos | Kept in a local `samples/` folder, excluded from Git |
| D19 | Track scale | No assumed sizes: road width, dash length and board size are measured on the fly |
| D20 | The car | 1/64-scale FPV mini car with the same roof camera module as the course's starting point |
| D21 | Simulator design | Planar track rendering, bicycle-model car, randomized latency and noise; see simulator_design.md |
| D22 | Build order | Perception (2a) → simulator → control in sim (2b) → training → web app → real car |
| D23 | Tools | Python 3.10+, OpenCV + NumPy, Flask, one YAML config, pytest |
| D24 | Repo layout and perception design | `run.py` + `config.yaml` + `racer/` package; perception as in perception_design.md |
| D25 | Calibration and units | Floor distances in camera heights; field of view provisional (100°) until a checkerboard calibration of our car |
| D26 | Learned dash size | Perception learns this track's dash size from long chains while driving, then accepts only similar blobs |
| D27 | Generator proportions | Random tracks use the proportions measured on the real boards (dash 6–20% of road width, 2.5–5x longer than wide) |
| D28 | Measuring in the simulator | Perception is scored against the true line only when the line is in view; driving problems are counted separately |
| D29 | Lost line | Crawl and steer toward where the line was last seen until it is back, for a limited time; then stop |
| D30 | Training method | Cross-entropy search over 9 controller parameters on training tracks; score = laps/min minus 100 per exit |
| D31 | Real mat mode | Board #1 built from the top-down video; road width set to 2.9 camera heights |
| D32 | Turns as tight as the real board | Generated turns down to radius 2.0 (board #1: 2.15); random cars always able to turn tighter (radius 1.2–1.8) |
| D33 | First training result | On unseen tracks, trained = hand-set (2/20 exits each; board #1: 3/10 each). Exits come from fast cars with long video delay |
| D34 | Speed from the camera | Odometry from the dashes; controller targets real speed (camera heights/s) with a regulator, time-based lookahead and curvature-based turn limit |
| D35 | Board #1 photo artifacts | Frames aligned precisely, car glow and plant pot removed; most board #1 exits had come from these artifacts |
---

### D1: Clean slate (2026-12-09)
Earlier AI-generated work is ignored completely. We build step by step and agree on
each decision before writing code.

### D2: Simulator first (2026-12-09)
All design, training and testing happen in a simulator that is as close to reality as possible.
The transfer to the real car should take a day or two of small fixes.

**Why:** we don't have a car yet, and the simulator lets us test far more cases, faster and more safely.

**Risks to manage**, because these usually break sim-to-real transfer:
- **Video latency:** RTSP over WiFi typically arrives hundreds of milliseconds late.
  The simulator must model this, or a controller tuned without it will oscillate on the real car.
- **Camera model:** height, tilt and field of view must match the real camera.
  We calibrate them from the real FPV videos, which needs no car.
- **Command meaning:** what "Wheel 55%" and "Speed 60%" do physically (turning radius, speed).
  This needs a short calibration session once the car arrives. It is planned as part of the transfer.

### D3: Python on Windows (2026-12-09)
Both team members are fluent in Python. The car is driven from a Windows laptop.
The course's starting point ([naomital/my-car-control](https://github.com/naomital/my-car-control))
is also Python + OpenCV: video over RTSP, commands as UDP packets.

### D4: Documents in English (2026-12-09)
The README is a user guide plus a general description of the problem and scope.
Technical detail goes into the SRS and design documents.

### D5: Scope (2026-12-09)
**In:** forward driving around the track, video overlay with Wheel/Speed, simulator,
training and benchmark, recordings (videos + CSV), web app in the laptop's browser.
**Out:** obstacles, other cars, reverse, mapping, depth estimation, a dedicated phone app.

**Why:** this is exactly what the assignment requires. Anything more costs time without earning points (KISS).

### D6: Any similar track (2026-12-09)
The car must work on mats with different road and line colors, lane widths, line thicknesses and shapes.
We can rely on this: a uniform road surface, two edge lines and a dashed center line,
all contrasting with the road.

**Consequences:**
- Detection must not hard-code colors or sizes. It adapts to the track (for example by sampling
  the road color at the start).
- The simulator generates randomized tracks (domain randomization).
- The benchmark includes a fixed set of tracks never used in training, to measure generalization.

### D7: Build our own simulator (2026-12-09)
**Why:** the track is a flat mat. From a top-down image of a track, we can render an accurate
FPV view for any car position and heading with a simple ground-plane projection.
The floor then looks almost exactly like the real videos.
Existing simulators (for example Donkey Car or CARLA) are heavier and show tracks that look nothing like our mats.

**Features:** a random track generator (colors, widths, shapes, lighting, camera noise),
a "real mat" mode from a top-down photo, a simple car motion model, and modeled video latency.
The simulation review (assignment task 3) will document the alternatives and justify this choice.

### D8: Classical computer vision + controller (2026-12-09)
Detect the lines with classical image processing and compute steering and speed with a controller.
"Training" means automatically tuning the controller's parameters in the simulator against the benchmark.

**Why:** simple, transparent, easy to debug and to explain to non-CS students, and it transfers well to reality.
**Rejected:** a neural network that learns steering from images. More impressive, but more complex and harder to debug.

### D9: Drive along the dashed center line (2026-12-09)
The car follows the dashed center line, the middle of the whole road. The edge lines are a backup.

**Why:**
- Staying on the track only requires not crossing the edge lines. Driving in the middle of the road
  gives the largest possible margin on both sides, about half a road width.
  Keeping to one lane would give only about a quarter.
- Every track in this assignment has a dashed center line, so it is a reliable reference.

**Possible extra (later):** a racing line that cuts corners to gain laps.

### D10: Definition of leaving the track (2026-12-09)
A run fails as soon as one wheel crosses the outer edge of an edge line.
Used by both the simulator and the benchmark.

**Why:** deliberately strict. Passing it means passing in class.

### D11: Web app in the laptop's browser (2026-12-09, updated)
A single web page, opened in the **laptop's browser**:
- Live video with the overlay.
- Start/Stop.
- Simulation, Real car or Video file.
- Lap counter and timer, with a "+1 lap" button.

The laptop runs the server and all the processing and control.

**Why:** the car broadcasts its own WiFi network, and it is unknown whether a phone can join it
alongside the laptop. Running the page on the laptop avoids the problem.
The page is responsive, so a phone on the same network could open it later without code changes.

**Changed from:** a page opened on the smartphone (first version of this decision).

### D12: Lap counting (2026-12-09)
Laps are counted automatically when a checkered start line is detected on the floor.
Otherwise they are counted manually with the "+1 lap" button.
In the simulator, laps are counted exactly from the car's known position.

### D13: Control design (2026-12-09)
| Stage | What happens |
|---|---|
| Detection | Find the dashed-line segments, convert to a top-down (bird's-eye) view, fit a smooth curve through them. Edge lines are a backup |
| Steering | **Pure Pursuit:** aim at a point on the curve at lookahead distance L. L grows with speed |
| Speed | The **minimum** of two limits (below) |
| Smoothing | Limit how fast wheel and speed can change. Compensate for video latency |
| Safety | No center line: use the edge lines. Nothing detected: slow down and stop |

**The two speed limits:**
- **(a) Visibility:** never faster than what allows stopping within the visible length of the line,
  measured in real distance, not image rows.
- **(b) Sharpness:** the heading change of the line over distance L. 0° on a straight,
  90° on a right-angle turn, 180° on a hairpin. The sharper the turn, the lower the speed.

**Why the minimum of two:** each catches a case the other misses.
Visibility catches a sharp turn whose line has already left the frame.
Sharpness catches a long gentle turn that is still clearly visible.

**Why measure in a top-down view:** in the camera image, perspective squashes distant parts,
which distorts distances and angles.

**Why heading change rather than area:** we first considered the area between the line and a chord
to a point at braking distance. That area does not keep rising as turns get sharper, so very sharp
turns could look mild. It is also sensitive to noise.
Heading change always rises with sharpness.

**Tuned by training:** the lookahead base and gain, the maximum speed, the slowdown per degree of turn,
and the smoothing limits.

**Rejected:** more advanced controllers such as MPC (model predictive control).
More complex, with no real gain on a small mat with a noisy camera and a short deadline.

### D14: No reverse (2026-12-09)
The car only drives forward. If it loses the line, it slows down and stops, and is put back by hand.

**Why:**
- Once a wheel leaves the track the run has already failed (D10), so reversing cannot save it.
- The camera faces forward, so the car cannot see where it reverses to.
- The assignment states that reverse is not needed.

Time is better spent on not leaving the track. May be revisited if time remains.

### D15: Lap target (2026-12-09)
As many laps as possible. No fixed target beyond the pass bar (one lap in under a minute).

### D16: Requirement numbers (2026-12-09)
Set in the [SRS](SRS.md):
- At least 15 frames per second on the team's laptop, at most 50 ms per frame.
  The starting point sends commands 20 times per second, and 15 fps leaves a margin.
- Stop after 0.5 s without detection or video.
- 0 exits on 20 held-out simulated tracks.
- A non-CS student installs and runs a simulation within 10 minutes.

### D17: Car and track not yet known (2026-12-09)
We don't know yet which car (camera) we will get, or which board the race will use.
The sample videos show two cameras (848×478 and 1920×1080, both about 25 fps) and two boards:
- a colorful mat: dark road, white lines;
- a white board: light road, black lines.

**Decision:** the system supports both. Camera settings (resolution, lens distortion, height, tilt,
field of view) are stored as a **camera profile** per car, created with the calibration tool.
The simulator and the benchmark include both board styles.

**What the videos taught us:**
- The camera sits a few centimeters above the floor. The horizon is mid-frame and the road fills
  only the lower ~40–45%, so the upper part is cropped before processing.
- The wide-angle lens bends straight lines near the edges. Frames are undistorted before the BEV
  transform, and the simulator models the distortion.
- The colorful mat has look-alikes on the road (white chevrons, a crosswalk, the checkered start line,
  red-and-white curbs). Dashes are recognized by shape, size and alignment, not by color alone.
- The colorful mat has 180° hairpin turns.
- Mats are not perfectly flat (waves, wrinkles). There is motion blur and glare from ceiling lights.
  The simulator's noise model includes these.

### D18: Sample videos (2026-12-09)
Sample videos are kept in a local `samples/` folder, which is listed in `.gitignore`
(about 240 MB in total, too large for Git). The originals are in the course's Drive folder.
Each team member keeps their own copy.

### D19: No assumed track sizes (2026-12-09)
The car must drive on any track shaped as two edge lines with a dashed center line,
**whatever** the road width, dash length, gap length or board size.

**Consequences:**
- Track measurements (road width, dash spacing) are **measured on the fly** from the image, never configured.
- Distances that describe the **track** (for example how far ahead to look) are expressed relative to the
  measured road width where that makes sense.
- Distances that describe the **car** (braking distance, turning radius) stay physical, because the car is known (D20).
- The simulator randomizes road width, line thickness, dash and gap lengths and board size,
  relative to the car's size.

### D20: The car (2026-12-09)
We will get a **1/64-scale FPV mini RC car** (sold as WLtoys 6401 / HYPERXGT / "Mini FPV RC camera car").
It carries the same black "FPV car" WiFi camera box on its roof as the car in the course's starting point.

**Consequences:**
- The starting point's connection method (RTSP video, UDP commands) very likely applies. Still to be confirmed on the car.
- The car is tiny, probably about 7–8 cm long (estimated from the scale, not measured).
  The camera sits only a few centimeters above the floor, which matches the FPV videos.
- A top-down video of the white board (#1) shows the car's length at about half the road width,
  and its width at about a quarter. That leaves roughly 1.5 car widths of margin on each side
  when driving in the middle of the road (estimated from the video).
- The same video shows hand-drawn lines of uneven thickness, a seam line where two board panels meet
  (crossing the road), and shadows on the board. All of these go into the simulator's noise model.

### D21: Simulator design (2026-12-09)
Agreed design, detailed in [simulator_design.md](simulator_design.md):
- tracks as a closed center curve plus road width, randomly generated or taken from a real board photo;
- FPV rendering by projecting the flat board through a calibrated camera with lens distortion;
- a kinematic bicycle model for the car;
- randomized latency, noise, shadows and look-alike markings;
- exact ground truth for exits, laps and center-line distance;
- a real-time mode and a fast mode.

### D22: Build order (2026-12-09)
1. Perception, with the overlay on the real sample videos (assignment requirement 2a).
2. Simulator.
3. Control loop in the simulator (requirement 2b).
4. Training and benchmark.
5. Web app.
6. Transfer to the real car.

**Why:** requirements 2a and 2b are needed to receive the car, and both depend on perception.
Starting with perception tests it on real data from day one.

### D23: Tools (2026-12-09)
| What | Choice | Why |
|---|---|---|
| Language | Python 3.10+ | D3 |
| Image processing | OpenCV + NumPy | Same as the course's starting point; fast on a CPU |
| Web server | Flask, streaming video to the browser | The simplest option (KISS) |
| Settings | One readable YAML file | NFR-4 |
| Tests | pytest | Standard and simple |

### D24: Repo layout and perception design (2026-12-09)
```
run.py        the one command a user runs
config.yaml   all settings
racer/        the code: sources/, perception/, control/, car/, sim/, recorder.py, web/
tools/        calibration, training, benchmark
profiles/     camera profiles
tests/        tests
docs/         documents
```
Perception follows [perception_design.md](perception_design.md):
crop, undistort and bird's-eye view, a color-free markings mask, blob classification by shape,
a center curve from chained dashes, edge-line backup, and a per-camera calibration tool.

### D25: Calibration and units (2026-12-09)
- **Units:** every floor distance is measured in **camera heights**. The camera height is fixed for a car,
  so perception and control work on any track without real sizes (D19). One measurement of the camera
  height in cm converts everything to cm.
- **Field of view:** one frame of a straight road cannot separate the field of view from the lens distortion.
  We use a typical 100° for now. When the car arrives, a printed checkerboard measures both exactly.
- **Roll** comes out only to about ±1° from one straight road. Good enough for now; the checkerboard step improves it.

**Why:** found while calibrating the sample videos. Writing it down keeps us from trusting numbers that are only estimates.

### D26: Learn the dash size while driving (2026-12-10)
Once perception sees a long, regular chain (4+ dashes), it remembers the median dash size and from then on
accepts only blobs of similar size (one third to three times the area).

**Why:** a fixed size limit either rejected long dashes as edge lines, or, when loosened, let pieces of an
edge line pass as dashes. Learning the size on the fly keeps perception free of fixed sizes (D19),
in the same way the road color is sampled at the start (D6).

### D27: Realistic proportions in the track generator (2026-12-10)
Measured on the real boards: a dash is about 14% of the road width on the white board and about 7% on the
colorful mat; lines are 1.5–5% of the road width; a dash is 2.5–5 times longer than it is wide.
The generator draws from slightly wider ranges, and never makes a gap thinner than the line
(camera blur would merge such dashes into a solid line, which no real board has).
The tightest turn: see D32.

### D28: Measuring perception in the simulator (2026-12-10)
`tools/perception_check.py` compares the detected line with the simulator's true line, frame by frame:
**right** (within 10% of the road width), **wrong**, or **none**. Frames where the true line is not in the
camera's view at all (the car has drifted off it) are counted separately, because that is a driving problem,
not a perception problem.

**Why:** the first version mixed the two and blamed perception for steering mistakes.
On 20 held-out tracks, perception is right in 94% of the frames where the line is in view.

### D29: What the car does when it loses the line (2026-12-10)
Proposed by the team: stop, then turn back toward the track. Refined together:
1. For 0.5 s, keep going as before (a short gap is normal).
2. Then crawl (`recovery_speed`) with full steering **toward where the line was last seen**
   (remembered from the last frames: which side the line was heading to), **until the line is back in view**.
   This replaces "turn 90°": without a gyroscope the angle cannot be measured reliably before the car is
   calibrated, but the camera can tell when the line is back.
3. If the line does not come back within `recovery_time`, stop.

**Limits:** the car has a minimum turning radius, so recovery can save a run while the car is still on
the road, but not after it has left it. Training tunes `recovery_time` (0 = stop at once).
**First result:** on held-out track 1006 the car went from stuck (0.2 laps/min) to 3.2 laps/min without leaving the track.

### D30: Training method (2026-12-10)
`tools/train.py` searches 9 controller parameters (lookahead, speeds, visibility and turn slow-down, steering rate,
recovery time) with a **cross-entropy search**: each round tries parameter sets drawn around the current best guess,
keeps the best few, and narrows the search around them.
- **Score** of a run: laps per minute, minus 100 if the car left the track (an exit fails the run in class, D10).
  The score of a parameter set is the mean over its runs, so with 10 runs one exit costs 10 laps/min,
  more than the whole typical score: a set that never leaves the track always beats a faster one that does.
  Penalties of 3 and then 10 were tried first; both still traded exits for speed
  (e.g. 7.2 laps/min with 2 exits in 10 runs beat 4.8 with none), because the penalty is averaged over the runs.
- **Fair comparison:** every parameter set drives the same training tracks with the same random cars.
- **No cheating:** training uses tracks 0..N-1; the benchmark uses held-out tracks 1000 and up.
- The result is saved to `trained/control.yaml`, which the controller uses instead of `config.yaml`'s values (FR-3.6).

**Why this method:** simple to explain, needs no gradients (a lap count has none), and copes with noisy scores.

### D31: "Real mat" mode for board #1 (2026-12-10)
`tools/make_real_track.py` turns the top-down video of board #1 into a simulator track: it straightens two frames by
the board's corners, removes the car (using the second frame), finds the 82 dashes and fits the center line.
The real photo is the floor the simulated camera sees, shadows and seam included.

**Assumption:** the photo has no ruler, so the road width is set to **2.9 camera heights**, the value calibrated
from the white-board FPV videos (D25). Measured from the photo with that scale: dash 0.55, gap 0.76, line 0.15.
Once the car arrives, one measurement of the road width and the camera height in cm will confirm or correct it.

### D32: Turns as tight as the real board (2026-12-10)
Driving the real board #1 in the simulator exposed two mismatches:
- **The generator was too gentle.** Board #1's tightest turn has a radius of 2.15 camera heights
  (0.74 road widths); the generator never went below 3. Training therefore never saw a turn like the real ones.
  Now generated turns go down to radius 2.0 (or 0.7 road widths on wide roads).
- **Some random cars could not make the real board at all.** A car whose tightest turning radius is 2.34 cannot
  follow a 2.15 turn. The real car does drive board #1 (it is in the top-down video), so its turning radius is
  smaller. Random cars now always have a tightest turning radius of 1.2–1.8; the steering angle follows from it.

Also fixed while checking this: board #1's center line had a small loop where the dash ordering closed, and cut
corners in the S-bend (too much smoothing). The dashes are now linked by walking forward like a car would, and the
center line is a smooth closed curve through the dash centers; a test checks that it runs along the dashes.

The first training (with the old tracks and cars) was discarded and training was run again.

### D33: What the first training achieved, honestly (2026-12-10)
Training (`tools/train.py`, 5 rounds x 8 sets, 10 training tracks x 20 s) found parameters with **no exits on all
10 training runs** (5.1 laps/min; the hand-set values: 5.0 laps/min with 3 exits).
On data training never saw, the gain disappears:

| | Held-out tracks (20 x 60 s) | Board #1 (10 cars x 60 s) |
|---|---|---|
| Hand-set (`config.yaml`) | 2 exits, 4.43 laps/min | 3 exits, 3.00 laps/min |
| Trained (`trained/control.yaml`) | 2 exits, 4.33 laps/min | 3 exits, 2.99 laps/min |

**Why:** the exits on board #1 all happened with **fast cars** (11-13 camera heights/s at Speed 100%) **and a long
video delay** (0.2 s and more); slower cars did not leave the track. The controller sets speed in percent and cannot
know how fast a given car's 70% really is, nor how late its video is. No single set of percent values suits cars whose
top speeds differ by 2x. 10 x 20 s of training is also too little driving to estimate a rare event like an exit.

**Next (to decide together):** let the car measure its own speed from the camera, so it controls real speed instead
of percent; and narrow the random cars once the real car is calibrated (FR-13.2).

### D34: The car measures its own speed from the camera (2026-12-10)
Follows D33: the controller worked in percent and could not know how fast a given car's 70% is.

**Odometry** (`racer/perception/odometry.py`): the dashes are painted on the floor, so between two frames they move
opposite to the car. Perception tries many candidate motions (forward distance and turn), and keeps the one under
which last frame's dashes land best on this frame's dashes. It stays close to the last measured motion, because dashes
repeat and one dash period of motion looks almost like none.
- Only **near dashes** (up to 5 camera heights) are used: with a camera this low, a half-degree tilt moves a dash 6
  camera heights ahead by ~0.3, more than a frame's motion.
- Accuracy against the simulator's truth, after averaging: median error **4-10%** of the speed, turn error
  **0.2-0.5 degrees** per frame; measured in 87-99% of frames.

**Controller in real units** (`racer/control/controller.py`):
- **Speed target** in camera heights per second: the smallest of a maximum, a *visibility* limit (do not reach the end
  of the visible line sooner than a reaction time) and a *turn* limit (sqrt(lateral acceleration x radius) for the
  tightest bend within a planning distance).
- **Regulator**: from measured speed to Speed %. The measured speed always lags (video delay), so it is gentle,
  the throttle rises slowly, and when the car is too fast it cuts the throttle 3x harder (the car has no brakes;
  it only coasts). A first version without these overshot into turns.
- **Lookahead by time**: L = base + time x speed.

**First result (hand-set values, before training):**

| | Held-out tracks (20) | Board #1 (10 cars) |
|---|---|---|
| Percent controller (D33) | 2 exits, 4.43 laps/min | 3 exits, 3.00 laps/min (2.1-3.7 by car) |
| Real-unit controller | 3 exits, 5.22 laps/min | **1 exit**, 3.16 laps/min (**3.1-3.4 by car**) |

On board #1 the lap rate no longer depends on which car drives: the speed regulation works.

**After training** (`tools/train.py`, same method as D30) and after fixing board #1 (D35):

| | Held-out tracks (20 x 60 s) | Board #1, corrected (10 cars x 60 s) |
|---|---|---|
| Real-unit controller, hand-set | 3 exits, 5.22 laps/min | **0 exits**, 3.17 laps/min |
| Real-unit controller, trained (default) | **1 exit**, **5.47 laps/min** | 1 exit (at 27.6 s), 3.20 laps/min |

(The percent-controller rows above were measured on the uncorrected board #1, so they are not directly comparable.)
On board #1, 3.2 laps/min is about 19 s per lap: the pass bar (one lap under 60 s) is met in simulation.
The trained values are the default (2 exits in 30 runs overall, against 3 for the hand-set ones).

**Also changed:** the simulated camera wobble now drifts gradually instead of jumping every frame (closer to bumps
and suspension).

### D35: Board #1 photo artifacts (2026-12-10)
Locating the remaining exits on board #1 showed they happened at two spots, both artifacts of building the board from a photo:
- **The patch where the car was removed** was missing a dash and kept a blue glow: the two video frames did not
  line up exactly. Now the second frame is aligned to the first precisely (image registration) before patching,
  and the glow of the car's light is removed too.
- **The plant pot** was "painted" onto the floor next to the road: in reality it is an object standing on the board.
  Objects much thicker than any drawn line are now painted over with the surrounding board; soft shadows are kept,
  because they are real.

With these fixed, board #1 went from 3 exits in 10 runs to 0-1.

### D36: The real car's numbers, from the hardware report (2026-12-10)
A hardware report on our car model (WLtoys 6401, 1/64) gave measured values. Units stay camera heights (D19):
the camera is **3.2 cm** above the floor, so 1 camera height = 3.2 cm.

| | Report | Camera heights |
|---|---|---|
| Wheelbase | 4.4 cm | 1.375 |
| Camera ahead of the rear axle | 3.6 cm | 1.125 |
| Wheel track | 2.7 cm | 0.84 |
| Tightest turning radius | about 13 cm (diameter 25-26 cm) | about 4.1 (steering about 19 degrees) |
| Camera | 1280 x 720, wide lens, tilted 2.4 degrees **up** | profile `profiles/car_1280.yaml` |
| Video delay | about 0.18 s | |

- **The tightest turn is about as wide as the boards' turns** (U-turns 12.6-16.6 cm radius, corners 9-12 cm, the
  sharpest spots 6-7 cm, measured on the photos). This is the hardest constraint of the project: the car cannot follow
  the center line through every turn.
- **Left and right differ** on some cars of this model (one side turns wider). So the steering has a separate
  limit for each side, and the controller **corrects both while driving**: it compares the curvature the car really
  drove (turn / distance, from the odometry, D34) with what the wheel position promised a moment earlier, and nudges
  that side's limit toward the truth. A lopsided or uncalibrated car is learned on the way.
- **Steering by curvature**: Pure Pursuit gives the curvature (1 / radius) that reaches the target point; Wheel % is
  that curvature over the side's tightest curvature. The car's own numbers are in `config.yaml` (`control:`), to be
  replaced by our car's calibration (FR-13.2).
- **The simulated car** now draws its numbers around the report's: wheelbase 4.2-4.6 cm, turning radius 11.5-14.7 cm,
  left/right skew up to 15%, delay 0.15-0.23 s. Its camera is the report's.
- **The car's purple LED** lights the bottom of the picture in dark rooms. The bottom 10% of the image is not used
  (`perception: ignore_bottom`); the simulator adds the glow in half the runs.

If our car's numbers turn out different, they change here and in `config.yaml`, nothing else.

### D37: The real boards, at true scale; exits counted, runs go on (2026-12-10)
- **Boards from photos**: `tools/make_real_track.py photo.jpg --corners ... --size 70 100` straightens a photo of a
  board (70 x 100 cm) to 1 mm per pixel, so the track has its **true size**. Board #1 was rebuilt this way and
  board #2 added (`tracks/board1.yaml`, `tracks/board2.yaml`, photos in `tracks/photos/`).
- **Lane edges per point**: the distance from the dashed line to each edge line is measured all along the track
  (board #1: 9.3-13.3 cm road, median 10.7; board #2: 9.9-14.9, median 11.1). Exits are checked against these, not
  against one average width.
- **Board-like random tracks**: 3 of 4 generated tracks are now made like the real boards (a loop of straight runs
  with rounded corners filling the board), the rest smooth loops as before. Training uses them.
- **Exits are counted and the run continues** (the operator's preference: if the car can come back to the track
  without stopping, it should). An exit is still a wheel crossing the outer edge of an edge line (D10); the run
  ends only if the car is far from the track (more than 1.5 road widths). Summaries report the number of exits and
  the time off the track.
- **Both driving directions** are tested on every board (`Track.reversed()`): we choose the direction in class, and the
  algorithm is the same either way.

### D38: Lane planner - built, measured, and off for now (2026-12-10)
Because the car's tightest turn is about as wide as the boards' turns (D36), the plan was to stop driving on the
center line and use the lane: a "rubber band" path, in the middle where the car can follow the line, and taking the
wide line (in from the outside, touch the inside, out to the outside) where the line bends more than the car can.

- **How**: points along the center line ahead, each free to slide sideways within the lane minus the car's half width
  and a margin; all shifts chosen together by bounded least squares: heavy cost on curvature beyond the car's limit,
  a cost on leaving the middle, a little on curvature in general. The path starts where the car is and heads where it
  heads, and at the far end it heads along the line again. About 5 ms per frame. Exactly mirror-symmetric (tested),
  so it behaves the same in both directions.
- **Feasibility check**: planned on the true line with 12 camera heights of view, board #1 is drivable with the
  car's turning radius (tightest planned radius 14.9 cm) and board #2 nearly (11.6 cm against 13 cm).
- **But in closed loop it did not help**: on both boards, both directions, 3 cars (12 runs x 40 s), using the lane
  gave **39-71 exits** against **10-14** for the center line. The plan is made from what is in view, and in a turn the
  camera sees only part of it; the path looked drivable, the car went in fast and wide, and the rest of the turn was
  sharper than planned. With the path pinned to the middle (no lane) it matches the center line (14 exits).
- **Decision**: off by default (`control: use_planner: false`), kept in the code with its tests. To revisit once the
  line memory (D39) gives a longer, reliable view of turns, and with the speed planned for the whole turn.

### D39: Line memory, and steering ahead of the video delay (2026-12-10)
Two changes that did help:

- **Line memory**: the camera is low and looks forward, so in a tight turn the line leaves the side of the picture;
  a moment earlier, from farther back, the whole turn was in view. Now the line seen in earlier frames is carried
  along with the car's own motion (from the dash odometry, D34) and used to extend this frame's line beyond its far
  end, where the two meet, or alone for up to 20 frames when no line is seen. The yellow overlay still shows only the
  dashes found in this frame (glued to them, as agreed); the remembered part is drawn thin and orange.
- **Steering from where the car will be**: the picture is about 0.18 s old when the command acts, and the car has
  been driving meanwhile by the commands already sent. The controller replays those commands to move the line to
  where the car will be, and steers from there (FR-3.5). `control: latency` is a measured value of the car.
- **Perception range**: the line is used up to 8 camera heights (26 cm) ahead. Farther, a 0.5-degree camera tilt
  error already moves it by more than a camera height (measured: median error 0.05 at 2-4, 0.4 at 8-10 camera
  heights). The dash chain may bend up to 55 degrees from dash to dash (was 30): the boards' tightest corners.

**Result** on the real boards (both directions, 3 cars, 12 runs x 40 s, hand-set values):

| | Laps per minute | Exits |
|---|---|---|
| Center line, before (old values on the report's car) | 1.36 | 30 |
| + line memory | 1.66 | 17 |
| + steering ahead of the delay | **1.76** | **10** |

Perception on the boards, driving exactly on the line (`tools/perception_check.py --boards --ideal`): the line is
missing in almost no frame now (was 5-8%), and about 2/3 of the line in view is found.

**Training on the report's car** (`tools/train.py`, 10 board-like training tracks x 20 s, 3 rounds; the real boards
are not used in training, so they are a fair test):

| On the real boards (12 runs x 40 s) | Laps per minute | Exits | Runs with no exit |
|---|---|---|---|
| Hand-set values | **1.76** | 10 | |
| Trained values (default now) | 1.06 | **6** | 6 of 12 |

Training chose safety over speed: maximum speed 4 camera heights/s (13 cm/s; it was 6), and it hit the lower end of
the allowed range, so that range now goes down to 2.5. Exits count more than speed for us, so the trained values are
the default (`trained/control.yaml`). The trained file now holds only the trained parameters: the car's measured
numbers stay in `config.yaml`. Training also saves its best set after every round, so a stopped training keeps
its result.

### D40: Control study - MPC steering, speed profile, turn back when lost (2026-12-11)
Four steering methods (Pure Pursuit, Stanley, state feedback, sampling MPC) and two speed methods (limits, speed
profile) were each tuned on 32 training tracks and compared on unseen ones and on the real boards, in all three
surface styles, first in a new fast simulation mode (no pictures; perception modelled from the true track with the
camera geometry and the measured perception errors, about 80 times faster), then the best in the full simulator
with the class pass bar measured directly. Ways of getting back to the track were compared on 480 starting
situations. Full report: [control_study.md](control_study.md).

- **Chosen:** sampling MPC steering + speed profile + turning back toward the line (8 s, Speed 30%) when no line is
  seen or remembered. Full simulator, 24 runs x 60 s: a full lap under 60 s before any exit in 9/24 runs (current
  setting 7/24), 0.88 laps before the first exit (0.58), 2.46 laps/min (1.32), better on every surface.
- **Also fixed:** a stall in the motor's dead zone (the car now raises its lowest Speed % until it moves) and a car
  stopping for good where a tight corner's line had left the picture (it now turns back toward it); the line near
  the car is read with a fit along the line, so turns that go sideways are read right.
- **The limit now** is not the controller: the car's turning radius against the boards' tightest corners, the
  camera's view in those corners, and perception on some surfaces.

### D41: The simulated car gets physics, and the video a realistic link (2026-12-11)
The simulated car followed its wheels exactly and its speed simply approached Speed% x top speed. Now
(`racer/sim/vehicle.py`, details in [simulator_design.md](simulator_design.md)):
- **Dynamic single-track model**: mass and yaw inertia; tyres with a simplified Pacejka curve and a grip limit
  (grip 0.35-0.9 per run); rear-wheel drive sharing the rear tyres' grip; load moving to the rear when accelerating.
- **Brushed DC motor**: force falling with speed, a dead zone, partial motor braking, a battery that runs down.
  Rolling resistance and air drag (air drag is about 1% of the rolling resistance at full speed: in the model,
  but it does not matter at this size).
- **Steering servo**: rate limit, lag, play, trim (pulls to one side), the car's steering gyro in half the runs.
- **The maker's numbers**: about 29 g, top speed 3 / 2.5 / 1.7 km/h in its three modes (all three are drawn),
  camera 1280 x 720 at **20 frames per second** (was 25).
- **Video link**: delay jitter, 0-5% lost frames, short stalls. The loop decides only when a new frame arrives
  and measures time by capture time; the dash odometry scales its search by the time between frames.
- **Findings**: at the speeds that work on the boards (about 20 cm/s) the sideways acceleration stays below
  1.5 m/s², far under the grip limit: no run slid. What the physics changed is the **throttle**: the effective
  dead zone is 18-50% (friction adds to the motor's own), so a slow crawl stalls, and a regulator tuned for the
  old model crept up too slowly. Fixed: the controller learns the motor's dead zone and gain while driving, sees
  when it stands still (from the odometry, or from the whole picture not changing when no line is seen) and then
  raises the throttle, and turns back after losing the line with enough throttle to move at full lock.

### D42: Measuring our car on the first day: a calibration drive (2026-12-11)
`racer/car_calibration.py`, `tools/calibrate_car.py`, checklist in [car_day.md](car_day.md). The car follows
the line with its normal steering while the throttle runs a test: a slow ramp until it moves, then steps above
that point and coasting. From the logged odometry it fits the speed per Speed %, the dead zone, the motor's time
constants, the total delay, the tightest turn to each side and the straight-ahead Wheel %, and prints them as
`config.yaml` settings. Every recorded run's `commands.csv` now has the odometry columns, so any drive with
throttle steps can be fitted.

Tried on simulated cars whose numbers are known (6 cars, both boards):

| | Fast mode | Full simulator (real perception) |
|---|---|---|
| Dead zone (Speed %) | within 1.6 (median) | within 2.5 |
| Total delay | +0.06 s | +0.09 s (includes the motor's response) |
| Motor time constant | within 0.04 s | within 0.05 s |
| Straight-ahead Wheel % | within 1.2 | within 0.8 |
| Steering limit each side | 6-8% below the slow-speed geometry | 1-6% below |
| Top speed | 6% low (an extrapolation from the steps) | 6% low |

### D43: Retraining on the simulator with physics (2026-12-11)
The control study ([control_study.md](control_study.md), round 2) was run again on the new simulator: MPC and Pure
Pursuit steering with the speed profile (and MPC with the limits), each with and without the learned motor
feedforward, tuned on 32 training tracks, tested on unseen tracks and the boards, then the best in the full
simulator (24 runs x 60 s). The score is now **laps driven before the first exit, per minute** ("clean laps per
minute"): it is the goal in one number, and neither a fast car that leaves the track nor a clean car that is too
slow (or stuck) scores well.

| Full simulator, 24 x 60 s | Clean laps/min | Lap < 60 s before any exit | Laps/min | Exits |
|---|---|---|---|---|
| Previous setting (D40) | 0.85 | 4/24 | 1.47 | 64 |
| **MPC + speed profile, PI regulator (chosen)** | **1.09** | **6/24** | **1.80** | **48** |
| MPC + speed profile + learned feedforward | 0.96 | 5/24 | 1.60 | 51 |

The real boards stay the hard part: their tightest corners are sharper than the car can turn, and no board run
finished a lap before its first exit (0.66 clean laps/min; unseen random tracks 1.52). The decisive numbers will come
from the real car: its measured turning circle and dead zone (D42) go into the simulator, and training runs again.

### D44: Connecting to the real car: exactly as the course's starting point (2026-12-11)
The operator confirmed that commands go to the car exactly as in the course's starting point
([naomital/my-car-control](https://github.com/naomital/my-car-control), `beginner_car_control.py`). So:
- **Video:** RTSP, `rtsp://172.16.11.1/live/ch00_1`, opened with OpenCV with a 1-frame buffer. Here a reader thread
  keeps only the newest frame, so the loop never works on a frame that waited in a queue, and the loop decides
  only when a new frame has arrived (the stream's own timestamps when it gives them, D41).
- **Commands:** UDP to `172.16.11.1:23458`, the same 16-byte packet (`ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`):
  byte 9 steering (0x80 straight, 0x40 / 0xC0 full lock; 0x40 is the starting point's "left"), byte 10 throttle
  (0x80 stopped, above it forward), byte 14 the XOR of bytes 9-11. Tested: our packets equal the starting point's
  own `build_packet` byte for byte.
- **Heartbeat:** the current command is re-sent 20 times per second from its own thread; on exit, 10 x "stop +
  straight" 0.05 s apart, as the starting point does.
- **Our commands on those bytes:** Wheel 0% / 50% / 100% -> 0x40 / 0x80 / 0xC0; Speed 0-100% -> 0x80-0xFF
  (forward only). All in `config.yaml: car:`, so a reversed steering, a trim or a lower throttle limit is one setting.
- **Safety (FR-7):** the car starts stopped and waits for G; SPACE stops it; it stops when no new frame came for 0.5 s,
  when processing fails, and on every exit.
- **Run it:** `python run.py car` (autonomous), `--calibrate` (the calibration drive, D42, prints the car's numbers),
  `--manual` (keyboard, to check directions and trim), `--dry-run --video file.mp4` (the whole loop without the car).
  The loop was checked closed around the simulator: the calibration drive measured a simulated car's dead zone within
  0.4 Speed % and its steering limits within 2-8%.

### D45: No more "stop, then jump" (2026-12-11)
**Seen in the simulator video on board 1:** in a tight corner the car came to a complete stop, then shot off at high
throttle and left the track.

**Why** (from the run's log): when the line left the picture, the car crawled on the remembered line and the speed
regulator cut the throttle below the point where this car keeps rolling (its real dead zone, 45-50% with its friction,
much higher than the 12% first guess). It stopped. The "standing still" check (D41) compared each frame with the last
one; on a plain board a car rolling slowly changes the picture very little from one frame to the next, so it kept
reporting "still" even after the car moved, and kept raising the throttle: 36% -> 67% in about 2 s. The car broke free
at far more throttle than it needed and shot off.

**Fix**, with the algorithm otherwise unchanged:
- The controller learns the Speed % that keeps the car rolling slowly (seen while it rolls at a low, steady speed)
  and never lets the throttle fall below it while the car should move; recovery turns start from it too. A car that
  never stops never needs a jump to start again.
- "Standing still" now compares the picture with the one of half a second ago, not the last frame.
- If it does stand still in a recovery, the throttle is raised slowly (0.5% per frame), at most 30%, and halved as
  soon as it moves.

**Result** (the same board-1 run): no throttle rise of more than 9% in 2 s after the start (before: 40% jumps, many
times). Full simulator, 24 runs x 60 s: clean laps per minute 1.24 (was 1.09), a lap under 60 s before any exit in 7/24
(was 6/24), laps before the first exit 0.71 (was 0.54). Total exits 55 (was 48): the car now keeps driving where it
used to stand.

On the real car the same rule applies, and its rolling level is learned in the first seconds of driving.

### D46: Why the car leaves the boards, and "set up wide" (2026-12-11)
**Measured** (30 exits on the two boards, both directions, 3 cars, 60 s each):
- **100%** of exits came with the steering at full lock for most of the second before: the car was turning as hard
  as it can. **Every** exit was on the outside of the turn.
- In **30%** the line at that point is sharper than the car's own tightest turn (no path along the line exists).
- In **53%** the line had not been seen for most of that second: in a tight turn the dashed line leaves the side of the
  picture (the camera's view to the side is about 47 degrees each way), and the car goes on by memory, then blind.
So yes, the turning radius, together with the camera's view in tight turns.

**Tried: set up wide** (`control: corner_setup`, `racer/control/methods.py: corner_setup`). The car looks along the
whole line it knows ahead (up to 8 camera heights, plus memory) for the first point sharper than 60% of its tightest
turn, moves toward the outside of the lane over the 3 camera heights before it (up to the lane's half width minus the
car's half width and a margin), and comes back to the line over the 3 camera heights into the turn. MPC steers along
that path.
- Fast mode, boards (12 x 60 s): clean laps/min 0.92 against 0.81, exits 26 against 30, slightly better.
- **Full simulator** (24 x 60 s): clean laps/min **0.88 against 1.24**, exits 76 against 55, worse.
- **Why:** from the outside of the lane, the dashed line is farther to the inside of the turn, so it leaves the side of
  the picture even sooner, and the car loses its reference earlier in the turn. Fast mode sees the same geometry but
  its perception loses the line less often than the real one.

**Decision:** off by default; kept, tested (the path moves to the outside before a turn, mirrored for the other side).
It belongs together with a second reference for tight turns: from the outside of the lane the **outer edge line** is
close and clearly in view through the whole turn (seen in the simulator frames), so the center can be taken from it
(half a lane inward) while the dashes are out of view.

### D47: The outer edge line in tight turns, and the edge guard (2026-12-11)
**Tried first: the center line from the outer edge** (`perception: use_outer_edge`,
`racer/perception/outer_edge.py: center_from_outer_edge`). While the car is in a turn (known from the line seen just
before it: it bends, or heads far to one side) and the dashes are out of view, the center is built from the edge line
on the outside of the turn, half a lane inward.
- It switches on where intended, but in a tight turn the part of the outer edge in view is the part **after** the apex,
  running across the picture. Moved half a lane inward it gives a straight piece of line ahead and to the side; the
  controller aims at its near end and steers the wrong way (traced on board 1: full lock right needed, the wheel went
  full left). The part of the edge beside the car, which would give the curve, is out of view to the side, as the
  dashes are.
- The lane width that perception measures in turns is also too large (about 4 camera heights against 3).
**Decision:** off; kept and tested.

**Adopted: the edge guard** (`perception: use_edge_guard`, `racer/perception/outer_edge.py: edge_ahead`,
`control: edge_guard`). Every exit (D46) was on the outside of a turn, toward an edge line the car was pointing at.
Perception reports the nearest edge line straight ahead of the car (within 0.6 camera heights of its line of travel,
up to 6) and which way it runs there. If it runs the way the turn goes, the controller steers at least that way: from
nothing at 4 camera heights to full lock at 1.5. It overrides only a softer or opposite command; it does not slow down
and does nothing while recovering (off the road, the edges around the car mean nothing).
- Without the "same way as the turn" rule, and with slowing down, it was worse (full simulator, 24 x 60 s: clean
  laps/min 1.17 against 1.24, clean runs 4 against 8): an edge seen at a slant in the wrong place turned the car the
  wrong way, and the slow car crawled in circles.
- With the rule, no slowing: clean laps/min **1.26** (1.24), exits **50** (55; on the boards 30 against 34), boards
  clean laps/min 0.79 (0.74); score 3 x clean laps/min - exits/run **1.70** (1.42). Laps under 60 s before any exit
  6/24 (7/24), time off the road per run 7.1 s (6.3 s). A small gain, mostly fewer exits.
**Decision:** on. The real fix for the wide exits in the sharpest turns is a car that can turn tighter (or slower
entry); on the real boards, the camera's mount and angle decide how much of the turn stays in view: check on car day.

### D48: What the exits come from, measured; the car's own model through blind turns (2026-12-11)
Three "ceiling" experiments in the full simulator (24 x 60 s, the validation set; `runs/study/ceiling_*.json`),
against the current setting (D47: 50 exits, on the boards 30; laps under 60 s before any exit 6/24; clean laps/min 1.26):
| Experiment | Exits (boards) | Lap < 60 s clean | Clean laps/min |
|---|---|---|---|
| The true center line whenever no dashes are seen | 27 (14) | 7/24 | 1.17 |
| The car turns 20% tighter | **14 (8)** | **15/24** | **2.09** |
| True line + set up wide (D46) | 53 (35) | 6/24 | 1.16 |
- **The tightest turn decides most.** Slowing down does not make the car turn tighter at these speeds (the sideways
  acceleration is far below the tyres' grip), so slowing costs time and buys little.
- Losing the line in turns is about half of the exits.
- Setting up wide is worse even with a perfect line: the lane is too narrow for it to pay at this turning radius.

**So:** on car day, check whether the steering byte goes beyond 0x40 / 0xC0 (more lock), and choose the driving
direction by the car's tighter side (`docs/car_day.md`, step 5).

**Adopted: the car's own model while blind** (`perception: use_motion_hint`, `Controller.motion_hint`). With no
dashes to measure motion, the line memory used to move by the last motion measured; but in a tight turn the
steering keeps changing after that. Now it moves by the last measured speed and the curvature of the Wheel % being
sent (the per-side limits it learns). Full simulator, per minute driven (runs that end with the car lost are shorter):
exits **1.93**/min (2.31 before), on the boards 2.75 (3.11); laps 1.25/min (1.39): it is about 10% slower, because the
memory stays usable longer and the car crawls by memory (D40) for longer. Score (3 x clean laps/min - exits/run)
2.02 (1.70).
- Without the crawl by memory: laps 1.77/min (+27%) but exits 2.94/min (+27%): the same trade, the other way. The
  crawl stays.
**Decision:** on.

### D49: Judged by valid laps per minute; the boards are limited by the turning radius (2026-12-11)
**The goal, as the team set it:** laps per minute of driving, where a lap with an exit does not count (an exit is a
disqualification). The simulator now reports every exit's time and `valid_laps_per_min`; `tools/variants_study.py`
compares settings by valid laps per scheduled minute (a car lost early drives no more laps), then exits per minute.

Full simulator, 24 x 60 s (12 on the two boards, both directions, 3 cars; 12 random tracks):
| Setting | Valid laps/min | On the boards | Exits/min | Laps/min | Lost |
|---|---|---|---|---|---|
| A: edge guard only (D47) | 0.71 | 0.17 | 2.08 | 1.25 | 5 |
| B: + own model while blind (D48), crawl by memory | 0.63 | 0.00 | **1.67** | 1.08 | 6 |
| C: B without the crawl | **0.79** | 0.25 | 2.63 | 1.58 | 5 |
| D: B, crawl only below confidence 0.4 | **0.79** | 0.25 | 2.46 | 1.46 | 8 |
| E: A without the crawl | 0.71 | 0.17 | 2.71 | 1.50 | 5 |
On other cars and tracks (independent set, 24 x 60 s): B and C both **0.54** valid laps/min; exits 2.04 against
3.13 per minute. The differences in valid laps are a few laps over 24 minutes: noise. **Decision: B stays** (the
same valid laps, a third fewer exits). `control: crawl_below` is kept (default 1.0 = always crawl).

**Why the boards give almost no valid laps:** the boards' tightest turns are sharper than the simulated car can
drive. Along the center line they go down to a radius of 1.3-1.8 camera heights (4-6 cm); using the whole lane, the
widest path through them has a radius of 13.5 cm on board 1 and 11 cm on board 2, and the simulated cars turn
11.5-14.7 cm (the report's 13 cm). Measured:
- The true line whenever no dashes are seen: 6 laps on the boards in 12 minutes, 2/12 first laps clean.
- The true line and the lane planner (the widest path through the lane): worse, 28 exits, no clean first lap.
- A car that turns 20% tighter: 8 exits on the boards, 6/12 first laps clean (D48).
No controller gets the simulated car round board 2 inside the lane. What decides the boards is the real car's
tightest turn: car day, step 5 (and whether the steering byte gives more lock than 0x40 / 0xC0).

**Also seen:** in 7 of 12 board runs (independent set) the car ends "lost" (more than 1.5 road widths off the line,
the run ends): after an exit in a tight turn it does not find its way back. On a real board that ends the attempt,
so it costs the most laps of anything the software still controls.

### D50: Why the car gets lost after an exit on the boards; a turn latch (tried, worse) (2026-12-11)
**Traced** (two board runs that ended lost, `board1_r` car 2000 and `board2` car 2001): both exits are in a corner
next to the board's border. Full lock into the turn is not enough (D49), and then a **false line** takes over: the
straight border of the board (white board against the floor) and dark printed marks on the board are chained as
dashes, the controller follows them to the outside, and the car drives off the board. The dash-like texture of the
floor beyond the border does the same once the car is off.

**Tried: a turn latch** (`control: turn_latch`): in a turn (known from the line seen before), steer the other way only
when dashes are seen asking for it several frames in a row. Full simulator, 24 x 60 s:
| | Valid laps/min | Exits/min | Laps/min | Lost |
|---|---|---|---|---|
| Without (D48) | **0.63** | **1.67** | 1.08 | 6 |
| Latch, 4 frames | 0.42 | 2.29 | 1.04 | 6 |
| Latch, 12 frames | 0.33 | 3.25 | 0.88 | 8 |
Worse: steering against the turn is often right (after cutting the inside, or where an S-bend starts), and the false
border line is seen steadily for half a second, so the latch lets it through anyway.
**Decision:** off; kept. The cause to remove is the false line itself: dashes must lie on the board, between its
edge lines, not on its border or beyond it.

### D51: Only dashes with road all round them (tried; off) (2026-12-11)
`perception: dash_surround`, `racer/perception/markings.py: road_around`: the share of a ring around a dash candidate
(0.4 camera heights wide) that is road color. Measured on every candidate in three simulated drives: true dashes
have 1.0 (on dark, colorful random boards 99.5% are above 0.9); the false ones on board 1 are below 0.9 in 76% of
frames (the board's border and the marks beside it), on board 2 in about half.

Full simulator, both sets (48 runs x 60 s), against no filter:
| | Valid laps/min | Exits/min | Laps/min | Lost (of 48) | Lap < 60 s clean |
|---|---|---|---|---|---|
| No filter (D48) | **0.58** | 1.85 | **1.06** | 14 | **11** |
| Threshold 0.9 | 0.50 | 1.81 | 0.94 | **11** | 10 |
| Threshold 0.8 | 0.54 | 1.83 | 0.98 | 16 | 10 |
Fewer cars lost at 0.9, but no gain in valid laps: the filter also drops true dashes now and then on the colorful
random boards, and on the real boards the corner exits (D49) come before any false line.
**Decision:** off; kept and tested, to try on the real boards' footage on car day.

**Where the simulator work stands:** the same setting gives 0.54 and 0.63 valid laps/min on two sets of 24 runs; the
changes tried since D48 are all inside that spread. The tightest turn (D49) decides the boards; the next real
gain needs the real car's numbers (car day, steps 4-5).

### D52: The car-day fast loop (2026-12-11)
`tools/car_day.py` takes our car from measurements to tuned settings in one sitting:
- `measure`: the calibration drive's numbers (D42) and the full-lock circles (more exact for the steering: the
  circle drawn by the middle of the car gives the rear axle's radius, hence the steering angle) go into
  `trained/our_car.yaml`. `load_config` merges it last (measured physics wins over trained settings), and the
  simulator then draws its cars around our car (`sim: car_mode: ours`, `CarParams.around`: steering within 3%,
  speed 5%, delay 0.02 s, dead zone 2 Speed %; tyres and the WiFi link still random).
- `boards`: for each board and direction, the planner's widest path inside the lane, and the sharpest turn it
  needs to each side, against our car's full lock: which direction to drive each board. With the report's car
  (12.8 cm): board 1 as drawn needs 94% of full lock, reversed 110%; board 2 reversed 103%, as drawn 116%.
  So the direction matters, and board 2 is beyond the report's car either way.
- `tune`: the controller retuned for our car (cross-entropy, fast simulator, the boards both ways and 16 random
  tracks), then checked in the full simulator on the boards (other cars) against the current settings by valid laps
  per minute; the better one is kept, the old file backed up.
The laptop rehearsal (car_day.md 0b) passed on the team's Windows laptop: 65 tests, a simulated drive at 17.8 ms per
frame, the car loop on its recording at 17.2 ms per frame. It found `scipy` missing from requirements.txt (fixed).

### D53: Did the results get worse? Every version since the realistic simulator, on the same runs (2026-12-11)
The full simulator has not changed its behavior since D43 (only results were added to its summary), so each
version of the code since then was run from git as it was, on the same 48 runs (both sets of D49, 24 x 60 s
each, same cars and tracks), and measured the same way (per run of 60 s):
| Version | Valid laps | Laps | Exits | Lost (of 48) | Lap < 60 s clean (of 48) | Boards: valid laps | Boards: exits |
|---|---|---|---|---|---|---|---|
| D43 (retrained for the physics) | 0.58 | 0.98 | 2.15 | **9** | 12 | 0.17 | 3.00 |
| D45 (stop-then-jump fixed) | 0.60 | **1.17** | 2.54 | 13 | **13** | 0.17 | 3.33 |
| D47 (edge guard) | **0.62** | 1.12 | 2.17 | 14 | 12 | 0.17 | 2.58 |
| D48 (own model while blind, now) | 0.58 | 1.06 | **1.85** | 14 | 11 | 0.08 | 2.25 |
No version is better than another beyond the spread of these runs: valid laps 0.58-0.62 (two laps in 48 minutes),
every one 11-13 clean first laps of 48. Exits went down (2.15 -> 1.85 per run); runs that end lost went up at D45
(the car no longer stops when it loses the line, so after a bad exit it sometimes drives on, off the board).
**Results did not get worse; the drop people remember is the change of simulator (D41) and of measure (D49).**

Per board and direction (6 runs each, all versions alike): board 1 as drawn and reversed give laps but no valid lap
(13-30 exits in 6 runs); board 2 gives the few valid laps. On board 1 as drawn the widest path needs 94% of the
report car's lock (D52): possible only with a near-perfect line through every corner, and the line is lost in the
corners (D48: the true line would halve the exits).

### D54: Safety first: only driving off the board ends a run; the floor guard (2026-12-11)
**New rules (the team's):** safety over speed. Leaving the lane is forgiven if the car comes back to the road; the
laps go on counting. Driving off the board ends the run: the board is thicker than the car's clearance, so the car
cannot climb back (the board's border is a wall). In the simulator (`Track.on_board`, `Simulator._truth`): a wheel
beyond the board's border ends the run (`fell_off`); the old rule (far from the road ends it) is gone; progress
counts only near the road, so a car that comes back further on gets no credit for what it skipped. `run.py sim`
no longer stops at the first exit (`--stop-on-exit` to get that back); the minimap draws the board's border in red.
The board picture is unchanged: the edge lines are the "curbs", and perception must see what the real camera sees.

**The current settings under these rules** (both sets, 48 runs x 60 s): 0.90 laps/min, **23 of 48 runs drove off
the board, 19 of the 24 on the real boards**, 1.6 exits/min. The falls come 0.2-1.0 s after an exit in a tight
corner: on the real boards the outer edge line runs close to the board's border there, so an exit there is
almost a fall. Setting up on the inside of a turn (`control: setup_side: -1`) was worse in fast mode; driving
slower gave a few fewer falls and fewer laps.

**Floor guard** (`perception: use_floor`, `racer/perception/markings.py: floor_mask, floor_ahead`; `control:
floor_guard`): the board's own color is learned while the line is seen well; the floor beyond the border is a
large area of another color (Lab distance over 14, not a dark marking). The share of floor straight ahead (and to
each side) is reported; the controller turns away from it at a crawl above 0.15, and stops above 0.6. On board 1
it saw the floor 1.2 s before the fall and never elsewhere; the car stopped 2.9 camera heights (9 cm) from the
border. The road color no longer drifts onto the floor once the board's color is known.
| Both sets, 48 x 60 s | Laps/min | Drove off the board | On the boards: laps/min | On the boards: drove off |
|---|---|---|---|---|
| Before (D48) | **0.90** | 23 | **0.29** | 19 of 24 |
| Floor guard | 0.42 | **2** | 0.13 | **1 of 24** |
Safety as asked, at a price in laps: (1) a car that stops before the border stays there: it cannot turn in
place and does not drive backward (D14); whether to add a short reverse maneuver is decided on car day, if the
car drives backward (car_day.md step 5); (2) on the random boards whose off-road surface differs from the road
(dark and colorful styles) the guard sees floor where there is board, and stops the car. The real boards are
white, road and board alike, as in the "light" style where it saw no false floor.
**Decision:** on. Next: switch the guard off by itself on a board whose surroundings do not match the road, and
the reverse maneuver once the real car shows it can drive backward.

### D55: The floor guard checks itself; tuning for speed under the strict rules (2026-12-11)
**Self-check** (`Perception.floor_ok`): while the line is seen well, how often "floor" shows beside the road is
followed (a slow average). On a white board, road and board alike, real floor beside the road is rare (only where
the track runs near the border); if it shows most of the time, the board around the road is simply another color,
and the floor test is switched off there (and back on if that changes). The dark random board where the guard used
to stop the car now drives; on board 1 the car still stops before the border.
The fast simulator now has the floor guard too (the floor's share from the true board outline), so tuning sees it.

**Tuning for speed** (cross-entropy, fast simulator, 48 runs, score = laps/min - 2 x falls per run - 0.1 x
exits/min, the floor thresholds included): 1.46 -> 2.77 laps/min in fast mode with 1 fall in 48. In the full
simulator (both sets, 48 x 60 s):
| | Laps/min | Drove off the board | On the boards: laps/min | On the boards: drove off | Exits/min |
|---|---|---|---|---|---|
| No floor guard (D48) | 0.90 | 23 | 0.29 | 19 of 24 | 1.6 |
| Floor guard (D54) | 0.42 | **2** | 0.13 | **1** | 0.5 |
| Floor guard + self-check (now) | 0.79 | 6 | 0.17 | 4 | 1.3 |
| ... + the speed-tuned settings | **1.04** | 22 | 0.50 | 11 | 1.7 |
The tuned settings brake later and harder before turns and guess less carefully about the part of the line not yet
seen: in the fast simulator, where the line is not lost in turns, that pays; in the full one the car falls off the
board as often as without the guard. **Decision:** safety first, as asked: the floor guard with its self-check
stays, with the settings as they were; the speed-tuned ones are not taken (`tools/safety_tune.py` reruns the
tuning, e.g. for our car on car day; its result must be checked in the full simulator before use).

### D56: Backing up away from the board's border (built; off by default) (2026-12-11)
The team found that the car can drive backward, slowly (to be measured on car day). Built:
- **Simulator:** Speed below 0 drives backward at `reverse_share` of the forward top speed (0.2-0.5 drawn per car;
  kinematic, it is slow), same dead zone and motor time constant.
- **Link:** Speed -100..0 maps from `throttle_stop` to `car: throttle_reverse_full` (0x00); manual mode: S below 0.
- **Controller** (`control: reverse_escape`): when the floor guard stops the car before the border (D54): stop 0.4 s,
  back up at Speed -70% with the wheels turned the other way (the nose swings away from the border) for up to
  1.5 s or until the border is out of sight, then drive off at full lock, at a crawl; again if the border is close
  ahead again, at most 4 times until 5 s of normal driving give the tries back. On board 1 it got the car back on
  the line and driving where it used to stay stopped.
- **Car day:** `tools/car_day.py measure --reverse-cm-s` sets the backward speed and how long to back up.

Both sets, 48 x 60 s (full simulator):
| | Laps/min | Drove off the board | On the boards: laps/min | On the boards: drove off | Lap < 60 s clean |
|---|---|---|---|---|---|
| No floor guard (D48) | 0.90 | 23 | 0.29 | 19 of 24 | 11 |
| Floor guard + self-check, stop and stay (D55) | 0.79 | **6** | 0.17 | **4** | 11 |
| ... + backing up | **0.90** | 16 | **0.42** | 13 | **13** |
Backing up gives the laps back (on the boards the most of any setting so far) but the car falls off the board
more often: once back on its way it meets the same tight corners again, while a car that stopped for good takes no
more risk. Also measured: counting only "floor on both sides" in the self-check left the guard on where the board
around the road is another color (false stops, more falls); the self-check stays as in D55.
**Decision:** built and tested, **off by default** (safety first): the team chooses between stop-and-stay (fewest
falls) and backing up (most laps, fewer falls than without the guard).

---

## The real car (15-26 Dec): main problems and how we solved them

From here on we worked on the real car and the real pink board. Each entry: the problem, what we tried, what worked.

| ID | Topic | Decision |
|---|---|---|
| R1 | Direction | Drive clockwise |
| R2 | Finding the road | Rules instead of guessing: edge lines first, each one left or right, the dashed line leads |
| R3 | Video delay | Steer from where the car will be; switch to the car's own UDP video (0.95 s -> 0.30 s) |
| R4 | Zigzag | The "yellow band": inside it the car only lines up; wider at higher speed |
| R5 | False stops | The floor guard: turn away first, stop only for floor right in front |
| R6 | Crawling in bends | More throttle near full lock |
| R7 | Speed | Slow only for bends, brake late, faster on straights |
| R8 | Same code, different result | Prove it with replays; a version is good only after 2 clean runs in a row |
| R9 | Decisions per second | A smaller top view and a smaller overlay video: 17 -> 22 per second |
| R10 | The U-turns | The limit of the car; extra speed there was dropped |

### R1: Drive clockwise
Our car turns tighter to the right (about a 20 cm circle) than to the left (about 30 cm). Clockwise, most turns
on the board are right turns, including both U-turns.

### R2: Finding the road by rules (24-25 Dec)
**Problem:** the first perception looked for the "corridor" between the two nearest lines. On the real board the
lines swapped sides, broke off in the turns, and lines of another part of the track made fake lanes. The car
followed the wrong lane or hooked into the middle of the board.
**What we did:** Yair wrote down how a person sees the road, as rules, and the perception was rebuilt around them
(`racer/perception/lanes.py`):
1. find the edge lines first;
2. each line is the LEFT or the RIGHT edge, at every moment;
3. look only about 4 camera heights ahead (far away, other parts of the track get in);
4. nothing left of the left edge or right of the right edge counts;
5. the dashed middle line is between them.

Then: **the dashed line leads.** On a manual drive the dashes were found in 87% of the frames, and a fake lane never
has them. Without dashes, the middle between the edges is used, and the car slows down.
Two more rules came from perception errors we saw in the videos: the yellow line never goes onto the floor
(once it did, and the car left the board), and it turns at most 60 degrees from dash to dash (it once jumped to a
dash of another stretch of road).

### R3: The video delay (24-25 Dec)
**Problem:** `tools/measure_latency.py` showed the picture arrives 0.95 s after a command (RTSP, as in the course's
starting point). At any real speed the car reacted to where it had been, and zigzagged or missed turns.
**What we did:** first, the steering aims from where the car *will be* when the command acts. That gave full laps,
but slow ones (about 100 s). Then a classmate told us the car also streams its video over UDP. Its protocol is
public (open projects for the same car), so we wrote our own UDP video source (`racer/sources/udp.py`).
The delay went down to **0.30 s** and the lap time to about 55 s. This was the biggest single improvement.
**A problem it caused:** once the laptop connected before joining the car's WiFi, the program quietly fell back to
RTSP, and the car drove with the slow video and the wrong settings. Now it is UDP only, and it says clearly
"Is the computer on the car's WiFi?".

### R4: Zigzag on the straights (25-26 Dec)
**Problem:** with more speed the car swung from side to side: each correction came late (the delay) and overshot.
**Tried and dropped:** aiming further ahead (cut the turns, left the track); limiting how fast the wheel turns
(the corrections got *sharper*, not softer); a tolerance zone around the line (helped a little); a median over
5 frames (more delay, more zigzag, off the board).
**What worked:** the "yellow band". Inside a band around the yellow line the car makes no correction toward it,
it only lines up with it. Later the band was made wider at higher speed (0.45 in bends, 0.9 at top speed):
faster = gentler corrections. **Lesson:** anything that adds delay makes the zigzag worse.

### R5: False stops by the floor guard (25 Dec)
**Problem:** the car stops when it sees the floor (the board's edge) ahead. In the second U-turn, next to the
board's edge, it saw some floor and stopped for no reason.
**What worked:** when floor is ahead, first turn away hard *with* throttle; stop only if the floor is right in front
and stays there for 3 frames.

### R6: Crawling in the bends (25 Dec)
**Problem:** at full lock the wheels brake the car, and it crawled through the U-turns and the left bends.
In the second lap it was even slower there than in the first.
**What worked:** a little more throttle near full lock (`lock_boost`), and for the left bends already from 10%
off centre.

### R7: Speed (25-26 Dec)
**What worked:** look ahead for bends and slow down only for them, brake late (as hard as is safe), and drive faster
on the straights. A constant speed everywhere was slower. Every speed step was small (+4%) and kept only after two
good runs. **Found on the way:** the battery matters a lot. A charged car is clearly faster, so we tested charged.

### R8: "Is this really the same code?" (25 Dec)
**Problem:** we went back to a version that had done 3.9 laps a minute, and it failed. It looked like the code had changed.
**What we did:** we ran the same recorded drive through the current code and through the old commit
(`tools/replay_check.py`): the commands were identical, frame by frame. So the code was the same; the difference came
from small changes in the car's path and the battery. **Rule since then:** a version counts as good only after two
clean runs in a row, and every good version is saved as a Git branch.

### R9: More decisions per second (25 Dec)
**Problem:** the camera sends 25 frames a second, but the laptop made only about 17 decisions a second.
**What worked:** measuring each step showed most of the time goes to perception. A smaller top view (20 pixels per
camera height instead of 30) made it about 35% faster with the same steering (checked on recordings), and the overlay
video is saved at half size. Result: about 22 decisions a second. Our laptop is 2-3 times slower than the dev machine,
so it should be on its charger.

### R10: The U-turns are the limit (26 Dec)
**Problem:** the middle of the U-turn is tighter than the car's tightest circle, so the car always runs near the
outer edge there.
**Tried and dropped:** +3.5% speed in the bends (off the board); entering the U-turn from the outside of the road
(no gain, and not enough room at a higher speed); remembering the track from the previous lap (the driving got worse).
**Decision:** keep the bends' speed where it is safe. This is the final version: about 4.3 laps a minute.
