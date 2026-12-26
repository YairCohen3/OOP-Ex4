# Decision log

Our main decisions and why we made them.
D1-D56: the simulator stage (9-11 Dec), one line each.
R1-R10: the real car (15-26 Dec), with the problem, what we tried and what worked.

## The simulator stage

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
| D36 | The real car's numbers | Camera 3.2 cm high (1 camera height = 3.2 cm), about 13 cm tightest turning radius, from a hardware report |
| D37 | Real boards in the simulator | Boards built from photos at true size; every lane exit counted, the run goes on |
| D38 | Lane planner | A wider path through the turns: built and measured, off |
| D39 | Line memory, delay | Remember the line for a moment; steer from where the car will be after the video delay |
| D40 | Control study | Four steering methods compared in the simulator; MPC won there |
| D41 | Simulator physics | Tyres, DC motor with a dead zone, servo, battery, a video link that drops and delays frames |
| D42 | Measuring our car | A short calibration drive measures speed per Speed % and the dead zone |
| D43 | Retraining | Training run again on the simulator with physics |
| D44 | Talking to the car | Commands as UDP packets, exactly as in the course's starting point |
| D45 | No "stop, then jump" | The car learns the throttle that keeps it rolling and never drops below it, so it never stops and then shoots off |
| D46 | Why the car left the boards | Always at full lock: the boards' turns are as tight as the car's circle |
| D47 | Edge guard | Turn away from an edge line the car is pointing at in a tight turn |
| D48 | What causes exits | Measured: the video delay and the turning radius, not grip |
| D49 | The score | Valid laps per minute: a lap with an exit does not count |
| D50 | A turn latch | Tried, worse, dropped |
| D51 | Dashes with road all round | Tried, off |
| D52 | Car-day loop | `tools/car_day.py`: from our car's measurements to tuned settings in one sitting |
| D53 | Did results get worse? | Every version re-run on the same 48 runs: no |
| D54 | Safety first | Leaving the lane is forgiven; driving off the board ends the run; the floor guard stops the car before the edge |
| D55 | Floor guard self-check | The guard checks itself, so a floor like the board does not cause false stops |
| D56 | Backing up | Built, off by default: stopping is safer |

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
