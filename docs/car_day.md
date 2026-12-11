# The day the car arrives: checklist

What to measure first, in this order, and where each number goes. Everything else (perception,
control, the simulator) is already built and tuned for the car's published and reported numbers;
these steps replace the guesses with our car's own.

## 0. Before
- Charge the battery fully (100 mAh, about 15 minutes of driving; the speed drops as it runs down).
- Keep the laptop on its charger (power saving adds video delay).
- Choose the car's speed mode (the car has 3: about 1.7, 2.5 and 3 km/h at full throttle). The software works
  in any of them; the simulator trains on all three. Write down which one is used, and use the same one always.

## 0b. Rehearsal on our laptop, before the car arrives (about 10 minutes)
The whole chain, on the laptop we will use, without the car: if anything fails here, it is the installation, not
the car or the WiFi.
- [ ] Install (README, section 1), then `python -m pytest -q`: all tests pass.
- [ ] A simulated drive on board 1, which also records the camera's picture:
      `python run.py sim --track tracks/board1.yaml --duration 30`
      A window shows the drive; the run is saved in `runs/sim_board1_<time>/` (`original.mp4` = the camera,
      `overlay.mp4` = what the car saw and decided, `commands.csv` = every command).
- [ ] The real car's loop on that recording, nothing sent anywhere:
      `python run.py car --dry-run --video runs/sim_board1_<time>/original.mp4`
      Press G: the overlay must show the line found and Wheel/Speed changing; SPACE stops, Q quits.
- [ ] Note how many milliseconds a frame takes (printed at the end, and in the overlay with `--debug`): it must
      stay well under 50 ms (20 frames per second).

## 1. The video
- [ ] Frame rate and size: expected 1280 x 720 at 20 frames per second (maker). `config.yaml: sim: fps` and the
      camera profile assume this.
- [ ] Timestamps: does the stream give each frame's capture time? The control loop measures speed over the
      time between frames; with arrival times instead, WiFi jitter becomes speed noise (D41).
- [ ] Lost and late frames: count them over a minute (the simulator assumes 0-5% lost, short stalls).

## 2. The camera profile
- [ ] Lens: print a checkerboard, film it from several angles, `python tools/calibrate.py` (intrinsics).
- [ ] Mounting: camera height (expected 3.2 cm) and tilt (expected 2.4 degrees up): place the car on a straight
      stretch of a board and run the floor fit (`tools/calibrate.py`, decision D24). Result: `profiles/<car>.yaml`.

## 3. Sending commands
Exactly as the course's starting point: UDP packets to 172.16.11.1:23458, video from rtsp://172.16.11.1/live/ch00_1 (D44).
- [ ] Join the car's WiFi; open the RTSP URL in VLC first (if VLC shows nothing, it is the network, not our code).
- [ ] `python run.py car --manual`, car lifted off the floor or in an open space: G, then A / D / W / S / X.
- [ ] Check the directions: A (Wheel down) must turn left, W must drive forward. If the steering is reversed, swap
      `car: steer_left` and `steer_right`; if the car drives backward, set `throttle_full` below 0x80 (e.g. 0x00).
- [ ] Straight ahead: with Wheel 50% (C), does it drive straight? If not, adjust `car: steer_center` (or leave it to
      the calibration drive, which measures the straight-ahead Wheel %).

## 4. The calibration drive (about 30 s)
The car follows the line with its normal steering while the throttle runs a test schedule: a slow ramp until
the car starts to move, then steps above that point and some coasting (`racer/car_calibration.py`).
Every frame is logged with its odometry (any recorded run's `commands.csv` has the columns).
- [ ] Put the car on the line on a board, `python run.py car --calibrate`, press G. It stops by itself after about 25 s
      and prints the car's numbers (also saved as `calibration.json` in the run's folder). It may leave the track in the
      faster steps; that is fine for this drive.
- [ ] Or fit any recorded drive later: `python tools/calibrate_car.py fit runs/<folder>/commands.csv`
- [ ] Copy the printed settings into `config.yaml` (`control:` and `sim: car:`): tightest turn each way,
      straight-ahead Wheel %, total delay, top speed, dead zone, motor time constant.

Tried on 6 simulated cars whose numbers are known (`python tools/calibrate_car.py sim`): dead zone within
2-3 Speed %, total delay within 0.06 s, motor time constant within 0.05 s, straight-ahead Wheel % within 1-3%,
the steering limits 6-8% below the slow-speed geometry (at driving speed the car really turns that much less:
tyre slip and the gyro).

## 5. Circles, to check the steering limits
- [ ] Full lock left, then right, at a slow constant Speed %: measure the diameter of the circle drawn by the
      **middle of the car** (between the axles), in cm (expected about 25-26 cm; the friend's report found the left
      side wider on some cars). Compare with step 4.

- [ ] **More steering than 0x40 / 0xC0?** The tightest turn is what decides the exits: in the simulator a car that
      turns 20% tighter leaves the boards 72% less often (D48). The starting point uses 0x40 / 0xC0 as full lock, but
      the byte goes from 0x00 to 0xFF. With the car lifted, send 0x30 / 0xD0, then 0x20 / 0xE0 (manual mode, or
      `car: steer_left` / `steer_right`) and watch the front wheels: if they turn further, measure the circle again.
      Stop at the first value where the wheels stop turning further, or the servo strains (buzzes): keep the last
      value before it.
- [ ] **Which way to drive.** We choose the direction (the algorithm is the same both ways): step 5b tells which.

- [ ] **Backing up** (D56; the team found it possible but slow). Manual mode, S until the speed is below 0: the car
      must drive backward (if it does not, set `car: throttle_reverse_full` to the byte that does, e.g. 0x40). At
      Speed -70%, measure how far it goes in 2 s, and give it to `tools/car_day.py measure --reverse-cm-s <cm per s>`
      (it sets how long the car backs up when it stops before the board's border).
- [ ] **The floor beyond the board:** put the car facing the board's border, about 10 cm from it, run
      `py run.py car --dry-run --debug` with the car's video: the overlay must report floor ahead (D54). If the
      floor is close in color to the board, lower `perception: floor_contrast` until it does.

## 5b. The fast loop: settings for our car (about an hour, mostly waiting)
`tools/car_day.py` turns the measurements into settings for our car (D52):
- [ ] `py tools/car_day.py measure --calibration runs/<calibration folder>/calibration.json --circle-left <cm> --circle-right <cm>`
      saves `trained/our_car.yaml`. From then on the controller uses our car's numbers, and the simulator draws its
      cars around our car (not around the report's).
- [ ] `py tools/car_day.py boards`: for each board and direction, the sharpest turn the widest path inside the lane
      asks for, as a share of our car's full lock, and which direction to drive each board. Above 100%: no path
      inside the lane exists at that turn for our car.
- [ ] `py tools/car_day.py tune`: retunes the controller for our car (fast simulator, the boards and random tracks),
      then compares the new settings with the current ones in the full simulator on the boards, by valid laps per
      minute, and keeps the better ones in `trained/control.yaml` (the old file stays as
      `trained/control_before_car_day.yaml`). Takes about 15-60 minutes, depending on the laptop.
- [ ] Back to step 6 with the kept settings. To undo everything: delete `trained/our_car.yaml` and put
      `control_before_car_day.yaml` back as `control.yaml`.

## 6. First drives
- [ ] `python run.py car`, G to go, SPACE to stop, Q to quit. Start with `control: max_speed` low (3 camera heights
      per second, about 10 cm/s), on board 1.
- [ ] Record every run (`runs/`): the overlay video shows what the car saw and decided.
- [ ] Raise the speed step by step while there are no exits.

## 7. Is the simulator right?
- [ ] With `trained/our_car.yaml` in place (step 5b), the simulated cars are already ours (with small errors).
- [ ] Drive the same board in the simulator and on the real car; compare speed, lap time and where it struggles.
- [ ] If they differ, adjust the simulated car (grip `mu`, `rolling`, `motor_brake`, `steer_play_deg`) until they
      agree, then train again (`python tools/control_study.py tune --study car ...`).
