# The day the car arrives: checklist

What to measure first, in this order, and where each number goes. Everything else (perception,
control, the simulator) is already built and tuned for the car's published and reported numbers;
these steps replace the guesses with our car's own.

## 0. Before
- Charge the battery fully (100 mAh, about 15 minutes of driving; the speed drops as it runs down).
- Keep the laptop on its charger (power saving adds video delay).
- Choose the car's speed mode (the car has 3: about 1.7, 2.5 and 3 km/h at full throttle). The software works
  in any of them; the simulator trains on all three. Write down which one is used, and use the same one always.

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
- [ ] How Wheel % and Speed % reach the car (the app's WiFi protocol, or a transmitter). This is still open.
- [ ] Check the direction: Wheel 0% must be full left, 100% full right; Speed 0% must stop.

## 4. The calibration drive (about 30 s)
The car follows the line with its normal steering while the throttle runs a test schedule: a slow ramp until
the car starts to move, then steps above that point and some coasting (`racer/car_calibration.py`).
Every frame is logged with its odometry (any recorded run's `commands.csv` has the columns).
- [ ] Run it on a board, with the car on the line.
- [ ] `python tools/calibrate_car.py fit runs/<folder>/commands.csv`
- [ ] Copy the printed settings into `config.yaml` (`control:` and `sim: car:`): tightest turn each way,
      straight-ahead Wheel %, total delay, top speed, dead zone, motor time constant.

Tried on 6 simulated cars whose numbers are known (`python tools/calibrate_car.py sim`): dead zone within
2-3 Speed %, total delay within 0.06 s, motor time constant within 0.05 s, straight-ahead Wheel % within 1-3%,
the steering limits 6-8% below the slow-speed geometry (at driving speed the car really turns that much less:
tyre slip and the gyro).

## 5. Circles, to check the steering limits
- [ ] Full lock left, then right, at a slow constant Speed %: measure the circle's diameter on the floor (expected
      about 25-26 cm; the friend's report found the left side wider on some cars). Compare with step 4.

## 6. First drives
- [ ] Start with `control: max_speed` low (3 camera heights per second, about 10 cm/s), on board 1.
- [ ] Record every run (`runs/`): the overlay video shows what the car saw and decided.
- [ ] Raise the speed step by step while there are no exits.

## 7. Is the simulator right?
- [ ] Put the measured numbers into `config.yaml: sim: car:` and set `sim: randomize: false`.
- [ ] Drive the same board in the simulator and on the real car; compare speed, lap time and where it struggles.
- [ ] If they differ, adjust the simulated car (grip `mu`, `rolling`, `motor_brake`, `steer_play_deg`) until they
      agree, then train again (`python tools/control_study.py tune --study car ...`).
