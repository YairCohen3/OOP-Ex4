# Our simulator

Code: `racer/sim/`. Run it: `py run.py sim` (a random track) or `py run.py sim --track tracks/real_pink.yaml` (the real pink board).
Why we built our own instead of using an existing one: [simulation_review.md](simulation_review.md).

## The idea
The board is flat, so the car's camera view can be made from a top-down picture of the board: for every pixel we work
out which point of the floor it sees, and take that point's color. The simulator plugs into the driving code exactly
like the real car (a video source in, Wheel and Speed out), so the same code drives both.

## The parts
**Tracks**
- Random tracks: closed loops with S-bends and U-turns, both styles (dark road / light road), random colors, road widths
  and dash sizes. Every track comes back the same from its seed.
- Real boards from photos: `py tools/make_real_track.py photo.jpg --corners ... --size 70 100` straightens a photo of a
  board to its true size (`tracks/real_pink.yaml`, `tracks/real_board1.yaml`, `tracks/real_board2.yaml`).
- Added realism: hand-drawn lines, seams, glare, shadows.

**Camera:** height, tilt, field of view and lens distortion from the camera profile, plus noise, blur and light changes.

**Car:** a "bicycle" model with physics: a steering servo (with play and a trim error), a DC motor with a dead zone,
tyres with limited grip, a battery that runs down. The numbers come from our car: camera 3.2 cm high, wheelbase
4.4 cm, about 13 cm tightest turning radius.

**Video link:** frames arrive late (the delay is set per run), some are lost, and sometimes the stream stalls,
like the real WiFi link.

**Truth:** the simulator knows where the car really is, so it counts laps and exits exactly and measures the distance
from the middle line. That is what training and the benchmark use.

## Two modes
- **Real time**, with a window: to watch the car drive.
- **Fast**, no window: as fast as the computer can, for training and the benchmark.

## How close is it to the real car?
- Side by side, a simulated frame and a real one with the same camera profile look alike (road shape, dash size, horizon).
- The car model was matched to top-down videos of our car.
- But the real car still surprised us: the real video delay (0.95 s with RTSP), the motor's dead zone and the battery
  were bigger than in the simulator. So the final tuning was done on the real board
  (see [training_and_benchmark.md](training_and_benchmark.md)).
