# Our simulator

Code: `racer/sim/`. The simulator plugs in like the real car (video in, Wheel and Speed out), so the same code drives both.

**How it draws the camera view:** the board is flat, so for every pixel of the camera we work out which point of the
board it sees and take its color from a top-down picture of the board.

| Part | What it has |
|---|---|
| Tracks | random tracks (loops, S-bends, U-turns, random colors and sizes, same track for the same seed) and the real boards, made from photos at true size (`tracks/real_pink.yaml`) |
| Camera | height, tilt, field of view and lens distortion from the camera profile; noise, blur, glare |
| Car | a model with physics: steering servo, motor with a dead zone, tyres, battery. Numbers from our car (camera 3.2 cm high, wheelbase 4.4 cm) |
| Video link | frames arrive late, some are lost |
| Truth | knows where the car really is: counts laps and exits exactly |

It runs in real time with a window, or as fast as possible for training and the benchmark.

**How close is it?** The car's speed was fitted to top-down videos of our car, and the pink board was drawn from a top-down video of it.
Still, the real car's video delay and motor were harder than in the simulator, so the final tuning was done on the
real board ([training_and_benchmark.md](training_and_benchmark.md)).
