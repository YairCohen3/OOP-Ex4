# Simulator

## Existing simulators (review, 9 Dec)
We needed: boards like ours, our camera and car, video delay and noise, a laptop without a GPU, Python, faster than real time.

| Simulator | Why not for us |
|---|---|
| [Donkey Car](https://docs.donkeycar.com/guide/deep_learning/simulator/) | 3D tracks unlike our boards, needs a GPU |
| [Gym-Duckietown](https://github.com/duckietown/gym-duckietown) | closest, but fixed road tiles and a robot that drives like a tank |
| [CARLA](https://carla.readthedocs.io/en/latest/getting_started/) | very heavy (strong GPU, ~20 GB), full-size cars |
| [AirSim](https://www.microsoft.com/en-us/research/project/airsim) | archived, heavy, full-size vehicles |
| [AWS DeepRacer](https://aws.amazon.com/deepracer/faqs/) | cloud service, closed in 2025, no custom tracks |

**Decision: build our own.** The board is flat, so the camera view can be drawn exactly from a top-down picture of it.

## Our simulator
Code: `racer/sim/`. It plugs in like the real car (video in, Wheel and Speed out), so the same code drives both.
For every camera pixel we work out which point of the board it sees, and take its color from the board's picture.

| Part | What it has |
|---|---|
| Tracks | random tracks (loops, S-bends, U-turns, random colors and sizes) and the real boards, from photos at true size |
| Camera | height, tilt, lens from the camera profile; noise, blur, glare |
| Car | physics: steering servo, motor with a dead zone, tyres, battery; numbers from our car |
| Video link | frames arrive late, some are lost |
| Truth | knows where the car really is: counts laps and exits exactly |

**How close is it?** The car's speed was fitted to top-down videos of our car, and the pink board was drawn from a
top-down video of it. Still, the real video delay and motor were harder, so the final tuning was done on the real board
([training_and_benchmark.md](training_and_benchmark.md)).
