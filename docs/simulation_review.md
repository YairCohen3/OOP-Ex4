# Short review of related simulators

Written 9 Dec 2026, before we built anything. The question: use an existing simulator, or build our own?

## What we need
1. It looks like our boards (a flat board with lines), and we can add our own boards.
2. A low camera with a wide, distorted lens, set per car.
3. A small car with front-wheel steering, set from the real car.
4. Video delay and image noise (the main reasons things that work in a simulator fail on the real car).
5. Runs on a normal Windows laptop without a GPU, installs easily.
6. Works from Python and runs faster than real time (training drives thousands of laps).

## The candidates
| Simulator | What it is | Why not for us |
|---|---|---|
| **Donkey Car (gym-donkeycar)** | Unity simulator for small DIY RC cars | its tracks are 3D scenes, nothing like our boards; adding a board means editing the Unity project; needs a GPU; no recent releases |
| **Gym-Duckietown** | Python lane-following simulator for small robots | the closest in spirit (light, randomization, lens distortion), but its world is made of Duckietown road tiles and its robot drives like a tank, not like a car |
| **CARLA** | realistic city driving, Unreal Engine | very heavy: a strong GPU and about 20 GB; full-size cars in cities |
| **AirSim** | Microsoft's drones and cars simulator | archived, no updates; also heavy and for full-size vehicles |
| **AWS DeepRacer** | 3D racing with a 1/18 car | the hosted service closed (Dec 2025); cloud and paid; no custom tracks; built for reinforcement learning |
| **Build our own** | draw the camera view from a top-down picture of the board | we have to build and check it ourselves |

| Need | Donkey | Duckietown | CARLA | AirSim | DeepRacer | Our own |
|---|---|---|---|---|---|---|
| 1. Looks like our boards | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| 2-3. Our camera and car | ~ | ~ (tank drive) | ~ | ~ | ✗ | ✓ |
| 4. Delay and noise | ~ | ✓ | ~ | ~ | ~ | ✓ |
| 5. Laptop, no GPU | ✗ | ✓ | ✗ | ✗ | ✗ (cloud) | ✓ |
| 6. Python, faster than real time | ~ | ✓ | ~ | ~ | ✗ | ✓ |

## Decision
**We build our own simulator in Python.** The board is flat, so the camera view can be drawn exactly from a top-down
picture of the board (a real photo or a generated board). We take Duckietown's good ideas (randomization, lens
distortion) and add our car, our camera and the video delay. How it turned out: [simulator_design.md](simulator_design.md).

## Sources
- Donkey Car: [docs.donkeycar.com](https://docs.donkeycar.com/guide/deep_learning/simulator/), [gym-donkeycar releases](https://github.com/tawnkramer/gym-donkeycar/releases)
- Gym-Duckietown: [github.com/duckietown/gym-duckietown](https://github.com/duckietown/gym-duckietown)
- CARLA: [carla.readthedocs.io](https://carla.readthedocs.io/en/latest/getting_started/)
- AirSim: [Microsoft Research](https://www.microsoft.com/en-us/research/project/airsim)
- AWS DeepRacer: [FAQ](https://aws.amazon.com/deepracer/faqs/)
