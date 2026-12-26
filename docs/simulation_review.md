# Review of existing simulators

Written 9 Dec, before we built anything: use an existing simulator, or build our own?

**What we need:** looks like our boards; our camera and car; video delay and noise; runs on a laptop without a GPU;
works from Python and faster than real time (for training).

| Simulator | What it is | Why not for us |
|---|---|---|
| Donkey Car | Unity simulator for small RC cars | 3D tracks unlike our boards, needs a GPU |
| Gym-Duckietown | Python lane-following for small robots | closest, but its roads are fixed tiles and its robot drives like a tank |
| CARLA | realistic city driving | very heavy (strong GPU, ~20 GB), full-size cars |
| AirSim | Microsoft's car and drone simulator | archived, heavy, full-size vehicles |
| AWS DeepRacer | 3D racing, 1/18 car | cloud service, closed in 2025, no custom tracks |

**Decision: build our own.** The board is flat, so the camera view can be drawn exactly from a top-down picture of
the board. See [simulator_design.md](simulator_design.md).

Sources: [Donkey Car](https://docs.donkeycar.com/guide/deep_learning/simulator/),
[Gym-Duckietown](https://github.com/duckietown/gym-duckietown),
[CARLA](https://carla.readthedocs.io/en/latest/getting_started/),
[AirSim](https://www.microsoft.com/en-us/research/project/airsim),
[AWS DeepRacer](https://aws.amazon.com/deepracer/faqs/).
