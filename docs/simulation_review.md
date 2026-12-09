# Short Review of Related Simulators

**Assignment task 3** · 2026-12-09 · Supports decision [D7](decisions.md#d7-build-our-own-simulator-2026-12-09)

## Goal

Choose a simulator for designing, training and testing our control loop.
The simulator must be **as close as possible to the real car's video and control behavior**.
The decision is between adopting an existing simulator and building our own.

## What we need from a simulator

These criteria come from the SRS and from what the sample videos showed (decision D17):

| # | Criterion | Why it matters |
|---|---|---|
| 1 | **Looks like our mats**: both the colorful mat and the white board, plus random variations | Perception is tuned on what the simulator shows |
| 2 | **Custom tracks** from a photo of a real mat, and randomly generated ones | We must generalize to unseen boards (D6) |
| 3 | **Camera model**: a camera a few cm above the floor, wide-angle lens distortion, configurable per car | The real camera is very low with a distorted wide lens |
| 4 | **Car model**: a small car with front-wheel steering, calibrated from the real car | Turning radius decides whether hairpins are possible |
| 5 | **Latency and noise**: video delay, blur, glare | Main causes of sim-to-real failure (D2) |
| 6 | **Runs on a regular Windows laptop without a GPU** and installs easily | KISS, and the team's hardware |
| 7 | **Python integration**, and faster than real time | Training runs thousands of laps |
| 8 | **Actively maintained** | We cannot afford to fix a broken tool |

## Candidates

### 1. Donkey Car simulator (gym-donkeycar)
A Unity-based simulator for small DIY self-driving RC cars, controlled from Python through a Gym interface.
The simulator is a separate downloaded program that talks to Python over a network socket.
Its latest "Race Edition" release dates from November 2022.

- **Strengths:** made for small RC cars; FPV camera; ready-made tracks, including generated roads.
- **Weaknesses:** the tracks are 3D scenes that look nothing like our mats. Adding a custom mat means
  editing the Unity project. Unity rendering uses the GPU. Real-time pace limits fast training.
  No recent releases.

### 2. Gym-Duckietown
A lane-following simulator for the Duckietown educational robots, written in Python with OpenGL (Pyglet).
It ships with domain randomization, camera distortion, and differential-drive physics.

- **Strengths:** pure Python, fast, and it has exactly the sim-to-real features we want
  (randomization, lens distortion).
- **Weaknesses:** the world is built from Duckietown's own road tiles and markings, not our mats.
  The robot is differential-drive (two independently driven wheels), not a car with front-wheel steering,
  so its motion does not match our RC car.

### 3. CARLA
A high-fidelity, open-source urban driving simulator built on Unreal Engine.

- **Strengths:** very realistic; widely used in research; a rich Python API.
- **Weaknesses:** heavy. Its documentation recommends a dedicated GPU on the level of an
  NVIDIA 2070 with at least 8 GB of video memory, and about 20 GB of disk.
  It simulates full-size cars in cities, not a toy car on a floor mat. Clearly against KISS.

### 4. Microsoft AirSim
An Unreal Engine simulator for drones and cars.

- **Weaknesses:** Microsoft archived the project. The code is still available but receives no updates.
  Also heavy (Unreal Engine) and aimed at full-size vehicles and drones.

### 5. AWS DeepRacer
A 3D racing simulator paired with a 1/18-scale autonomous car, trained with reinforcement learning.

- **Weaknesses:** the hosted service closed on 15 December 2025. It now exists only as an
  open-source solution that is deployed into your own AWS account, so it is cloud-based and costs money.
  The simulator does not let developers add their own tracks.
  It is also built around reinforcement learning, which we rejected (D8).

### 6. Build our own (planar simulator in Python)
Render the FPV view by projecting a top-down image of the track mat through a camera model.
The mat is flat, so a ground-plane projection gives an accurate floor view.
Move the car with a simple kinematic model (bicycle model) whose parameters are calibrated from the real car.

- **Strengths:** the floor looks like the real mats, because it **is** the real mat image (or a generated one
  in the same style). Full control over the camera (height, tilt, field of view, lens distortion),
  latency and noise. Pure Python with NumPy and OpenCV, runs without a GPU, much faster than real time.
  Same language and libraries as the rest of the system.
- **Weaknesses:** we must build and validate it ourselves. No 3D background (people, furniture),
  which is acceptable because perception crops everything above the road (FR-2.4).
  No complex physics such as skidding. Kept simple on purpose; if needed, a simple slip factor can be added.

## Comparison

✓ = meets the criterion · ~ = partly · ✗ = does not meet it

| Criterion | Donkey | Duckietown | CARLA | AirSim | DeepRacer | **Own** |
|---|---|---|---|---|---|---|
| 1. Looks like our mats | ✗ | ✗ | ✗ | ✗ | ✗ | **✓** |
| 2. Custom tracks | ~ (Unity editing) | ~ (tiles only) | ~ (map editing) | ~ | ✗ | **✓** |
| 3. Low camera, lens distortion | ~ | ✓ | ✓ | ✓ | ~ | **✓** |
| 4. Small car with front-wheel steering | ✓ | ✗ | ✗ (full size) | ✗ | ✓ | **✓** |
| 5. Latency and noise | ~ | ✓ | ~ | ~ | ~ | **✓** |
| 6. Laptop, no GPU, easy install | ✗ | ✓ | ✗ | ✗ | ✗ (cloud) | **✓** |
| 7. Python, faster than real time | ~ | ✓ | ~ | ~ | ✗ | **✓** |
| 8. Maintained | ~ | ~ | ✓ | ✗ | ~ | n/a |

## Conclusion

No existing simulator shows our mats, and most are too heavy for a regular laptop.
The closest in spirit is **Gym-Duckietown**: lightweight Python, domain randomization and lens distortion.
We borrow those ideas, but its tile world and differential-drive robot do not match our setup.

**Decision (confirms D7):** build our own planar simulator in Python. It will:
- render the FPV view from a top-down image of a real mat ("real mat" mode) or a generated one;
- use a calibrated camera model, including lens distortion;
- move the car with a kinematic bicycle model, calibrated from the real car;
- add latency, noise, blur and glare;
- run faster than real time for training.

**How we will check that it is "as close as possible" to reality** (details in the design for task 4):
- Put the simulated camera at the same position on the mat as in a real frame,
  and compare the two images side by side.
- Run the same perception code on real and simulated frames and compare the outputs.
- Once we have the car, compare simulated and real trajectories for the same commands.

## Sources
- Donkey Car simulator: [docs.donkeycar.com](https://docs.donkeycar.com/guide/deep_learning/simulator/),
  [gym-donkeycar releases](https://github.com/tawnkramer/gym-donkeycar/releases)
- Gym-Duckietown: [github.com/duckietown/gym-duckietown](https://github.com/duckietown/gym-duckietown)
- CARLA: [carla.readthedocs.io, quick start](https://carla.readthedocs.io/en/latest/getting_started/)
- AirSim: [Microsoft Research project page](https://www.microsoft.com/en-us/research/project/airsim)
- AWS DeepRacer: [FAQ](https://aws.amazon.com/deepracer/faqs/)
