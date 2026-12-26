# Testing strategy

We test in four layers, from fast and cheap to slow and real. A change moves to the next layer only if it passed the one before.

## 1. Unit tests (seconds)
`py -m pytest -q` runs the automatic tests in `tests/`:
- **Perception:** synthetic boards with a known road. The middle line must be found in the right place.
- **Control:** the wheel turns the right way, speed limits hold, commands stay in range (Wheel 0-100%, Speed forward only).
- **Car link:** the UDP packets match the course's starting point, bad packets are rejected, the command is re-sent
  all the time, and closing stops the car.
- **Simulator:** tracks load, the car model behaves (turning circle, speed, backing up), laps and exits are counted right.
- **Web app:** the page lists the boards, the keys and the heartbeat work, and a whole session runs on a recorded video.

## 2. Simulator (minutes)
- `py tools/benchmark.py`: 20 tracks the car never trained on, random cars and video delays. We look at laps per minute and exits.
- `py tools/perception_check.py`: the line found vs. the true line.
- `py run.py sim --track tracks/real_pink.yaml`: the real pink board at true size.

## 3. Replay on real recordings (minutes)
Every run on the car saves its video. `py tools/replay_check.py` runs a saved drive through the current code:
- shows how a change would have steered on that drive, before we try it on the car;
- proves that two versions are the same code (identical commands frame by frame).

## 4. The real car (one minute each)
- 1-minute runs on the board, filmed from above with a phone.
- A version counts as good only after **two runs in a row** with no exit.
- We measure laps per minute, the stop reason and the zigzag (see [training_and_benchmark.md](training_and_benchmark.md)).
- Safety checks by hand: cut the video (the car must stop), close the page (the car must stop),
  press Stop or Space (the car must stop at once).

## Rules we kept
- Safety before speed.
- One change at a time, so we know what helped.
- Every good version saved as a Git branch, so we can always go back.
