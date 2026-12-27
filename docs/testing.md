# Testing strategy

Four levels, from fast to real. A change moves on only if it passed the level before.

| Level | How | What we check |
|---|---|---|
| 1. Unit tests | `py -m pytest -q` | perception on boards with a known road, commands in range, the car's UDP packets, the simulator's car model and lap counting, the web page |
| 2. Simulator | `py tools/benchmark.py` | laps per minute and exits on 20 tracks the car never trained on |
| 3. Replays | `py tools/replay_check.py` | how a change would steer on a recorded drive, before trying it on the car |
| 4. Real car | 1-minute runs, filmed from above | laps per minute, exits, zigzag; good only after two clean runs in a row |

Safety, checked by hand: Stop, Space and Finish stop the car at once.
Covered by tests: the car stops when the line is lost, before the floor, and when the program closes; the web page's heartbeat.

**Rules we kept:** safety before speed, one change at a time, a saved branch for every good version.
