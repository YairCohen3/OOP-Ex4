# 🛠️ Tools

Small scripts we used along the way. You don't need any of them to drive the car.
Run them from the repo folder, like `py tools/count_laps.py video.mp4`.

### After a run

| Script | What it does |
|---|---|
| [count_laps.py](count_laps.py) | counts the laps in a video filmed from above |
| [replay_check.py](replay_check.py) | runs the driver again on a recorded run, without the car, and checks the commands |
| [perception_check.py](perception_check.py) | a picture sheet of what the car saw in a run: edge lines, dashes, center line |
| [bench_perception.py](bench_perception.py) | how many milliseconds a frame takes on this laptop |
| [measure_latency.py](measure_latency.py) | how late the car's video is, from a drive with many turns |

### Car and camera setup

| Script | What it does |
|---|---|
| [probe_udp.py](probe_udp.py) | checks the car's video stream: size, codec, frames per second |
| [calibrate.py](calibrate.py) | makes a camera profile from a video of a straight road |
| [calibrate_car.py](calibrate_car.py) | measures the car itself (steering, speed) from a calibration drive |
| [topdown_track.py](topdown_track.py) | follows the car in a video filmed from above, in board millimetres |
| [make_real_track.py](make_real_track.py) | turns a photo of a real board into a simulator track |

### Training and benchmark

| Script | What it does |
|---|---|
| [train.py](train.py) | searches the best controller settings in the simulator |
| [benchmark.py](benchmark.py) | drives 20 unseen simulator tracks and reports laps and exits |
| [control_study.py](control_study.py) | compares steering and speed methods in the simulator |
| [car_day.py](car_day.py) | from the car's measured numbers to tuned settings, in about an hour |

Each script explains its options at the top of the file.
