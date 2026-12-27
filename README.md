# 🏎️ The Amazing Race: a self-driving FPV RC car

A small WiFi RC car with a camera on its roof drives around a track **by itself**.
The goal: as many laps as possible in one minute without leaving the track.

**How it works:** 📷 the car sends its video → 💻 the laptop finds the road → 🕹️ the laptop sends steering and speed back.

> 🏆 **Result:** about **5.4 laps per minute** on the pink board, with no exits.

https://github.com/user-attachments/assets/d2e4101b-68af-4ee4-8b11-3ad700bc9d82

---

## 🏁 Our best run

A full minute on the pink board.
**Left:** what the car sees. Red is the road edge, yellow is the center line. **Right:** the same run from above.

<!-- best run video: drag "The Amazing Race - best run.mp4" here in the GitHub editor -->

---

## ⚙️ Install
*Windows, once.*

1. Install [Python 3.10 or newer](https://www.python.org/downloads/) and tick **"Add Python to PATH"**.
2. Download this repo (green **Code** button → **Download ZIP**) and unzip it.
3. Open a terminal in the folder and run:
   ```
   py -m pip install -r requirements.txt
   ```

---

## 🚗 Run with the car

1. Put the car on the board, on a straight, in the middle of the road, facing **clockwise** (seen from above).
2. Turn the car on and connect the laptop to the **car's WiFi**.
3. Double-click `run_web.cmd`. The page opens in the browser.
4. Choose the settings:

| Setting | Options |
|---|---|
| **Board** | White board / Pink board |
| **Time** | 1 min / No limit |
| **Driving** | Self-driving / Manual |

5. Click **Connect to the car**. The car's video shows up with the yellow line. Nothing moves yet.
6. Drive:

| Button | Key | What it does |
|---|---|---|
| **Go** | `G` | start driving |
| **Stop** | `Space` | stop the car |
| **Finish** | `Q` | end the run |

Each run is saved in `runs/`: the car's video, the video with the overlay, and a CSV of the commands.

---

## 🖥️ Run in the simulator
*No car needed.*

```
py run.py sim
```
A window opens and the simulated car drives a random track for one minute. `Q` closes it.

| Command | What it does |
|---|---|
| `py run.py sim --track tracks/real_pink.yaml` | drive the real pink board |
| `py run.py sim --seed 5` | another random track |
| `py run.py sim --debug` | also show the view from above |

At the end it prints the laps and exits, and saves the run in `runs/`.

---

## 📁 Files

| | File | What's inside |
|---|---|---|
| 🏁 | [races/](races/) | our best race |
| 📋 | [SRS](docs/SRS.md) | requirements |
| 🧭 | [Design and decisions](docs/decisions.md) | how the car sees the road, main decisions, problems and how we solved them |
| 📊 | [Results](docs/results.md) | results and conclusions |
| 🎯 | [Training and benchmark](docs/training_and_benchmark.md) | how we tuned and measured the car |
| ✅ | [Testing](docs/testing.md) | testing strategy |
| 🛠️ | [Simulator](docs/simulator.md) | existing simulators we looked at, and how ours works |
