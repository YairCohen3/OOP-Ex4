# The Amazing Race: a self-driving FPV RC car

A small WiFi RC car with a camera on its roof drives around a track by itself.
The laptop gets the car's video, finds the road, and sends steering and speed back to the car.
The goal: as many laps as possible in one minute without leaving the track.

**Result:** about 4.3 laps per minute on the pink board, with no exits.

## Install (Windows, once)
1. Install [Python 3.10 or newer](https://www.python.org/downloads/) and tick "Add Python to PATH".
2. Download this repo (green **Code** button > **Download ZIP**) and unzip it.
3. Open a terminal in the folder and run:
   ```
   py -m pip install -r requirements.txt
   ```

## Run
1. Put the car on the board, on a straight, in the middle of the road, facing clockwise (seen from above).
2. Turn the car on and connect the laptop to the car's WiFi.
3. Double-click `run_web.cmd`. The page opens in the browser.
4. Pick the board (**White** or **Pink**) and the time (**1 min** or **No limit**), then **Connect to the car**.
5. **Go** starts driving, **Stop** stops it, **Finish** ends the run.

Each run is saved in `runs/` (the car's video, the video with the overlay, and a CSV of the commands).

## Run in the simulator (no car needed)
```
py run.py sim
```
A window opens and the simulated car drives a random track for one minute. `Q` closes it.
- `py run.py sim --track tracks/real_pink.yaml`: the real pink board
- `py run.py sim --seed 5`: another random track
- `py run.py sim --debug`: also shows the view from above

At the end it prints the laps and exits, and saves the run in `runs/`.

## Files
- [races/](races/): our best race, fully recorded
- [docs/SRS.md](docs/SRS.md): requirements
- [docs/decisions.md](docs/decisions.md): main decisions, problems and how we solved them
- [docs/results.md](docs/results.md): results and conclusions
- [docs/training_and_benchmark.md](docs/training_and_benchmark.md): training and benchmark
- [docs/testing.md](docs/testing.md): testing strategy
- [docs/simulation_review.md](docs/simulation_review.md): review of existing simulators
- [docs/simulator_design.md](docs/simulator_design.md): our simulator
- [docs/perception_design.md](docs/perception_design.md): how the road is found in the picture
