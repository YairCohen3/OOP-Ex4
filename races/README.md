# Races

## 2026-12-26_pink: our best race
Pink board, clockwise, 1 minute, the final version of the code. **About 4.3 laps per minute**, laps of 13.5-14.1 s, no exits.

| File | What it is |
|---|---|
| `original.mp4` | the car's camera, as the laptop got it |
| `overlay.mp4` | the same with the yellow middle line, Wheel % and Speed % (half size) |
| `commands.csv` | one row per frame of `original.mp4`: `time, frame, wheel, speed` (+ the car's measured motion) |
| `events.jsonl` | when the car started (Go) and why it stopped (time up) |
| `topdown.mp4` | filmed from above with a phone, to count the laps |

The car stands still until Go (about 7 s into the video), then drives the minute.
Count the laps yourself: `py tools/count_laps.py races/2026-12-26_pink/topdown.mp4`.
