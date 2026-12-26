# Races

## 2026-12-26_pink: our best race
Pink board, clockwise, 1 minute, final version. **About 4.3 laps per minute** (laps of about 14 s), no exits.

| File | What it is |
|---|---|
| `original.mp4` | the car's camera |
| `overlay.mp4` | the same with the yellow line, Wheel % and Speed % |
| `commands.csv` | one row per frame of `original.mp4`: `time, frame, wheel, speed`, and how far the car moved |
| `events.jsonl` | when the car started and why it stopped |
| `topdown.mp4` | filmed from above, to count the laps: `py tools/count_laps.py races/2026-12-26_pink/topdown.mp4` |

The car stands still until Go (about 7 s into the video), then drives the minute.
