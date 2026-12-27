# Race

Our best race: **2026-12-27, pink board, clockwise, 1 minute, about 5.4 laps** (laps of 10.9-11.4 s), no exits.
The car stopped when the time was up.

In git (small files):

| File | What it is |
|---|---|
| `2026-12-27_pink/commands.csv` | one row per frame of the car's video: `time, frame, wheel, speed`, and how far the car moved |
| `2026-12-27_pink/events.jsonl` | when the car started and why it stopped |

The videos are not in git (too big). They are submitted with the project:

| Video | What it is |
|---|---|
| `original.mp4` | the car's camera |
| `overlay.mp4` | the same with the yellow line, Wheel % and Speed % |
| `topdown.mp4` | filmed from above; count the laps with `py tools/count_laps.py topdown.mp4` |

The car stands still until Go (about 4 s into the video), then drives the minute.
