# Races

Two full races with the final version, each 1 minute, clockwise.

| Race | Board | Laps per minute | Lap time |
|---|---|---|---|
| [2026-12-26_pink](2026-12-26_pink/) | pink board with S-bends and two U-turns | about 4.3 | about 14 s |
| [2026-12-27_pink_oval](2026-12-27_pink_oval/) | a second pink board, smoother turns | about 5.4 | about 11 s |

Each folder has:

| File | What it is |
|---|---|
| `original.mp4` | the car's camera |
| `overlay.mp4` | the same with the yellow line, Wheel % and Speed % |
| `commands.csv` | one row per frame of `original.mp4`: `time, frame, wheel, speed`, and how far the car moved |
| `events.jsonl` | when the car started and why it stopped |
| `topdown.mp4` | filmed from above, to count the laps |

**Notes**
- The car stands still until Go (about 7 s into the first video, 4 s into the second), then drives the minute.
- Both races: no exits, the car stopped when the time was up.
- Count the laps: `py tools/count_laps.py races/<race>/topdown.mp4`.
