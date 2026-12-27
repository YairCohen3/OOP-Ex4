# Races

Two full races with the final version, each 1 minute, clockwise.

| Race | Board | Laps per minute | Lap time |
|---|---|---|---|
| [2026-12-26_pink](2026-12-26_pink/) | pink board with S-bends and two U-turns | about 4.3 | about 14 s |
| [2026-12-27_pink_oval](2026-12-27_pink_oval/) | a second pink board, smoother turns | almost 5 | about 12 s |

Each folder has:

| File | What it is |
|---|---|
| `original.mp4` | the car's camera |
| `overlay.mp4` | the same with the yellow line, Wheel % and Speed % |
| `commands.csv` | one row per frame of `original.mp4`: `time, frame, wheel, speed`, and how far the car moved |
| `events.jsonl` | when the car started and why it stopped |
| `topdown.mp4` | filmed from above, to count the laps |

**Notes**
- The car stands still until Go (about 7 s into the first video, 5 s into the second), then drives the minute.
- 2026-12-26: no exits; it stopped when the time was up.
  Count the laps: `py tools/count_laps.py races/2026-12-26_pink/topdown.mp4`.
- 2026-12-27: no exits; the floor guard stopped it half a second before the minute was up.
  The phone was held by hand, so we counted the laps by eye.
