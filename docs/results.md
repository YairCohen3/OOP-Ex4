# Results and conclusions

## The result
- **Pink board, clockwise: about 4.3 laps per minute** (laps of 13.5-14.1 s), no exits.
  The recorded race is in [races/2026-12-26_pink](../races/2026-12-26_pink/).
- The pass bar (one lap in under a minute without leaving the track) is passed easily: one lap takes about 14 s.
- The car drives with no human input from Go to the end of the minute, and stops by itself when something goes wrong.

## How we got there
| Step | Lap time |
|---|---|
| First full laps on the real car (RTSP video, 0.95 s delay), following the dashed middle line | about 100 s |
| The car's own UDP video: delay down from 0.95 s to 0.30 s | about 55 s |
| Speed tuning: faster in bends, more throttle at full lock and in the left bends | 35 -> 20 s |
| The "yellow band" (inside it the car only lines up, no corrections): much less zigzag | about 19 s |
| Faster on straights, braking late before bends, a band that gets wider with speed | 16 -> 15 s |
| Faster processing (17 -> 22 decisions per second), +8% speed, an even wider band at top speed | **13.5-14 s** |

The biggest single gain was the shorter video delay (about 100 s -> 55 s). A car that sees the road late has to drive slowly.

## What limits the car now
- **The U-turns.** The middle of a U-turn is tighter than the car's tightest turn, so in a U-turn the car is
  always near the outer edge. Any more speed in the bends (even +3.5%) took the car off the board.
- **The video delay** (0.3 s) is mostly inside the car (camera, compression, WiFi). Our own processing adds about 0.04 s.
- **The laptop.** A frame takes about 35-40 ms on our laptop, so the car decides about 22 times a second,
  while the camera sends 25.

## What we tried that did not help
(The full story of each problem and its fix is in [decisions.md](decisions.md), R1-R10.)

- Limiting how fast the wheel can turn, and a longer median filter on the wheel: both add delay, and with delay the car zigzags more.
- Entering the U-turns from the outside of the road: no gain at the same speed, and not enough room at a higher speed.
- Remembering the track from the previous lap: the car drove worse.
- A constant speed everywhere: slower than slowing down only for the bends.

## Conclusions
- **Delay is the enemy.** Every gain came from seeing sooner or reacting sooner. Every filter that added delay made things worse.
- **Simple and measured beats clever.** Pure pursuit plus a few clear rules, tuned by real 1-minute runs, beat the
  more advanced methods that won in the simulator.
- **One change at a time, with a way back.** Saving every good version and checking a change on old recordings
  first saved us many times.
- **Next steps, if we had more time:** drive the whole U-turn in the outer lane (a wider circle, so more speed),
  ask the car for a smaller video (less delay), and make the processing faster.
