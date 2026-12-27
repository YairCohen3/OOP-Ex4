# Results and conclusions

## Result
- **About 5.4 laps per minute** on the pink board (laps of about 11 s), no exits. Recorded in [races/](../races/).
- The pass bar (one lap under a minute, no exit) is passed easily.

## Progress
On the board with S-bends and two U-turns, then the final race:

| Step | Lap time |
|---|---|
| First full laps (RTSP video, 0.95 s delay) | about 100 s |
| UDP video (0.30 s delay) | about 55 s |
| Speed tuning in the bends | 35 → 20 s |
| The yellow band (less zigzag) | about 19 s |
| Faster straights, late braking | 16 → 15 s |
| Faster processing, +8% speed, wider band at speed | about 14 s |
| The final race, on a pink board with smoother turns | **about 11 s** |

## What limits the car
- **The U-turns** are tighter than the car's tightest circle. More speed there takes it off the board.
- **The video delay** (0.3 s) is mostly inside the car. Our processing adds about 0.04 s.
- **The laptop** makes about 22 decisions a second; the camera sends 25.

## Conclusions
- **Delay is the enemy.** Every gain came from seeing or reacting sooner. Every filter that added delay made things worse.
- **Simple and measured beats clever.** Pure pursuit with a few clear rules, tuned in real 1-minute runs, beat the
  methods that won in the simulator.
- **One change at a time, with a way back.** A saved branch for every good version saved us many times.
- **Next steps:** drive the U-turns in the outer lane (a wider circle, more speed), and faster processing.

Details of each problem: [decisions.md](decisions.md).
