# Design and decisions

How the car sees the road, our main decisions, the problems we hit and how we solved them.

## How the car sees the road
Code: `racer/perception/` (the road rules are in `lanes.py`).

```
camera frame → top view → board and floor → dark lines → road by rules → yellow line
```

1. **Top view.** The camera profile (`profiles/`) turns the picture into a view from above, in real distances
   (camera heights; 1 = 3.2 cm).
2. **Board and floor.** Each board has its color (pink or white). Everything else is floor, and the car never drives onto it.
3. **Dark lines.** Long dark strokes are edge lines; short ones in a row are the dashes of the middle line.
4. **The road, by rules:** the edge lines first, each one left or right; look only 4-6 camera heights ahead;
   nothing outside the edges counts; the dashed line is between them and leads when seen; without dashes,
   the middle between the edges; the yellow line never goes onto the floor.

The controller steers toward a point on the yellow line. Floor right ahead: the car turns away, or stops.
Camera calibration: `py tools/calibrate.py video.mp4 --name my_car`.

## Simulator stage (9-11 Dec)

| ID | Decision | Why |
|---|---|---|
| D1 | Simulator first, real car at the end | we did not have the car yet |
| D2 | No colors or sizes written into the code | the race board was unknown |
| D3 | Build our own simulator | no existing one looks like our boards ([simulator.md](simulator.md)) |
| D4 | Classic computer vision + a controller, no neural network | simple, fast on a laptop, easy to tune |
| D5 | Drive on the dashed middle line | the safest place on the road |
| D6 | A web page as the user interface | no app to install, works in any browser |
| D7 | Distances in camera heights | the same code works for any board size |
| D8 | Training = automatic search of the controller settings | score: laps per minute, minus 100 per exit |
| D9 | The real boards in the simulator, from photos and top-down videos, at true size | test on the real track before we have the car |
| D10 | Steer from where the car will be after the video delay | the video arrives late |
| D11 | A car with physics: motor dead zone, tyres, battery, a WiFi link that delays and drops frames | the simple car model was too easy |
| D12 | Commands to the car exactly as in the course's starting point | it is known to work |
| D13 | Safety first: driving off the board ends the run | the car falls off the board |

## Real car stage (15-27 Dec)

| ID | Problem | Solution |
|---|---|---|
| R1 | Our car turns tighter to the right | drive clockwise: most turns are right turns |
| R2 | Edge lines swapped sides and other parts of the track made fake lanes | find the road by rules (above); the dashed line leads |
| R3 | The video came 0.95 s late (RTSP); laps took 100 s | the car's own UDP video: 0.30 s late, laps of 55 s. Our biggest improvement |
| R4 | Zigzag at higher speed | the "yellow band": near the line the car only lines up, no correction; wider at higher speed. Filters that add delay made it worse |
| R5 | False stops near the board's edge | turn away from the floor first; stop only if it is right in front |
| R6 | Crawling at full lock | a little more throttle near full lock |
| R7 | More speed | slow down only for bends, brake late, faster on straights, small steps |
| R8 | The same code gave different results | proved identical by replaying a recording; a version is good only after two clean runs |
| R9 | Only 17 decisions a second | a smaller top view: 22 a second |
| R10 | The U-turns are tighter than the car can turn | more speed there failed; we kept the safe speed |
| R11 | White board: shaded board seen as floor, marks seen as dashes | correct the lens's dark sides, follow the dashed line dash to dash |
