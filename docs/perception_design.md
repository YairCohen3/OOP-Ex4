# Perception: finding the road in the picture

Code: `racer/perception/` (`perception.py` runs the steps, `lanes.py` holds the road rules).

## The steps, every frame

```
camera frame -> 1. top view -> 2. board and floor -> 3. dark lines -> 4. road by rules -> yellow line
```

**1. Top view.** The camera profile (`profiles/`) says how the camera sits: height, tilt, lens. With it the picture
is turned into a view from above, where distances are real. All distances are in **camera heights**
(1 = 3.2 cm on our car), so nothing depends on the size of the board.

**2. Board and floor.** The board has one color (pink or white). Everything that is not the board or its lines
is floor, whatever the floor is (tiles, wood, carpet). The floor matters for safety: the car must never drive onto it.

**3. Dark lines.** The lines are strokes darker than the board around them. Long strokes are edge lines,
short ones in a row are the dashes of the middle line.

**4. The road by rules** (from 24 Dec., see decision R2):
1. The edge lines come first.
2. Each edge line is the **left** or the **right** edge, at every moment (from the car's side of it, the dashes
   beside it, the floor beyond it, and what it was a moment ago).
3. Look only 4-6 camera heights ahead. Further away, other parts of the track get in.
4. Nothing counts left of the left edge or right of the right edge.
5. The dashed middle line is between them, and it **leads** when it is seen.
6. The yellow line never goes onto the floor, and turns at most 60 degrees from one dash to the next.

Without dashes, the middle between the two edges is used; with one edge only, that edge moved half a road inward.
The dashed line is remembered for 1 s when it goes out of view.

## What comes out
- The **yellow line**: the road's middle ahead of the car. The controller steers toward a point on it.
- Where it came from (dashes, both edges, one edge, none), which the controller uses to slow down when unsure.
- **Floor ahead**: how much floor is in front. The car turns away from it, and stops if it is right in front.
- The car's own motion since the last frame, from how the dashes moved (speed without any sensor).

## The overlay
The yellow line, and the commands as text (`Wheel 55%`, `Speed 14%`), drawn on the car's video and shown live on the
web page. `--debug` adds the top view and more details.

## Camera calibration
`py tools/calibrate.py video.mp4 --name my_car`: click points along the edge lines and the dashes on a straight road,
and the tool finds the camera's tilt and lens, and saves a profile.

## What we tried before
- **Picking the road color in front of the car and marking anything different** (for the course's sample videos).
  It worked on the sample videos. On the real boards each board is known by its own color instead,
  which is simpler, steadier under the lamps' glare, and faster.
- **The corridor between the two nearest lines.** On the real board the lines swapped sides and made fake lanes,
  and the car followed the wrong one. Replaced by the rules above.
