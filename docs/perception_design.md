# Perception: finding the road

Code: `racer/perception/` (the road rules are in `lanes.py`).

```
camera frame → top view → board and floor → dark lines → road by rules → yellow line
```

1. **Top view.** The camera profile (`profiles/`) turns the picture into a view from above, in real distances
   (camera heights; 1 = 3.2 cm).
2. **Board and floor.** Each board has its color (pink or white). Everything else is floor, and the car must never drive onto it.
3. **Dark lines.** Long dark strokes are edge lines; short ones in a row are the dashes of the middle line.
4. **The road, by rules:**
   - the edge lines first; each one is the left or the right edge;
   - look only 4-6 camera heights ahead;
   - nothing outside the edges counts;
   - the dashed line is between them, and leads when it is seen (remembered for 1 s when it goes out of view);
   - without dashes: the middle between the edges;
   - the yellow line never goes onto the floor, and the chain of dashes turns at most 60 degrees.

**What comes out:** the yellow line (the controller steers toward a point on it), how much floor is ahead (the car
turns away or stops), and how far the car moved since the last frame (measured from the dashes).

**Overlay:** the yellow line and `Wheel %` / `Speed %` on the car's video, live on the web page and saved to `overlay.mp4`.

**Camera calibration:** `py tools/calibrate.py video.mp4 --name my_car` finds the camera's tilt and lens from a
straight road, and saves a profile.
