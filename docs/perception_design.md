# Perception Design

**First build step (D22)** · 2026-12-09 · Implements SRS FR-2

## Purpose

Turn each camera frame into a description of the road ahead that the controller can use:
- where the center line goes;
- how far ahead we can see it;
- how wide the road is;
- how sure we are.

It must work on any board with two edge lines and a dashed center line,
in any colors and at any scale (D6, D19).

## Pipeline

```
frame → 1. crop → 2. undistort + bird's-eye view → 3. markings mask
      → 4. classify blobs → 5. center curve → 5b. steady over time → 6. backup → 7. output
```

**Overlay:** by default only the yellow center line and the Wheel / Speed text, as in the assignment's example.
The yellow line is drawn **through the dashes found in that frame** (glued to them); nothing is drawn when none were found.
`--debug` adds a bird's-eye view with rays from the car to each followed dash, the target point and status text.

### 1. Crop
Keep only the part of the frame below the horizon. The horizon row comes from the camera profile.

### 2. Undistort and bird's-eye view (BEV)
Correct the lens distortion, then warp the road to a top-down view, using the camera profile.
In the BEV image the car is at the bottom center, facing up, and distances are true to scale.

### 3. Markings mask (no fixed colors)
- **Sample the road color** in a small patch just in front of the car.
  The car normally starts on the road, so this patch is road. The sample is updated slowly over time.
- **Mark every pixel whose color differs enough from the road.** The threshold is chosen automatically per frame.
- Works the same for a dark road with light lines and a light road with dark lines.

### 4. Classify blobs by shape
Find the connected blobs in the mask and sort them:

| Blob | How we recognize it | Use |
|---|---|---|
| **Dash** | Short, compact, similar in size to the other dashes, lined up with them | Center line |
| **Edge line** | Long and thin, running along the road direction | Backup, road width |
| **Other** | Anything else: chevrons, crosswalks, seams, shadows, the start line | Ignored (the start line is reported separately) |

Sizes are compared **with each other**, never with fixed numbers (D19).

### 5. Center curve
- Chain the dashes from the nearest to the farthest. Each next dash must lie roughly where the chain is heading,
  and no more than 4 dash-lengths away (dashes and gaps have similar lengths on any track, so this rule is scale-free).
- Use the previous frame's curve to prefer the right chain and avoid jumping to other markings.
- Keep the chain only while it looks like real dashes: similar sizes and regular spacing.
  Pieces of a broken hand-drawn edge line and other markings rarely keep that pattern.
- Fit a gentle curve through the chain (at most a parabola along the curve), dropping a dash that sits far off it.

### 5b. Every frame stands on its own
- The line shown is always **this frame's** line. An old line is never shown again, because the car has moved since.
- A line far from the previous frame's line (a "jump", usually to another part of the track in view)
  is believed only after it persists for 3 frames. Until then the frame reports no line,
  and the controller keeps its last steering for a moment (FR-7.2).
- **What we tried and dropped:** blending with the previous frame, and showing the previous line while unsure.
  Both left the yellow line floating beside the dashes when the car turned quickly. Blending could return once the
  car's own motion is known and can be subtracted (after the simulator).

### 6. Backup when dashes are missing

> **Status: off by default** (`use_edges: false`). On the sample videos the backup line was wrong in
> almost every frame where it was used: on the colorful mat the edge lines merge with the grass and curbs
> next to them. Without dashes the controller now keeps its last steering for up to 0.5 s and then stops (FR-7.2).
> A better backup (for example the boundary of the road surface itself) can be measured in the simulator later.

- **Fewer than two dashes found:** use the middle between the two edge lines.
- **Only one edge line found:** shift it toward the road by half the last measured road width.
- **Sanity check:** a backup line that starts far from the car or curls back on itself is dropped.
- **Nothing found:** report low confidence, and the controller slows down and stops (FR-7.2).

### 6b. Odometry
How far the car moved and turned since the last frame, from how the near dashes moved (decision D34).

### 7. Output, per frame
| Field | Meaning |
|---|---|
| Center curve | Points along the center line in BEV, from the car forward |
| Visible length | How far ahead the center line is seen |
| Road width | Distance between the edge lines, smoothed over time |
| Confidence | 0 to 1 |
| Source | Dashes, edge lines, or none |
| Start line | Whether a checkered start line is in view (for lap counting, FR-8.2) |
| Moved, turned | The car's motion since the last frame (odometry, D34) |

## Camera profiles and calibration
Each camera (car) has a **profile**: image size, horizon row, lens distortion and the BEV transform.

**Calibration tool** (`tools/calibrate.py`), a few minutes per camera:
1. Choose a frame where the road is straight.
2. Click a few points along each edge line, and the centers of 4 or more consecutive dashes.
3. Press F. The tool finds the tilt, roll and lens distortion that make the edge lines straight
   and parallel and the dashes evenly spaced on the floor, and shows the bird's-eye view to check.

**What one straight road cannot tell us** (found while building this):
- **Field of view:** several combinations of field of view and lens distortion fit equally well.
  It is set to a typical 100° for now. Once we have the car, a printed checkerboard measures it exactly
  (`intrinsics_from_checkerboard`), and the tool then fits only the tilt and roll.
- **Roll** is only weakly fixed (about ±1°), because a straight road gives a single vanishing point.

Until we have our car, there is one provisional profile per sample video format:
`profiles/white_848.yaml` and `profiles/mat_1920.yaml`.

**Units without measurements:** all floor distances are in **camera heights**, the height of the camera
above the floor. It is fixed for a car, so nothing depends on the track's size (D19).
Measuring the camera height once in cm converts everything to cm.

## Testing
- **Unit tests** on synthetic images: a straight road, a curve, both color styles, look-alike markings.
- **Real videos:** run on all sample FPV videos and inspect the overlay.
- **Benchmark (later):** compare with hand-marked center points (FR-12.2).
