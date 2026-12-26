# Decisions

Our main decisions, the problems we hit, and how we solved them.

## Simulator stage (9-11 Dec)

| ID | Decision | Why |
|---|---|---|
| D2 | Simulator first, real car at the end | we did not have the car yet |
| D6 | No colors or sizes written into the code | the race board was unknown |
| D7 | Build our own simulator | no existing one looks like our boards ([review](simulation_review.md)) |
| D8 | Classic computer vision + a controller, no neural network | simple, fast on a laptop, easy to tune |
| D9 | Drive on the dashed middle line | the safest place on the road |
| D11 | A web page as the user interface | no app to install, works in any browser |
| D19 | Distances in camera heights | the same code works for any board size |
| D30 | Training = automatic search of the controller settings | score: laps per minute, minus 100 per exit |
| D37 | The real boards in the simulator, from photos, at true size | test on the real track before we have the car |
| D39 | Steer from where the car will be after the video delay | the video arrives late |
| D41 | A car with physics: motor dead zone, tyres, battery, a WiFi link that delays and drops frames | the simple car model was too easy |
| D44 | Commands to the car exactly as in the course's starting point | it is known to work |
| D54 | Safety first: driving off the board ends the run | the car falls off the board |

## Real car stage (15-26 Dec)

**R1. Direction: clockwise.**
Our car turns tighter to the right (a 20 cm circle) than to the left (30 cm). Clockwise, most turns are right turns.

**R2. Finding the road by rules.**
*Problem:* we looked for the corridor between the two nearest lines. On the real board the lines swapped sides,
broke off in turns, and other parts of the track made fake lanes. The car followed the wrong lane.
*Solution:* Yair wrote down how a person sees the road, as rules, and perception was rebuilt around them:
edge lines first; each is the left or the right edge; look only a few camera heights ahead; nothing outside the edges
counts; the dashed line is between them and leads when seen (on a manual drive it was found in 87% of frames).
Two more rules came from errors we saw in the videos: the yellow line never goes onto the floor, and the chain of dashes
may turn at most 60 degrees.

**R3. Video delay: UDP instead of RTSP.**
*Problem:* the picture arrived 0.95 s late (RTSP, as in the starting point). The car reacted to where it had been.
Laps took about 100 s.
*Solution:* a classmate told us the car also streams video over UDP. The protocol is public, so we wrote our own
UDP video source. The delay went down to 0.30 s and laps to about 55 s. Our biggest single improvement.
*Side problem:* once the laptop connected before joining the car's WiFi and quietly fell back to RTSP.
Now it is UDP only, with a clear error message.

**R4. Zigzag.**
*Problem:* at higher speed every correction came late and overshot.
*Tried:* aiming further ahead (cut the turns), limiting how fast the wheel turns (sharper corrections), a median filter
(more delay, off the board).
*Solution:* the "yellow band": inside a band around the yellow line the car only lines up with it, with no correction
toward it. The band gets wider with speed. *Lesson:* anything that adds delay makes the zigzag worse.

**R5. False stops.**
*Problem:* in the second U-turn, near the board's edge, the floor guard saw some floor and stopped the car.
*Solution:* first turn away from the floor with throttle; stop only if the floor is right in front for 3 frames.

**R6. Crawling in the bends.**
*Problem:* at full lock the wheels brake the car, and it crawled through the U-turns and the left bends.
*Solution:* a little more throttle near full lock.

**R7. Speed.**
Slow down only for bends seen ahead, brake late, faster on straights. A constant speed was slower.
Small steps (+4%), each kept only after two good runs. The battery matters a lot: we tested charged.

**R8. "Is this really the same code?"**
*Problem:* a version we went back to failed, though it had done well before.
*Solution:* we ran the same recording through both versions: identical commands, frame by frame. The difference came
from the car's path and the battery. *Rule since then:* a version is good only after two clean runs in a row, and every
good version is saved as a Git branch.

**R9. More decisions per second.**
*Problem:* the camera sends 25 frames a second, the laptop made about 17 decisions a second.
*Solution:* a smaller top view (same steering, checked on recordings) and a half-size overlay video: about 22 a second.

**R10. The U-turns are the limit.**
The middle of a U-turn is tighter than the car's tightest circle, so the car always runs near the outer edge there.
+3.5% speed in the bends took it off the board; entering the U-turn from the outside and remembering the track from
the last lap did not help. We kept the safe speed: about 4.3 laps per minute.
