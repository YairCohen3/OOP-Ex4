@echo off
rem Drive the car on board "pink" for 40 seconds of driving. Press G to start, SPACE to stop, Q to quit.
rem Put the car on a straight, in the middle of the road, facing counter-clockwise (seen from above).
echo Board pink: put the car on a straight, in the middle of the road, facing counter-clockwise (seen from above).
echo G = go, SPACE = stop, Q = quit.
cd /d "%~dp0"
py run.py car --board pink --duration 40 %*
pause
