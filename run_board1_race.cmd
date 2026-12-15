@echo off
rem Drive the car on board "board1" in the race style (D73) for 40 seconds of driving. Press G to start, SPACE to stop, Q to quit.
rem Put the car on a straight, in the middle of the road, facing clockwise (seen from above), so most turns are right turns.
echo Board board1: put the car on a straight, in the middle of the road, facing clockwise (seen from above), so most turns are right turns.
echo G = go, SPACE = stop, Q = quit.
cd /d "%~dp0"
py run.py car --board board1_race --duration 40 %*
pause
