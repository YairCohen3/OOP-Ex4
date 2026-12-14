@echo off
rem Drive the car on board "green" for 40 seconds of driving. Press G to start, SPACE to stop, Q to quit.
rem Put the car on a straight, in the middle of the road.
echo Board green: put the car on a straight, in the middle of the road.
echo G = go, SPACE = stop, Q = quit.
cd /d "%~dp0"
py run.py car --board green --duration 40 %*
pause
