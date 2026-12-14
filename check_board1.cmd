@echo off
rem Check the detection on board "board1": nothing is sent to the car. Press G, push the car by hand
rem slowly along the road, then Q. The red lines in the window are the edges the car will keep away from.
cd /d "%~dp0"
py run.py car --board board1 --dry-run --debug %*
pause
