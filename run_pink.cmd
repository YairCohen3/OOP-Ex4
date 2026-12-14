@echo off
rem Drive the car on board "pink" for 40 seconds of driving. Press G to start, SPACE to stop, Q to quit.
cd /d "%~dp0"
py run.py car --board pink --duration 40 %*
pause
