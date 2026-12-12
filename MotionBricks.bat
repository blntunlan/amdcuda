@echo off
rem Usage: MotionBricks.bat [inbetweener|scene|primitive|editor|check]
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0motionbricks-amd\start.ps1" %*
if errorlevel 1 (
  echo.
  echo MotionBricks could not start. Check the error above.
  pause
)
