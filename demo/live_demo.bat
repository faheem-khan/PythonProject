@echo off
rem Double-click for the demo page with XFOIL running live. Keep this window open while you use the page.
title Airfoil demo with live XFOIL
cd /d "%~dp0"
set "PY="
for %%P in ("%USERPROFILE%\airfoil-python-laptop-run\.venv\Scripts\python.exe" "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%USERPROFILE%\anaconda3\python.exe") do if not defined PY if exist %%P set "PY=%%~P"
if not defined PY set "PY=python"
"%PY%" live_demo.py %*
if errorlevel 1 echo It could not start. Open airfoil_predictor.html instead: it works without Python, with stored XFOIL answers.
pause
