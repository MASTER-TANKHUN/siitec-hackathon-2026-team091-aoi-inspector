@echo off
rem Round-2 app on this laptop with Intel Arc (system Python, not the organizer .venv)
cd /d "%~dp0"
python -m jupyter lab round2_arc.ipynb check_arc.ipynb
