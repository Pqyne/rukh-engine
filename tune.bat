@echo off
cd /d "%~dp0"
python scripts\spsa_tune.py --eng target\release\rukh-engine.exe --ref "C:\Users\ASUS\Desktop\analyzing chess website\engines\stockfish.exe" --ref-elo 2750 --pairs 4 --movetime 0.12
pause
