@echo off
cd /d "%~dp0"
python scripts\train_nnue.py --teacher "C:\Users\ASUS\Desktop\analyzing chess website\engines\stockfish.exe" --positions 200 --depth 6 --out rukh_nnue.bin
pause
