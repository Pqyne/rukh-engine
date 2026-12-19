@echo off
cd /d "%~dp0"
python scripts\uci_match.py --eng1 target\release\rukh-engine.exe --eng2 "C:\Users\ASUS\Desktop\analyzing chess website\engines\stockfish.exe" --name1 "Rukh Pro 2.0" --name2 "Stockfish-2600" --games 6 --movetime 0.15 --opt2 UCI_LimitStrength=true --opt2 UCI_Elo=2600 --base-elo 2600
pause
