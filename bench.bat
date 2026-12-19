@echo off
cd /d "%~dp0"
if exist "target\release\rukh-engine.exe" (
    "target\release\rukh-engine.exe" bench 9 4
) else (
    cargo run --release -- bench 9 4
)
pause
