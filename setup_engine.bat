@echo off
cd /d "%~dp0"
cargo build --release
if errorlevel 1 (
    pause
    exit /b 1
)
git init
git branch -M main
git add -A
git commit -m "Initial commit: Rukh Engine (UCI)"
pause
