@echo off
cd /d "%~dp0"
gh auth status >nul 2>&1
if errorlevel 1 (
    gh auth login
)
gh repo create rukh-engine --public --source=. --remote=origin --push
pause
