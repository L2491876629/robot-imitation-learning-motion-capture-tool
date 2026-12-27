@echo off
wsl.exe -d Ubuntu-22.04 --cd "%~dp0." -- bash tools/motion.sh %*
exit /b %errorlevel%
