@echo off
rem Starts Milan-Bot on Windows: double-click this file.
rem The first start installs the required Python packages.
rem The bot asks for the Lichess token unless LICHESS_TOKEN is set.
rem Stop it with Ctrl+C (finishes running games first).
cd /d "%~dp0"
python -m pip install --quiet --disable-pip-version-check .
if errorlevel 1 (
    echo.
    echo Python was not found or the installation failed.
    echo Install Python from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    pause
    exit /b 1
)
python -m chess_engine lichess --matchmaking
pause
