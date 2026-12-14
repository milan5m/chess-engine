#!/usr/bin/env bash
# Starts Milan-Bot on macOS or Linux: ./start-bot.sh
# The bot asks for the Lichess token unless LICHESS_TOKEN is set.
# Stop it with Ctrl+C (finishes running games first).
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install --quiet --disable-pip-version-check .
python3 -m chess_engine lichess --matchmaking
