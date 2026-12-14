#!/usr/bin/env bash
# One-time setup of Milan-Bot on a fresh Ubuntu/Debian server.
#
# Run as root on the server:
#   curl -fsSL https://raw.githubusercontent.com/milan5m/chess-engine/main/deploy/setup.sh | bash
#
# It installs Docker, downloads the code, asks once for the Lichess token
# (stored only on the server, readable only by root) and starts the bot.
# The bot restarts automatically after crashes and server reboots.
set -euo pipefail

REPO_URL="https://github.com/milan5m/chess-engine.git"
INSTALL_DIR="/opt/chess-engine"

if [ "$(id -u)" -ne 0 ]; then
    echo "Please run as root (or with sudo)." >&2
    exit 1
fi

echo "==> Installing Docker and git"
if ! command -v docker >/dev/null 2>&1; then
    curl -fsSL https://get.docker.com | sh
fi
command -v git >/dev/null 2>&1 || { apt-get update -q && apt-get install -y -q git; }
systemctl enable --now docker

echo "==> Downloading the code to $INSTALL_DIR"
if [ -d "$INSTALL_DIR/.git" ]; then
    git -C "$INSTALL_DIR" pull --ff-only
else
    git clone "$REPO_URL" "$INSTALL_DIR"
fi
cd "$INSTALL_DIR/deploy"

if [ ! -s .env ]; then
    echo "==> Lichess API token (scope bot:play). Input is hidden."
    read -rsp "Token: " token </dev/tty
    echo
    if [ -z "$token" ]; then
        echo "No token entered." >&2
        exit 1
    fi
    (umask 077 && printf 'LICHESS_TOKEN=%s\n' "$token" > .env)
fi

echo "==> Building and starting the bot"
docker compose up -d --build

echo
echo "Done! Milan-Bot is running."
echo "  Live log:    docker logs -f milan-bot"
echo "  Update:      bash $INSTALL_DIR/deploy/update.sh"
echo "  Stop:        cd $INSTALL_DIR/deploy && docker compose down"
