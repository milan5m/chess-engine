#!/usr/bin/env bash
# Update Milan-Bot to the latest version from GitHub.
# Running games are finished first (this can take a while), then the new
# version starts.
set -euo pipefail
cd "$(dirname "$0")"
git pull --ff-only
docker compose build
docker compose up -d
echo "Updated. Live log: docker logs -f milan-bot"
