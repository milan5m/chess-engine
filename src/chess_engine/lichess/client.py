"""A small client for the Lichess Bot API.

Only the endpoints the bot needs are wrapped. Lichess streams events as
NDJSON: one JSON object per line, with empty lines as keep-alive signals.

API reference: https://lichess.org/api#tag/Bot
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from typing import Any

import requests

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://lichess.org"
_MAX_RETRIES = 5
_RATE_LIMIT_PAUSE = 60  # seconds; Lichess asks clients to wait a minute after HTTP 429


class LichessError(Exception):
    """An API call failed and retrying would not help."""


class LichessClient:
    def __init__(self, token: str, base_url: str = DEFAULT_BASE_URL,
                 session: requests.Session | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "User-Agent": "chess-engine-bot (+https://github.com/milan5m/chess-engine)",
        })

    # --- low level ------------------------------------------------------------

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        """Send a request, retrying on rate limits, server errors and network problems."""
        kwargs.setdefault("timeout", 15)
        url = f"{self.base_url}{path}"
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = self.session.request(method, url, **kwargs)
            except requests.ConnectionError as error:
                log.warning("network error on %s %s (attempt %d): %s", method, path, attempt, error)
                time.sleep(min(2 ** attempt, 30))
                continue
            if response.status_code == 429:
                log.warning("rate limited by Lichess, pausing %ds", _RATE_LIMIT_PAUSE)
                time.sleep(_RATE_LIMIT_PAUSE)
                continue
            if response.status_code >= 500:
                log.warning("server error %d on %s %s (attempt %d)",
                            response.status_code, method, path, attempt)
                time.sleep(min(2 ** attempt, 30))
                continue
            if response.status_code >= 400:
                raise LichessError(f"{method} {path} -> {response.status_code}: {response.text[:200]}")
            return response
        raise LichessError(f"{method} {path} failed after {_MAX_RETRIES} attempts")

    def _stream(self, path: str) -> Iterator[dict]:
        """Yield the JSON objects of an NDJSON stream until the server closes it."""
        # The read timeout must be longer than the keep-alive interval (~7 s).
        response = self._request("GET", path, stream=True, timeout=(10, 60))
        with response:
            for line in response.iter_lines():
                if line:
                    yield json.loads(line)

    # --- account ----------------------------------------------------------------

    def get_account(self) -> dict:
        return self._request("GET", "/api/account").json()

    # --- events and challenges -----------------------------------------------------

    def stream_events(self) -> Iterator[dict]:
        """Incoming challenges, game starts and game ends for this account."""
        return self._stream("/api/stream/event")

    def accept_challenge(self, challenge_id: str) -> None:
        self._request("POST", f"/api/challenge/{challenge_id}/accept")

    def decline_challenge(self, challenge_id: str, reason: str = "generic") -> None:
        self._request("POST", f"/api/challenge/{challenge_id}/decline", data={"reason": reason})

    def create_challenge(self, username: str, *, rated: bool, clock_limit: int,
                         clock_increment: int, color: str = "random") -> dict:
        data = {"rated": str(rated).lower(), "clock.limit": clock_limit,
                "clock.increment": clock_increment, "color": color, "variant": "standard"}
        return self._request("POST", f"/api/challenge/{username}", data=data).json()

    def online_bots(self, count: int = 50) -> list[dict]:
        response = self._request("GET", "/api/bot/online", params={"nb": count}, stream=True)
        return [json.loads(line) for line in response.iter_lines() if line]

    # --- games ------------------------------------------------------------------------

    def stream_game(self, game_id: str) -> Iterator[dict]:
        """Full game state first, then every move, chat line and clock update."""
        return self._stream(f"/api/bot/game/stream/{game_id}")

    def make_move(self, game_id: str, move: str) -> None:
        self._request("POST", f"/api/bot/game/{game_id}/move/{move}")

    def send_chat(self, game_id: str, text: str, room: str = "player") -> None:
        self._request("POST", f"/api/bot/game/{game_id}/chat", data={"room": room, "text": text})

    def abort_game(self, game_id: str) -> None:
        self._request("POST", f"/api/bot/game/{game_id}/abort")
