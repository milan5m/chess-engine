"""The bot's main loop: listen for events, accept challenges, start games.

Run it with ``python -m chess_engine lichess`` (see the README).
"""

from __future__ import annotations

import logging
import random
import threading
import time

from .client import LichessClient, LichessError
from .config import BotConfig, decline_reason
from .game import GameHandler

log = logging.getLogger(__name__)

# Rating used to pick matchmaking opponents while our own rating is still
# provisional (Lichess shows a placeholder value until enough games are played).
_PROVISIONAL_ANCHOR = 1700
_RECENT_OPPONENT_SECONDS = 3600


class LichessBot:
    def __init__(self, client: LichessClient, config: BotConfig | None = None) -> None:
        self.client = client
        self.config = config or BotConfig()
        self.games: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()       # set when the bot should shut down
        self._last_activity = time.monotonic()
        self._recent_opponents: dict[str, float] = {}
        self.account: dict = {}

    @property
    def my_id(self) -> str:
        return self.account["id"]

    def active_games(self) -> int:
        with self._lock:
            for game_id in [g for g, thread in self.games.items() if not thread.is_alive()]:
                del self.games[game_id]
            return len(self.games)

    # --- main loop ----------------------------------------------------------------

    def run(self) -> None:
        """Run until :meth:`shutdown` is called, then let running games finish."""
        self.account = self.client.get_account()
        if self.account.get("title") != "BOT":
            raise SystemExit(f"{self.account.get('username')} is not a BOT account. "
                             "Upgrade it first: https://lichess.org/api#tag/Bot/operation/botAccountUpgrade")
        log.info("logged in as %s", self.account["username"])

        if self.config.matchmaking:
            threading.Thread(target=self._matchmaking_loop, daemon=True, name="matchmaking").start()
        threading.Thread(target=self._event_loop, daemon=True, name="events").start()

        while not self._stop.wait(1):  # short timeout keeps the main thread responsive to signals
            pass
        while (running := self.active_games()) > 0:
            log.info("waiting for %d running game(s) to finish", running)
            time.sleep(10)
        log.info("bot stopped")

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def shutdown(self) -> None:
        """Stop gracefully: decline new challenges, finish running games, then exit.

        Used when the server restarts or the bot is updated, so that no game
        is lost on time because the bot just disappeared.
        """
        if not self._stop.is_set():
            log.info("shutting down: no new games, finishing running ones")
        self._stop.set()

    def _event_loop(self) -> None:
        backoff = 1
        while not self._stop.is_set():
            try:
                for event in self.client.stream_events():
                    self.handle_event(event)
                    backoff = 1
                    if self._stop.is_set():
                        return  # running games use their own streams
                log.info("event stream closed, reconnecting")
            except Exception as error:  # keep the bot alive whatever happens
                log.warning("event stream error: %s", error)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)

    def handle_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "challenge":
            self._handle_challenge(event["challenge"])
        elif kind == "gameStart":
            self._start_game(event["game"].get("gameId") or event["game"]["id"])
        elif kind == "gameFinish":
            self._last_activity = time.monotonic()
            log.info("game %s finished", event["game"].get("gameId") or event["game"].get("id"))
        elif kind in ("challengeDeclined", "challengeCanceled"):
            challenge = event.get("challenge", {})
            log.info("challenge %s %s", challenge.get("id"), kind.removeprefix("challenge").lower())

    # --- challenges and games -------------------------------------------------------

    def _handle_challenge(self, challenge: dict) -> None:
        challenger = challenge.get("challenger") or {}
        if challenger.get("id") == self.my_id:
            return  # our own outgoing challenge (matchmaking)
        description = (f"{challenger.get('name')} ({challenger.get('rating')}) "
                       f"{challenge.get('timeControl', {}).get('show', '?')} "
                       f"{'rated' if challenge.get('rated') else 'casual'} {challenge['variant']['key']}")
        if self._stop.is_set():
            reason = "later"  # shutting down
        else:
            reason = decline_reason(challenge, self.config, self.active_games())
        try:
            if reason is None:
                log.info("accepting challenge from %s", description)
                self.client.accept_challenge(challenge["id"])
            else:
                log.info("declining challenge from %s: %s", description, reason)
                self.client.decline_challenge(challenge["id"], reason)
        except LichessError as error:
            log.warning("could not answer challenge %s: %s", challenge["id"], error)

    def _start_game(self, game_id: str) -> None:
        with self._lock:
            if game_id in self.games and self.games[game_id].is_alive():
                return
            handler = GameHandler(self.client, game_id, self.my_id, self.config)
            thread = threading.Thread(target=handler.run, name=f"game-{game_id}", daemon=True)
            self.games[game_id] = thread
            thread.start()
        self._last_activity = time.monotonic()

    # --- matchmaking ------------------------------------------------------------------

    def _matchmaking_loop(self) -> None:
        """When idle, challenge a random online bot of similar strength."""
        while not self._stop.is_set():
            self._stop.wait(15)
            idle = time.monotonic() - self._last_activity
            if self.active_games() > 0 or idle < self.config.matchmaking_idle_seconds:
                continue
            try:
                self._challenge_random_bot()
            except LichessError as error:
                log.warning("matchmaking failed: %s", error)
            self._last_activity = time.monotonic()  # wait before the next attempt

    def _speed(self) -> str:
        total = self.config.matchmaking_base_seconds + 40 * self.config.matchmaking_increment
        if total < 180:
            return "bullet"
        if total < 480:
            return "blitz"
        return "rapid" if total < 1500 else "classical"

    def _challenge_random_bot(self) -> None:
        speed = self._speed()
        my_perf = self.client.get_account().get("perfs", {}).get(speed, {})
        my_rating = _PROVISIONAL_ANCHOR if my_perf.get("prov", True) else my_perf.get("rating", 1500)
        now = time.monotonic()

        candidates = []
        for bot in self.client.online_bots(100):
            rating = bot.get("perfs", {}).get(speed, {}).get("rating")
            if bot["id"] == self.my_id or rating is None:
                continue
            if now - self._recent_opponents.get(bot["id"], -1e9) < _RECENT_OPPONENT_SECONDS:
                continue
            if abs(rating - my_rating) <= self.config.matchmaking_rating_range:
                candidates.append(bot)
        if not candidates:
            log.info("matchmaking: no suitable online bot found")
            return

        opponent = random.choice(candidates)
        self._recent_opponents[opponent["id"]] = now
        log.info("matchmaking: challenging %s (%s %s)", opponent["username"], speed,
                 opponent["perfs"][speed]["rating"])
        self.client.create_challenge(opponent["username"], rated=self.config.matchmaking_rated,
                                     clock_limit=self.config.matchmaking_base_seconds,
                                     clock_increment=self.config.matchmaking_increment)
