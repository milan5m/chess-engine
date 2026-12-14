"""Start the Lichess bot from the command line (``python -m chess_engine lichess``)."""

from __future__ import annotations

import getpass
import logging
import os
import signal
import subprocess
import sys

from .bot import LichessBot
from .client import LichessClient
from .config import BotConfig

log = logging.getLogger(__name__)

TOKEN_URL = "https://lichess.org/account/oauth/token"


def get_token() -> str:
    """Read the API token from ``LICHESS_TOKEN`` or, interactively, ask for it.

    The token is never written to disk or to the log.
    """
    token = os.environ.get("LICHESS_TOKEN", "").strip()
    if token:
        return token
    if not sys.stdin.isatty():
        raise SystemExit(f"Set the environment variable LICHESS_TOKEN to the bot's API token "
                         f"(scope bot:play): {TOKEN_URL}")
    print(f"Lichess API token of the bot account (scope bot:play, create one at {TOKEN_URL}).")
    token = getpass.getpass("Token (input is hidden): ").strip()
    if not token:
        raise SystemExit("No token entered.")
    return token


def keep_awake() -> None:
    """Stop the computer from going to sleep while the bot runs.

    A sleeping computer would lose all running games on time. Only needed
    on desktops/laptops; servers do not sleep.
    """
    try:
        if sys.platform == "win32":
            import ctypes
            es_continuous, es_system_required = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
        elif sys.platform == "darwin":
            # caffeinate keeps the Mac awake until this process exits.
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        else:
            return
        log.info("sleep mode is disabled while the bot is running")
    except Exception as error:  # not critical
        log.warning("could not disable sleep mode: %s", error)


def run(max_games: int, matchmaking: bool, log_file: str | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)-7s %(message)s")
    logging.getLogger("chess.engine").setLevel(logging.WARNING)

    token = get_token()
    bot = LichessBot(LichessClient(token), BotConfig(max_games=max_games, matchmaking=matchmaking))

    # First Ctrl+C / SIGTERM (e.g. "docker stop"): finish running games.
    # A second one exits immediately.
    def on_signal(_signum: int, _frame: object) -> None:
        if bot.stopping:
            raise SystemExit(1)
        print("\nStopping after the running games. Press Ctrl+C again to quit immediately.")
        bot.shutdown()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    keep_awake()
    bot.run()
