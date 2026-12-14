"""Settings of the Lichess bot and the rules for accepting challenges."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

# Speeds as Lichess names them. "correspondence" and "unlimited" games
# have no clock, which does not suit an engine process kept alive per game.
DEFAULT_SPEEDS = frozenset({"bullet", "blitz", "rapid", "classical"})


@dataclass
class BotConfig:
    # Command that starts the UCI engine. Every game gets its own process,
    # so several games can run in parallel on different CPU cores.
    engine_command: list[str] = field(
        default_factory=lambda: [sys.executable, "-m", "chess_engine"])
    max_games: int = 2

    # Which challenges to accept.
    speeds: frozenset[str] = DEFAULT_SPEEDS
    variants: frozenset[str] = frozenset({"standard", "fromPosition"})
    min_base_seconds: int = 30       # 1/2+0 and faster is too fast for a Python engine
    max_base_seconds: int = 30 * 60
    accept_rated: bool = True
    accept_casual: bool = True
    accept_bots: bool = True
    accept_humans: bool = True

    # Matchmaking: challenge other online bots when idle, to collect rated games.
    matchmaking: bool = False
    matchmaking_idle_seconds: int = 60
    matchmaking_base_seconds: int = 180
    matchmaking_increment: int = 2
    matchmaking_rated: bool = True
    matchmaking_rating_range: int = 300  # only challenge bots within +/- this of our rating

    greeting: str = ("Hi! I'm Milan-Bot, a chess engine written in Python "
                     "(alpha-beta search). Source: github.com/milan5m/chess-engine. Good luck!")
    goodbye: str = "Thanks for the game!"


def decline_reason(challenge: dict, config: BotConfig, active_games: int) -> str | None:
    """Decide about an incoming challenge.

    Returns ``None`` to accept, otherwise one of the decline reasons that
    Lichess understands (and translates for the challenger).
    """
    if active_games >= config.max_games:
        return "later"
    if challenge["variant"]["key"] not in config.variants:
        return "variant" if challenge["variant"]["key"] != "standard" else "standard"

    time_control = challenge.get("timeControl", {})
    if time_control.get("type") != "clock" or challenge.get("speed") not in config.speeds:
        return "timeControl"
    base = time_control.get("limit", 0)
    increment = time_control.get("increment", 0)
    if base + 40 * increment < config.min_base_seconds:
        return "tooFast"
    if base > config.max_base_seconds:
        return "tooSlow"

    if challenge.get("rated") and not config.accept_rated:
        return "casual"
    if not challenge.get("rated") and not config.accept_casual:
        return "rated"

    is_bot = (challenge.get("challenger") or {}).get("title") == "BOT"
    if is_bot and not config.accept_bots:
        return "noBot"
    if not is_bot and not config.accept_humans:
        return "onlyBot"
    return None
