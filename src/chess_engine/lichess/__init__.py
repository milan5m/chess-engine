"""Lichess bot: connects the engine to lichess.org via the Bot API."""

from .bot import LichessBot
from .client import LichessClient, LichessError
from .config import BotConfig, decline_reason

__all__ = ["BotConfig", "LichessBot", "LichessClient", "LichessError", "decline_reason"]
