"""Playing one Lichess game.

Each game runs in its own thread and talks to its own engine process via
UCI, exactly like a chess GUI would. Running the engine as a separate
process means several games can be played in parallel without competing
for Python's global interpreter lock.
"""

from __future__ import annotations

import logging
import time

import chess
import chess.engine

from .client import LichessClient, LichessError
from .config import BotConfig

log = logging.getLogger(__name__)

ONGOING_STATUSES = {"created", "started"}
_MAX_RECONNECTS = 10


def board_from_state(initial_fen: str, moves: str) -> chess.Board:
    """Rebuild the board from the starting position and the list of moves."""
    board = chess.Board() if initial_fen in ("", "startpos") else chess.Board(initial_fen)
    for move in moves.split():
        board.push_uci(move)
    return board


def clock_limit(state: dict) -> chess.engine.Limit:
    """Convert Lichess clock values (milliseconds) into an engine time limit (seconds)."""
    return chess.engine.Limit(
        white_clock=state["wtime"] / 1000, black_clock=state["btime"] / 1000,
        white_inc=state["winc"] / 1000, black_inc=state["binc"] / 1000,
    )


class GameHandler:
    def __init__(self, client: LichessClient, game_id: str, my_id: str, config: BotConfig) -> None:
        self.client = client
        self.game_id = game_id
        self.my_id = my_id
        self.config = config
        self.color: chess.Color | None = None
        self.initial_fen = "startpos"
        self._moved_at_ply = -1  # avoid playing twice in the same position
        self._finished = False

    def run(self) -> None:
        log.info("[%s] starting game", self.game_id)
        engine = chess.engine.SimpleEngine.popen_uci(self.config.engine_command)
        try:
            self._play(engine)
        except Exception:  # one broken game must not take down the whole bot
            log.exception("[%s] game crashed", self.game_id)
        finally:
            engine.quit()
            log.info("[%s] game handler finished", self.game_id)

    def _play(self, engine: chess.engine.SimpleEngine) -> None:
        reconnects = 0
        while not self._finished and reconnects <= _MAX_RECONNECTS:
            try:
                for event in self.client.stream_game(self.game_id):
                    self.handle_event(event, engine)
                    if self._finished:
                        return
            except (LichessError, OSError, ValueError) as error:
                log.warning("[%s] game stream interrupted: %s", self.game_id, error)
            reconnects += 1
            if not self._finished:
                time.sleep(min(2 ** reconnects, 30))

    def handle_event(self, event: dict, engine: chess.engine.SimpleEngine) -> None:
        kind = event.get("type")
        if kind == "gameFull":
            self.color = chess.WHITE if event["white"].get("id") == self.my_id else chess.BLACK
            self.initial_fen = event.get("initialFen", "startpos")
            opponent = event["black" if self.color == chess.WHITE else "white"]
            log.info("[%s] playing %s against %s (%s)", self.game_id,
                     "white" if self.color == chess.WHITE else "black",
                     opponent.get("name") or opponent.get("aiLevel"), opponent.get("rating"))
            if event["state"]["moves"] == "" and self.config.greeting:
                self._chat(self.config.greeting)
            self.handle_state(event["state"], engine)
        elif kind == "gameState":
            self.handle_state(event, engine)

    def handle_state(self, state: dict, engine: chess.engine.SimpleEngine) -> None:
        if state.get("status") not in ONGOING_STATUSES:
            log.info("[%s] game over: %s, winner %s", self.game_id, state.get("status"),
                     state.get("winner", "none"))
            if self.config.goodbye:
                self._chat(self.config.goodbye)
            self._finished = True
            return

        board = board_from_state(self.initial_fen, state["moves"])
        if board.turn != self.color or board.is_game_over() or board.ply() == self._moved_at_ply:
            return

        result = engine.play(board, clock_limit(state), info=chess.engine.INFO_SCORE)
        if result.move is None:
            return
        self._moved_at_ply = board.ply()
        score = result.info.get("score")
        log.info("[%s] move %d: %s (score %s)", self.game_id, board.fullmove_number,
                 board.san(result.move), score.relative if score else "?")
        try:
            self.client.make_move(self.game_id, result.move.uci())
        except LichessError as error:
            # Usually means the game just ended (e.g. opponent resigned).
            log.warning("[%s] could not send move: %s", self.game_id, error)

    def _chat(self, text: str) -> None:
        try:
            self.client.send_chat(self.game_id, text)
        except LichessError as error:
            log.debug("[%s] chat failed: %s", self.game_id, error)
