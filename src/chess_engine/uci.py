"""UCI (Universal Chess Interface) front end.

UCI is the text protocol that chess GUIs (Arena, Cute Chess, ...) and
tools like ``lichess-bot`` use to talk to engines over stdin/stdout.
A minimal session looks like this::

    > uci
    < id name ...
    < uciok
    > position startpos moves e2e4
    > go wtime 60000 btime 60000
    < info depth 1 score cp 30 ...
    < bestmove e7e5

The search runs in a background thread so that ``stop`` and ``quit``
are handled immediately while the engine is thinking.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from typing import TextIO

import chess

from . import __version__
from .search import Searcher, SearchInfo, SearchLimits

ENGINE_NAME = f"MilanBot {__version__}"
ENGINE_AUTHOR = "Milan"

_GO_INT_PARAMS = {"depth", "movetime", "nodes", "wtime", "btime", "winc", "binc", "movestogo"}


def parse_go(tokens: list[str]) -> SearchLimits:
    """Turn the arguments of a ``go`` command into :class:`SearchLimits`."""
    limits = SearchLimits()
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "infinite":
            limits.infinite = True
        elif token in _GO_INT_PARAMS and i + 1 < len(tokens):
            try:
                setattr(limits, token, int(tokens[i + 1]))
            except ValueError:
                pass
            i += 1
        i += 1
    return limits


def parse_position(tokens: list[str]) -> chess.Board:
    """Parse ``position [startpos | fen <fen>] [moves <m1> <m2> ...]``."""
    if "moves" in tokens:
        split = tokens.index("moves")
        setup, moves = tokens[:split], tokens[split + 1:]
    else:
        setup, moves = tokens, []

    if setup and setup[0] == "fen":
        board = chess.Board(" ".join(setup[1:]))
    else:
        board = chess.Board()

    for uci_move in moves:
        board.push_uci(uci_move)
    return board


def format_info(info: SearchInfo) -> str:
    """Format a :class:`SearchInfo` as a UCI ``info`` line."""
    mate = info.mate_in
    score = f"mate {mate}" if mate is not None else f"cp {info.score}"
    pv = " ".join(move.uci() for move in info.pv)
    return (f"info depth {info.depth} seldepth {info.seldepth} score {score} "
            f"nodes {info.nodes} nps {info.nps} time {info.time_ms} "
            f"hashfull {info.hashfull} pv {pv}")


class UCIEngine:
    """Reads UCI commands and writes replies."""

    def __init__(self, output: TextIO | None = None) -> None:
        self._output = output or sys.stdout
        self._lock = threading.Lock()
        self.searcher = Searcher()
        self.board = chess.Board()
        self._thread: threading.Thread | None = None

    # --- I/O ------------------------------------------------------------------

    def send(self, line: str) -> None:
        with self._lock:
            self._output.write(line + "\n")
            self._output.flush()

    def run(self, input_stream: TextIO | None = None) -> None:
        """Main loop: process commands until ``quit`` or end of input."""
        for line in input_stream or sys.stdin:
            if not self.handle(line):
                self._stop_search()
                return
        # End of input without "quit" (e.g. commands piped from a file):
        # let a running search finish so that its bestmove is printed.
        if self._thread is not None:
            self._thread.join()

    # --- commands -------------------------------------------------------------

    def handle(self, line: str) -> bool:
        """Handle one command line. Returns ``False`` when the engine should exit."""
        tokens = line.split()
        if not tokens:
            return True
        command, args = tokens[0], tokens[1:]

        handlers: dict[str, Callable[[list[str]], None]] = {
            "uci": self._cmd_uci,
            "isready": lambda _: self.send("readyok"),
            "ucinewgame": self._cmd_ucinewgame,
            "setoption": self._cmd_setoption,
            "position": self._cmd_position,
            "go": self._cmd_go,
            "stop": lambda _: self._stop_search(),
            "ponderhit": lambda _: None,
            "d": lambda _: self.send(str(self.board) + "\nFen: " + self.board.fen()),
        }
        if command == "quit":
            return False
        handler = handlers.get(command)
        if handler is None:
            self.send(f"info string unknown command: {command}")
            return True
        try:
            handler(args)
        except (ValueError, IndexError) as error:  # malformed input must not crash the engine
            self.send(f"info string error: {error}")
        return True

    def _cmd_uci(self, _args: list[str]) -> None:
        self.send(f"id name {ENGINE_NAME}")
        self.send(f"id author {ENGINE_AUTHOR}")
        self.send("option name Hash type spin default 128 min 1 max 4096")
        self.send("uciok")

    def _cmd_ucinewgame(self, _args: list[str]) -> None:
        self._stop_search()
        self.searcher.new_game()
        self.board = chess.Board()

    def _cmd_setoption(self, args: list[str]) -> None:
        # setoption name <name> value <value>
        if "name" not in args:
            return
        rest = args[args.index("name") + 1:]
        if "value" in rest:
            split = rest.index("value")
            name, value = " ".join(rest[:split]), " ".join(rest[split + 1:])
        else:
            name, value = " ".join(rest), ""
        if name.lower() == "hash":
            self._stop_search()
            self.searcher.tt.resize(int(value))

    def _cmd_position(self, args: list[str]) -> None:
        self._stop_search()
        self.board = parse_position(args)

    def _cmd_go(self, args: list[str]) -> None:
        self._stop_search()
        limits = parse_go(args)
        board = self.board.copy()
        self._thread = threading.Thread(target=self._search_and_report,
                                        args=(board, limits), daemon=True)
        self._thread.start()

    # --- search thread ----------------------------------------------------------

    def _search_and_report(self, board: chess.Board, limits: SearchLimits) -> None:
        result = self.searcher.search(board, limits, on_info=lambda info: self.send(format_info(info)))
        best = result.best_move.uci() if result.best_move else "0000"
        self.send(f"bestmove {best}")

    def _stop_search(self) -> None:
        if self._thread is not None:
            self.searcher.stop()
            self._thread.join()
            self._thread = None


def main() -> None:
    UCIEngine().run()


if __name__ == "__main__":
    main()
