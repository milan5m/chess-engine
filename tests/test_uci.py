import io
import subprocess
import sys

import chess

from chess_engine.search import SearchInfo
from chess_engine.transposition import MATE_SCORE
from chess_engine.uci import UCIEngine, format_info, parse_go, parse_position


def test_parse_go_with_clock():
    limits = parse_go("wtime 60000 btime 55000 winc 1000 binc 1000 movestogo 20".split())
    assert (limits.wtime, limits.btime, limits.winc, limits.binc, limits.movestogo) == \
        (60000, 55000, 1000, 1000, 20)
    assert limits.depth is None


def test_parse_go_depth_and_infinite():
    assert parse_go(["depth", "7"]).depth == 7
    assert parse_go(["infinite"]).infinite
    assert parse_go(["movetime", "abc"]).movetime is None  # bad input is ignored


def test_parse_position_startpos_with_moves():
    board = parse_position("startpos moves e2e4 e7e5 g1f3".split())
    assert board.fen() == "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"


def test_parse_position_fen():
    fen = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
    board = parse_position(f"fen {fen} moves d1d8".split())
    assert board.is_checkmate()


def test_format_info_mate_score():
    info = SearchInfo(depth=3, seldepth=3, score=MATE_SCORE - 3, nodes=100, time_ms=10,
                      pv=[chess.Move.from_uci("d1d8")])
    line = format_info(info)
    assert "score mate 2" in line
    assert line.endswith("pv d1d8")


def test_format_info_mated_score():
    info = SearchInfo(depth=4, seldepth=4, score=-(MATE_SCORE - 4), nodes=1, time_ms=1, pv=[])
    assert "score mate -2" in format_info(info)


def _run(commands: str) -> list[str]:
    output = io.StringIO()
    UCIEngine(output).run(io.StringIO(commands))
    return output.getvalue().splitlines()


def test_handshake():
    lines = _run("uci\nisready\nquit\n")
    assert lines[0].startswith("id name")
    assert "uciok" in lines
    assert lines[-1] == "readyok"


def test_go_returns_legal_bestmove():
    lines = _run("position startpos moves e2e4\ngo depth 3\n")
    bestmove = lines[-1].split()[1]
    board = chess.Board()
    board.push_uci("e2e4")
    assert chess.Move.from_uci(bestmove) in board.legal_moves
    assert any(line.startswith("info depth 3") for line in lines)


def test_unknown_and_malformed_commands_do_not_crash():
    lines = _run("foo\nposition fen not-a-fen\nsetoption name Hash value 8\nisready\n")
    assert lines[-1] == "readyok"


def test_engine_as_subprocess():
    """End-to-end: talk to the engine exactly like a GUI or lichess-bot would."""
    process = subprocess.run(
        [sys.executable, "-m", "chess_engine"],
        input="uci\nucinewgame\nposition startpos\ngo movetime 300\n",
        capture_output=True, text=True, timeout=30,
    )
    lines = process.stdout.splitlines()
    assert "uciok" in lines
    assert lines[-1].startswith("bestmove ")
    assert chess.Move.from_uci(lines[-1].split()[1]) in chess.Board().legal_moves
