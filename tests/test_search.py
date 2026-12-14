import threading
import time

import chess
import pytest

from chess_engine.search import Searcher, SearchLimits, allocate_time

# Positions verified with Stockfish.
MATE_IN_1 = [
    ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"),           # back-rank mate
    ("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1", "g1g7"),                  # Qg6 would be stalemate!
]
MATE_IN_2 = [
    ("r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1", "d5f6"),
]
MATE_IN_3 = [
    "r1b1kb1r/pppp1ppp/5q2/4n3/3KP3/2N3PN/PPP4P/R1BQ1B1R b kq - 0 1",
    "2r3k1/p4p2/3Rp2p/1p2P1pK/8/1P4P1/P3Q2P/1q6 b - - 0 1",
    "1k5r/pP3ppp/3p2b1/1BN1n3/1Q2P3/P1B5/KP3P1P/7q w - - 1 1",
]


@pytest.fixture
def searcher():
    return Searcher(hash_mb=16)


@pytest.mark.parametrize("fen,expected", MATE_IN_1)
def test_finds_mate_in_one(searcher, fen, expected):
    result = searcher.search(chess.Board(fen), SearchLimits(depth=3))
    assert result.best_move.uci() == expected


@pytest.mark.parametrize("fen,expected", MATE_IN_2)
def test_finds_mate_in_two(searcher, fen, expected):
    infos = []
    result = searcher.search(chess.Board(fen), SearchLimits(depth=5), on_info=infos.append)
    assert result.best_move.uci() == expected
    assert infos[-1].mate_in == 2


@pytest.mark.parametrize("fen", MATE_IN_3)
def test_finds_mate_in_three(searcher, fen):
    infos = []
    searcher.search(chess.Board(fen), SearchLimits(depth=7), on_info=infos.append)
    assert infos[-1].mate_in == 3


def test_wins_hanging_queen(searcher):
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/4P2q/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    result = searcher.search(board, SearchLimits(depth=4))
    assert result.best_move.uci() == "f3h4"
    assert result.score > 500


def test_saves_attacked_queen(searcher):
    # The white queen on d4 is attacked by the pawn on e5 and must move.
    board = chess.Board("rnbqkbnr/ppp2ppp/8/3pp3/3Q4/8/PPP1PPPP/RNB1KBNR w KQkq - 0 3")
    result = searcher.search(board, SearchLimits(depth=4))
    assert result.best_move.from_square == chess.D4
    assert result.score > -100


def test_recognizes_checkmated_and_stalemated_positions(searcher):
    mated = chess.Board("3R2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 1 1")
    stalemate = chess.Board("7k/8/6QK/8/8/8/8/8 b - - 0 1")
    assert searcher.search(mated, SearchLimits(depth=3)).best_move is None
    assert searcher.search(stalemate, SearchLimits(depth=3)).best_move is None


def test_returns_legal_move_and_leaves_board_untouched(searcher):
    board = chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    fen_before = board.fen()
    result = searcher.search(board, SearchLimits(depth=3))
    assert board.fen() == fen_before
    assert result.best_move in board.legal_moves


def test_reports_increasing_depths(searcher):
    infos = []
    searcher.search(chess.Board(), SearchLimits(depth=4), on_info=infos.append)
    assert [info.depth for info in infos] == [1, 2, 3, 4]
    assert all(info.pv and info.pv[0] in chess.Board().legal_moves for info in infos)


def test_respects_movetime(searcher):
    start = time.perf_counter()
    result = searcher.search(chess.Board(), SearchLimits(movetime=300))
    elapsed = time.perf_counter() - start
    assert elapsed < 0.6
    assert result.best_move is not None


def test_respects_node_limit(searcher):
    result = searcher.search(chess.Board(), SearchLimits(nodes=2000))
    assert result.nodes <= 2000 + 1024  # the limit is checked every 1024 nodes
    assert result.best_move is not None


def test_stop_from_another_thread(searcher):
    timer = threading.Timer(0.2, searcher.stop)
    timer.start()
    start = time.perf_counter()
    result = searcher.search(chess.Board(), SearchLimits(infinite=True))
    assert time.perf_counter() - start < 1.0
    assert result.best_move is not None


def test_only_move_is_played_immediately(searcher):
    board = chess.Board("k7/8/8/8/8/8/1r6/K6r w - - 0 1")  # in check: only Kxb2 is legal
    assert [m.uci() for m in board.legal_moves] == ["a1b2"]
    result = searcher.search(board, SearchLimits(movetime=5000))
    assert result.best_move.uci() == "a1b2"
    assert result.depth == 1


def _shuffle(board: chess.Board, moves: str) -> chess.Board:
    for move in moves.split():
        board.push_uci(move)
    return board


def test_winning_side_avoids_repetition(searcher):
    # White (a rook up) has shuffled Ra2-a1 back and forth. Ra1 now would
    # repeat a position, which the search counts as a draw.
    board = _shuffle(chess.Board("4k3/8/8/8/8/8/R7/4K3 w - - 0 1"),
                     "a2a1 e8d8 a1a2 d8e8")
    result = searcher.search(board, SearchLimits(depth=4))
    assert result.best_move.uci() != "a2a1"
    assert result.score > 300


def test_losing_side_seeks_repetition(searcher):
    # Black (a queen down) can return to an earlier position with Kd8.
    board = _shuffle(chess.Board("4k3/8/8/8/8/8/8/Q3K3 b - - 0 1"),
                     "e8d8 a1a2 d8e8 a2a1")
    result = searcher.search(board, SearchLimits(depth=4))
    assert result.best_move.uci() == "e8d8"
    assert result.score == 0


def test_fifty_move_rule_is_a_draw(searcher):
    # White is a rook up, but the 50-move counter is about to expire:
    # every move that is not a capture or pawn move ends in a draw.
    board = chess.Board("4k3/8/8/8/8/8/R7/4K3 w - - 99 120")
    result = searcher.search(board, SearchLimits(depth=3))
    assert result.score == 0


def test_new_game_clears_table(searcher):
    searcher.search(chess.Board(), SearchLimits(depth=3))
    assert len(searcher.tt) > 0
    searcher.new_game()
    assert len(searcher.tt) == 0


class TestTimeAllocation:
    def test_movetime_is_used_almost_entirely(self):
        soft, hard = allocate_time(SearchLimits(movetime=1000), chess.WHITE)
        assert soft == hard == pytest.approx(0.95)

    def test_no_limits_means_no_time_limit(self):
        assert allocate_time(SearchLimits(depth=5), chess.WHITE) == (None, None)
        assert allocate_time(SearchLimits(infinite=True), chess.WHITE) == (None, None)

    def test_uses_own_clock(self):
        white_soft, _ = allocate_time(SearchLimits(wtime=60_000, btime=1_000), chess.WHITE)
        black_soft, _ = allocate_time(SearchLimits(wtime=60_000, btime=1_000), chess.BLACK)
        assert white_soft > black_soft

    @pytest.mark.parametrize("remaining", [100, 1_000, 10_000, 300_000])
    def test_never_uses_more_than_half_the_remaining_time(self, remaining):
        soft, hard = allocate_time(SearchLimits(wtime=remaining, btime=remaining, winc=2000),
                                   chess.WHITE)
        assert soft <= hard <= remaining / 2 / 1000
